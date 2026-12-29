"""Ling-3.0-tiny BF16 LoRA 微调（Colab L4）。

    python train/train_lora.py --mem-test                         # 用最长的样本测峰值显存与速度，不训练
    python train/train_lora.py --out-dir /content/drive/MyDrive/notice-to-calendar-lora/run4
    python train/train_lora.py --out-dir ... --resume             # 断线后从最近的 checkpoint 续训

设计要点（详见 recipe 文档的「常见问题」一节）：
- 不用 TRL：chat template 没有 {% generation %} 标记，assistant_only_loss 用不了。这里自行渲染
  prompt/completion，右填充 + 全 1 mask，填充位置 label=-100（因果注意力下真实 token 看不到右侧的填充，
  所以全 1 mask 不影响结果）。前提是用 eager 加载：默认 sdpa 下全 1 mask 会让 MLA 层变成双向注意力。
- 只对 completion（目标 JSON + <|role_end|>）计算 loss。
- LoRA 只挂注意力投影（KDA 与 MLA 两种），不碰门控和路由专家。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import SYS_PROMPT, build_user_text, to_target  # noqa: E402

MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
EOS_ID = 156895
EOS_TOKEN = "<|role_end|>"
ATTN = r".*\.attention\.(q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|dense)"
EXPECTED_LORA_MODULES = 102


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, revision=REVISION)
    tok.model_input_names = ["input_ids", "attention_mask"]
    assert tok.convert_tokens_to_ids(EOS_TOKEN) == EOS_ID, "eos token id 与 Day 1 记录不一致"
    return tok


def render(rec, tok, messages_prefix=()):
    """返回 (prompt_ids, completion_ids)。prompt 以 <role>ASSISTANT</role>\\n<think></think> 结尾。"""
    msgs = [{"role": "system", "content": SYS_PROMPT}, *messages_prefix,
            {"role": "user", "content": build_user_text(rec["reference_time"], rec["notice_text"])}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(to_target(rec["output"]) + EOS_TOKEN, add_special_tokens=False)["input_ids"]
    assert c_ids[-1] == EOS_ID, "completion 末尾不是 <|role_end|>"
    return p_ids, c_ids


def encode(rec, tok):
    p, c = render(rec, tok)
    return {"id": rec["id"], "input_ids": p + c, "labels": [-100] * len(p) + c}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


class OnesMaskCollator:
    """右填充；attention_mask 全 1（规避批处理 bug）；填充位置 label=-100。"""

    def __call__(self, feats):
        import torch
        n = max(len(f["input_ids"]) for f in feats)
        ids = [f["input_ids"] + [EOS_ID] * (n - len(f["input_ids"])) for f in feats]
        lab = [f["labels"] + [-100] * (n - len(f["labels"])) for f in feats]
        ids = torch.tensor(ids, dtype=torch.long)
        return {"input_ids": ids, "labels": torch.tensor(lab, dtype=torch.long),
                "attention_mask": torch.ones_like(ids)}


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f = self.items[i]
        return {"input_ids": f["input_ids"], "labels": f["labels"]}


def load_model(args, train=True):
    import torch
    from peft import LoraConfig, get_peft_model
    from model_utils import assert_causal, load_base_model

    # Enforce eager attention: all-ones mask under default sdpa makes MLA attention bidirectional (see model_utils.py).
    model = load_base_model("eager")
    assert_causal(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=ATTN,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    n_mod = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
    model.print_trainable_parameters()
    print(f"LoRA modules: {n_mod}")
    assert n_mod == EXPECTED_LORA_MODULES, f"LoRA 模块数 {n_mod} != {EXPECTED_LORA_MODULES}，检查 target_modules"
    return model


def mem_test(args, tok, train_items):
    """取最长的 bs 条样本，前向+反向 3 步，报告峰值显存与 s/条（第 1 步含 Triton 编译，不计时）。"""
    import torch
    model = load_model(args)
    model.train()
    longest = sorted(train_items, key=lambda f: -len(f["input_ids"]))[: args.bs]
    batch = {k: v.cuda() for k, v in OnesMaskCollator()(longest).items()}
    print(f"mem-test: bs={args.bs} seq_len={batch['input_ids'].shape[1]} ids={[f['id'] for f in longest]}")
    torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(3):
        torch.cuda.synchronize()
        t0 = time.time()
        loss = model(**batch).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        print(f"  step {step + 1}: loss={loss.item():.4f}  {times[-1]:.1f}s"
              + ("  (含 Triton 编译)" if step == 0 else ""))
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    per = sum(times[1:]) / len(times[1:]) / args.bs
    print(f"peak allocated {peak:.1f} / {total:.1f} GB；{per:.2f} s/条")
    n_steps = math.ceil(len(train_items) / args.bs / args.grad_accum) * args.epochs
    print(f"估计训练时长（按最长样本，偏保守）：{len(train_items) * args.epochs * per / 3600:.2f} 小时，约 {n_steps} 个优化步")
    if peak > total - 1.5:
        print("⚠️ 余量不足 1.5GB：建议改用 --bs 2 --grad-accum 8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/notice-to-calendar-lora/run4")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1, help="冒烟测试用，例如 5")
    ap.add_argument("--mem-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--extra-train", nargs="*", default=["train_extra.jsonl"],
                    help="追加的训练文件（相对 data-dir）；复现 run2 / run3 时写 --extra-train 且后面不跟文件名")
    ap.add_argument("--calendar", choices=["none", "grid", "table"], default=None,
                    help="日历行写法，须与 adapter 训练时一致：none=run2，grid=run3，table=run4；默认取 common.CALENDAR_STYLE")
    ap.add_argument("--no-calendar", action="store_true", help="等价于 --calendar none（复现 run2）")
    args = ap.parse_args()
    import common
    if args.no_calendar and args.calendar not in (None, "none"):
        ap.error("--no-calendar 与 --calendar 冲突")
    common.CALENDAR_STYLE = "none" if args.no_calendar else (args.calendar or common.CALENDAR_STYLE)
    print(f"calendar 写法: {common.CALENDAR_STYLE}")

    tok = load_tokenizer()
    data = Path(args.data_dir)
    train_items = [encode(r, tok) for r in load_jsonl(data / "train.jsonl")]
    n_base = len(train_items)
    for name in args.extra_train:
        train_items += [encode(r, tok) for r in load_jsonl(data / name)]
    if args.extra_train:
        print(f"追加训练样本 {len(train_items) - n_base} 条：{args.extra_train}")
    val_items = [encode(r, tok) for r in load_jsonl(data / "val.jsonl")]
    lens = sorted(len(f["input_ids"]) for f in train_items)
    print(f"train {len(train_items)}  val {len(val_items)}  train tokens p50={lens[len(lens) // 2]} max={lens[-1]}")

    if args.mem_test:
        mem_test(args, tok, train_items)
        return

    from transformers import Trainer, TrainingArguments, set_seed
    set_seed(args.seed)
    model = load_model(args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args) | {"model": MODEL_ID, "revision": REVISION, "target_modules": ATTN, "attn_implementation": "eager", "calendar": common.CALENDAR_STYLE},
              open(out / "train_config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        group_by_length=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(train_items),
                      eval_dataset=ListDataset(val_items), data_collator=OnesMaskCollator())
    has_ckpt = any((out / "checkpoints").glob("checkpoint-*"))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if (args.resume and has_ckpt) else None)
    print(f"训练用时 {(time.time() - t0) / 60:.1f} 分钟")

    best = trainer.state.best_model_checkpoint
    trainer.model.save_pretrained(str(out / "adapter"))
    json.dump({"best_checkpoint": best, "best_eval_loss": trainer.state.best_metric,
               "log_history": trainer.state.log_history},
              open(out / "train_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"best checkpoint: {best}  eval_loss={trainer.state.best_metric}")
    print(f"adapter -> {out / 'adapter'}")


if __name__ == "__main__":
    main()
