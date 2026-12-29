"""在 GPU 上逐条生成预测（Colab L4 / BF16）。评测指标由 eval/evaluate.py 离线计算。

    python eval/run_inference.py --mode base_zeroshot
    python eval/run_inference.py --mode base_fewshot
    python eval/run_inference.py --mode lora --adapter /content/drive/MyDrive/notice-to-calendar-lora/adapter

输出 results/predictions_{mode}_{split}.jsonl，每行 {"id", "raw_output", "gen_tokens", "seconds"}。

Ling-3.0-tiny 的注意事项（详见 recipe 文档的「常见问题」一节）：
- 必须 enable_thinking=False；tokenizer 去掉 token_type_ids；eos=<|role_end|>(156895) 显式传入。
- 必须用 attn_implementation="eager" 加载：默认 sdpa 下全 1 的 attention_mask 会让 MLA 层变成双向注意力
  （Day 4 发现，详见 model_utils.py）。这里仍然逐条生成、不填充。
- 首次调用要编译 Triton kernel，先预热一条。
- 每条写完立即 flush，断线后重跑同一命令即可续跑。
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import SYS_PROMPT, build_user_text, to_target  # noqa: E402

MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
EOS_ID = 156895
# Fixed 3-shot exemplars sampled from the training split (zero overlap with test).
FEWSHOT_CATEGORIES = [("standard", None), ("deadline", "deadline"), ("negative", "cancel")]


def pick_fewshot(train_path: Path):
    recs = [json.loads(l) for l in open(train_path, encoding="utf-8")]
    shots = []
    for cat, sub in FEWSHOT_CATEGORIES:
        cand = [r for r in recs if r["category"] == cat and (sub is None or r["subtype"] == sub)
                and r.get("source") == "llm" and len(r["notice_text"]) <= 80]
        cand.sort(key=lambda r: r["id"])
        shots.append(cand[0])
    return shots


def build_messages(rec, shots):
    msgs = [{"role": "system", "content": SYS_PROMPT}]
    for s in shots:
        msgs.append({"role": "user", "content": build_user_text(s["reference_time"], s["notice_text"])})
        msgs.append({"role": "assistant", "content": to_target(s["output"])})
    msgs.append({"role": "user", "content": build_user_text(rec["reference_time"], rec["notice_text"])})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["base_zeroshot", "base_fewshot", "lora"])
    ap.add_argument("--adapter", default=None, help="LoRA adapter 目录（mode=lora 时必填）")
    ap.add_argument("--splits", nargs="+", default=["test", "test_real"])
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--calendar", choices=["none", "grid", "table"], default=None,
                    help="日历行写法，须与 adapter 训练时一致：none=run2，grid=run3，table=run4；默认取 common.CALENDAR_STYLE")
    ap.add_argument("--no-calendar", action="store_true", help="等价于 --calendar none（复现 run2）")
    args = ap.parse_args()
    if args.mode == "lora" and not args.adapter:
        ap.error("--mode lora 需要 --adapter")
    import common
    if args.no_calendar and args.calendar not in (None, "none"):
        ap.error("--no-calendar 与 --calendar 冲突")
    common.CALENDAR_STYLE = "none" if args.no_calendar else (args.calendar or common.CALENDAR_STYLE)
    print(f"calendar 写法: {common.CALENDAR_STYLE}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, revision=REVISION)
    tok.model_input_names = ["input_ids", "attention_mask"]
    from model_utils import assert_causal, load_base_model
    # Enforce eager attention: default sdpa prefill degrades into bidirectional MLA attention (see model_utils.py).
    model = load_base_model("eager")
    assert_causal(model)
    if args.mode == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.generation_config.eos_token_id = EOS_ID
    model.generation_config.pad_token_id = EOS_ID

    shots = pick_fewshot(Path(args.data_dir) / "train.jsonl") if args.mode == "base_fewshot" else []
    if shots:
        print("few-shot ids:", [s["id"] for s in shots])

    def generate(rec):
        prompt = tok.apply_chat_template(build_messages(rec, shots), add_generation_prompt=True,
                                         enable_thinking=False, tokenize=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 use_cache=True, eos_token_id=EOS_ID, pad_token_id=EOS_ID)
        gen = out[0][ids["input_ids"].shape[1]:]
        return tok.decode(gen, skip_special_tokens=True), len(gen), time.time() - t0, ids["input_ids"].shape[1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warmed = False
    for split in args.splits:
        src = Path(args.data_dir) / f"{split}.jsonl"
        if not src.exists():
            print(f"[skip] {src} 不存在")
            continue
        recs = [json.loads(l) for l in open(src, encoding="utf-8")][: args.limit]
        dst = out_dir / f"predictions_{args.mode}_{split}.jsonl"
        done = {json.loads(l)["id"] for l in open(dst, encoding="utf-8")} if dst.exists() else set()
        todo = [r for r in recs if r["id"] not in done]
        print(f"{args.mode}/{split}: {len(todo)} to run ({len(done)} done)")
        if todo and not warmed:
            print("warming up (Triton compile, 1–3 min)...")
            generate(todo[0])
            warmed = True
        t_start = time.time()
        with open(dst, "a", encoding="utf-8") as f:
            for i, rec in enumerate(todo, 1):
                text, n_gen, sec, n_prompt = generate(rec)
                f.write(json.dumps({"id": rec["id"], "raw_output": text, "gen_tokens": n_gen,
                                    "prompt_tokens": n_prompt, "seconds": round(sec, 2)},
                                   ensure_ascii=False) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(todo):
                    el = time.time() - t_start
                    print(f"  {i}/{len(todo)}  {el / i:.1f}s/条  预计剩余 {el / i * (len(todo) - i) / 60:.1f} 分钟")
        print(f"-> {dst}")


if __name__ == "__main__":
    main()
