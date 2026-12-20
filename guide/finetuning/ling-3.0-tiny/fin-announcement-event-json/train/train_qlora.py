"""QLoRA fine-tune Ling-3.0-tiny for financial announcement event JSON extraction.

Verified setting (Kaggle T4): train500 stratified (50/class), 2 epochs, 126 steps,
batch 8, lr 1e-4 OneCycle, LoRA r16/alpha32, max_length 1024, completion-only loss.
Install bitsandbytes/accelerate BEFORE importing transformers, or restart the
kernel after installing, otherwise is_bitsandbytes_available() may stay False.
"""
import argparse, json, math, os, random, time
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "inclusionAI/Ling-3.0-tiny"
SYSTEM = ("你是金融公告事件抽取助手。只输出一个JSON对象，不要解释。"
          "字段：event_type, company, impact, key_numbers, evidence。"
          "event_type只能是：业绩、分红、股权、合同、回购、增减持、并购、风险、其他、none。"
          "impact只能是：positive、negative、neutral。"
          "key_numbers是与事件相关的数字表达数组；evidence必须逐字来自公告原文。")

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def encode(tok, row, max_length=1024):
    text = row.get("text") or row.get("announcement") or row["input"]
    target = row.get("target") or row.get("output") or row.get("label")
    if not isinstance(target, str):
        target = json.dumps(target, ensure_ascii=False)
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    input_ids = (p_ids + a_ids)[:max_length]
    labels = ([-100] * len(p_ids) + a_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels}

def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        k = n - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * k)
        labels.append(b["labels"] + [-100] * k)
        attn.append([1] * len(b["input_ids"]) + [0] * k)
    return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default="data/train500.jsonl")
    ap.add_argument("--output-dir", default="outputs/adapter_500_2ep")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    rows = load_jsonl(args.train_file)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data = [encode(tok, r) for r in rows]
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0},
        trust_remote_code=True, attn_implementation="eager")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    steps_per_epoch = math.ceil(len(data) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps)
    print(f"TRAIN n={len(data)} steps_per_epoch={steps_per_epoch} total={total_steps}", flush=True)
    log, step, t0 = [], 0, time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(data))); random.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            batch = collate([data[j] for j in order[i:i + args.batch_size]], tok.pad_token_id)
            batch = {k: v.cuda() for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 5 == 0 or step == total_steps:
                rec = {"step": step, "epoch": epoch, "loss": float(loss),
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                log.append(rec); print("TRAIN", json.dumps(rec), flush=True)
        model.save_pretrained(os.path.join(args.output_dir, f"epoch{epoch}"))
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"log": log, "train_seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print("DONE", args.output_dir, flush=True)

if __name__ == "__main__":
    main()
