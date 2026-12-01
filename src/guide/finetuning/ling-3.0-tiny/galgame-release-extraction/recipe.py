"""Train NF4 QLoRA and run greedy inference on the same Ling revision."""
import argparse
import json
from pathlib import Path
import random
import time

from score import SYS, compact, read_rows, validate


def messages(row):
    return [
        {"role": "system", "content": SYS},
        {"role": "user", "content": f"发帖日期：{row['published_at']}\n公告正文：{row['text']}"},
    ]


def prompt(tokenizer, row):
    return tokenizer.apply_chat_template(
        messages(row), tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )


def load_model(model_name_or_path, *, local_files_only=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16 CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True, local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, trust_remote_code=True, local_files_only=local_files_only, device_map={"": 0},
        dtype=torch.bfloat16, attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    return model, tokenizer


def train(args, rows):
    import torch
    from transformers import set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    validate(rows)
    set_seed(args.seed)
    base, tok = load_model(args.model, local_files_only=args.local_files_only)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = get_peft_model(base, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM",
    ))
    model.train()
    model.print_trainable_parameters()
    corpus = []
    for row in rows:
        p = prompt(tok, row)
        completion = tok.encode(compact(row["expected"]), add_special_tokens=False) + [tok.eos_token_id]
        if len(p) + len(completion) > args.max_length:
            raise ValueError(f"{row['id']} exceeds max_length")
        corpus.append((p + completion, [-100] * len(p) + completion))
    rng = random.Random(args.seed)
    order = list(range(len(corpus)))
    rng.shuffle(order)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    losses = []
    at = 0
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    for step in range(args.steps):
        batch = []
        for _ in range(args.batch_size):
            if at == len(order):
                rng.shuffle(order)
                at = 0
            batch.append(corpus[order[at]])
            at += 1
        width = max(len(ids) for ids, _ in batch)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([x + [pad] * (width-len(x)) for x, _ in batch], device="cuda")
        mask = torch.tensor([[1] * len(x) + [0] * (width-len(x)) for x, _ in batch], device="cuda")
        labels = torch.tensor([y + [-100] * (width-len(y)) for _, y in batch], device="cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {step + 1}")
        loss.backward()
        opt.step()
        losses.append(loss.item())
        print(compact({"step":step+1,"loss":losses[-1],"samples":(step+1)*args.batch_size,
                       "seconds":round(time.monotonic()-t0,1)}), flush=True)
        if args.save_every and (step+1) % args.save_every == 0:
            model.save_pretrained(out / f"step-{step+1}")
    model.save_pretrained(out)
    metrics = dict(steps=args.steps, batch_size=args.batch_size, rank=args.rank, lr=args.lr,
                   seed=args.seed, train_records=len(rows), losses=losses,
                   allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                   reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
                   elapsed_seconds=round(time.monotonic()-t0,1))
    (out / "training.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(compact(metrics), flush=True)


def infer(args, rows):
    import torch
    from peft import PeftModel
    from transformers import set_seed

    set_seed(args.seed)
    model, tok = load_model(args.model, local_files_only=args.local_files_only)
    model.config.use_cache = True
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=args.local_files_only)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    remaining = rows[:args.limit] if args.limit else rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out, torch.inference_mode():
        # The pinned KDA implementation drops its padding mask, so feed unpadded prompts.
        for count, row in enumerate(remaining, 1):
            prefix = prompt(tok, row)
            ids = torch.tensor([prefix], device="cuda")
            seq = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, pad_token_id=pad,
                eos_token_id=tok.eos_token_id, max_new_tokens=args.max_new_tokens,
            )
            result = tok.decode(seq[0, len(prefix):], skip_special_tokens=True).strip()
            out.write(compact({"id": row["id"], "output": result}) + "\n")
            out.flush()
            print(f"generated {count}/{len(remaining)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for command in ("train", "infer"):
        q = sub.add_parser(command)
        q.add_argument("--model", required=True, help="Local model directory or Hugging Face model ID")
        q.add_argument("--data", required=True, type=Path)
        q.add_argument("--output", required=True, type=Path)
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--local-files-only", action="store_true", help="Load model and adapter from local files or cache")
        if command == "train":
            q.add_argument("--batch-size", type=int, default=2)
            q.add_argument("--steps", type=int, default=160)
            q.add_argument("--save-every", type=int, default=40)
            q.add_argument("--max-length", type=int, default=768)
            q.add_argument("--rank", type=int, default=8)
            q.add_argument("--lr", type=float, default=2e-4)
        else:
            q.add_argument("--batch-size", type=int, choices=(1,), default=1,
                           help="Single-example inference (padding is unsupported)")
            q.add_argument("--adapter", help="Local adapter directory or Hugging Face model ID")
            q.add_argument("--max-new-tokens", type=int, default=384)
            q.add_argument("--limit", type=int)
    options = p.parse_args()
    if options.batch_size < 1 or (options.action == "train" and options.steps < 1):
        p.error("batch size and training steps must be positive")
    records = read_rows(options.data)
    (train if options.action == "train" else infer)(options, records)
