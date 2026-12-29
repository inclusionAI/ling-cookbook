#!/usr/bin/env python3
"""Train a 4-bit NF4 QLoRA adapter on Ling-3.0-tiny for product-title attribute extraction."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.build_dataset import SYSTEM_PROMPT

END_TOKEN = "<|role_end|>"


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def render_prompt(tokenizer, title: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": title},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def serialize_output(output: dict) -> str:
    return json.dumps(output, ensure_ascii=False, separators=(",", ":"))


def build_tokenized_rows(tokenizer, rows: list[dict], max_length: int) -> list[dict]:
    tokenized = []
    for row in rows:
        prompt = render_prompt(tokenizer, row["title"])
        target = serialize_output(row["output"]) + END_TOKEN
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(prompt + target, add_special_tokens=False)["input_ids"][:max_length]
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        labels = labels[: len(full_ids)]
        tokenized.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )
    return tokenized


def main() -> None:
    parser = argparse.ArgumentParser(description="4-bit NF4 QLoRA fine-tuning for product-title attribute extraction.")
    parser.add_argument("--model-id", default="inclusionAI/Ling-3.0-tiny", help="Base model ID or local path")
    parser.add_argument("--train-file", default="data/train.jsonl", help="Training JSONL file")
    parser.add_argument("--val-file", default="data/val.jsonl", help="Validation JSONL file")
    parser.add_argument("--output-dir", default="runs/ling/adapter", help="Directory to save PEFT adapter")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device micro-batch size (2 for T4 15GB, 4 for L4 / RTX 4090 24GB)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (keep batch_size * grad_accum = 16)")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--max-length", type=int, default=896, help="Maximum supervised sequence length (prompts are ~710-760 tokens)")
    parser.add_argument("--eval-strategy", default="epoch", choices=["no", "epoch"], help="Validation loss evaluation strategy")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for 4-bit QLoRA training.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(args.train_file)
    train_dataset = Dataset.from_list(build_tokenized_rows(tokenizer, train_rows, args.max_length))
    val_dataset = None
    if args.eval_strategy != "no" and os.path.exists(args.val_file):
        val_rows = load_jsonl(args.val_file)
        val_dataset = Dataset.from_list(build_tokenized_rows(tokenizer, val_rows, args.max_length))

    def collate_pad(batch: list[dict]) -> dict:
        max_len = max(len(item["input_ids"]) for item in batch)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_n)
            attention_mask.append(item["attention_mask"] + [0] * pad_n)
            labels.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    major, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU={torch.cuda.get_device_name(0)} | compute_dtype={compute_dtype} | use_bf16={use_bf16}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model {args.model_id} in 4-bit NF4 ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    base_model.config.use_cache = False

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, peft_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable_params:,} | total params: {total_params:,} | ratio: {trainable_params / total_params * 100:.4f}%")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=10,
        save_strategy="no",
        eval_strategy=args.eval_strategy,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="paged_adamw_8bit",
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_pad,
        args=training_args,
    )

    torch.cuda.reset_peak_memory_stats(0)
    start_time = time.time()
    train_result = trainer.train()
    elapsed = round(time.time() - start_time, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
    peak_reserved = round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 2)
    print(f"Training finished in {elapsed}s | Peak VRAM allocated={peak_alloc} GB | reserved={peak_reserved} GB")

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    summary = {
        "model_id": args.model_id,
        "train_file": args.train_file,
        "train_samples": len(train_rows),
        "val_samples": len(val_dataset) if val_dataset is not None else 0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "elapsed_sec": elapsed,
        "peak_vram_allocated_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_reserved,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"Saved QLoRA adapter and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
