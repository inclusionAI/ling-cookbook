#!/usr/bin/env python3
"""4-bit NF4 QLoRA trainer for inclusionAI/Ling-3.0-tiny tuned for Kaggle NVIDIA T4 (16GB)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# Mitigate CUDA allocator fragmentation for Ling-3.0-tiny's 157,184-token vocabulary logits
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RECIPE_DIR = Path(__file__).resolve().parent.parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from scripts.common import (
    detect_optimal_compute_dtype,
    load_jsonl,
    patch_ling3_fast_lm_head,
    render_ling_chat_prompt,
)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class CompletionOnlyChatDataset:
    """Pre-tokenized chat dataset with exact prompt-prefix -100 label masking."""

    def __init__(self, jsonl_path: str | Path, tokenizer: Any, max_seq_len: int = 768):
        self.samples: list[dict[str, list[int]]] = []
        self.lengths: list[int] = []
        rows = load_jsonl(jsonl_path)

        for row in rows:
            msgs = row["messages"]
            prompt_str = render_ling_chat_prompt(
                msgs[:-1], tokenizer=tokenizer, add_generation_prompt=True
            )
            full_str = render_ling_chat_prompt(
                msgs, tokenizer=tokenizer, add_generation_prompt=False
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            full_ids = tokenizer.encode(full_str, add_special_tokens=False)

            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(f"Prompt prefix tokenization mismatch on {row['id']}")
            if len(full_ids) > max_seq_len:
                raise ValueError(
                    f"Sample {row['id']} has {len(full_ids)} tokens > max_seq_len={max_seq_len}"
                )

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            supervised = sum(1 for tok in labels if tok != -100)
            if supervised < 5:
                raise ValueError(f"Too few supervised tokens ({supervised}) on {row['id']}")

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
            self.lengths.append(len(full_ids))

        avg_tot = sum(self.lengths) / max(1, len(self.lengths))
        avg_sup = sum(
            sum(1 for x in s["labels"] if x != -100) for s in self.samples
        ) / max(1, len(self.samples))
        print(
            f"[Dataset] {Path(jsonl_path).name}: n={len(self.samples)}, "
            f"avg_total={avg_tot:.1f} tok, max={max(self.lengths)} tok, "
            f"avg_supervised={avg_sup:.1f} tok ({avg_sup / avg_tot * 100:.1f}%)"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class KdaSafePadCollator:
    """Right-pad batches to multiple of 8 with min length 72 (KDA chunk mode requires q_len > 64)."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        raw_max = max(len(f["input_ids"]) for f in features)
        max_len = max(72, ((raw_max + 7) // 8) * 8)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (RECIPE_DIR / p)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 4-bit NF4 QLoRA adapter on inclusionAI/Ling-3.0-tiny."
    )
    parser.add_argument(
        "--config",
        default=str(RECIPE_DIR / "configs" / "qlora_t4.yaml"),
        help="Path to YAML training configuration",
    )
    parser.add_argument("--model-id", default=None, help="Override base model ID or local path")
    parser.add_argument("--train-file", default=None, help="Override training JSONL path")
    parser.add_argument("--val-file", default=None, help="Override validation JSONL path")
    parser.add_argument("--output-dir", default=None, help="Override output run directory")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional cap for smoke testing")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit QLoRA training.")

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    lora_cfg_dict = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    model_id = args.model_id or model_cfg["base_model_id"]
    train_file = resolve_path(args.train_file or data_cfg["train_file"])
    val_file = resolve_path(args.val_file or data_cfg["val_file"])
    out_dir = resolve_path(args.output_dir or train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_adapter_dir = out_dir / "best_adapter"

    epochs = args.epochs if args.epochs is not None else float(train_cfg["num_train_epochs"])
    batch_size = args.batch_size or int(train_cfg["per_device_train_batch_size"])
    grad_accum = args.grad_accum or int(train_cfg["gradient_accumulation_steps"])
    lr = args.lr or float(train_cfg["learning_rate"])
    max_seq_len = int(data_cfg["max_seq_len"])
    seed = int(train_cfg.get("seed", 42))

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    compute_dtype = detect_optimal_compute_dtype(model_cfg.get("compute_dtype", "auto"))
    use_bf16 = compute_dtype == torch.bfloat16
    use_fp16 = compute_dtype == torch.float16
    print(
        f"[Env] GPU={gpu_name} (SM{cc[0]}{cc[1]}, {total_vram_gb:.1f} GB) | "
        f"compute_dtype={compute_dtype} | bf16={use_bf16}, fp16={use_fp16}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = CompletionOnlyChatDataset(train_file, tokenizer, max_seq_len=max_seq_len)
    val_ds = CompletionOnlyChatDataset(val_file, tokenizer, max_seq_len=max_seq_len)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(model_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
    )

    print(f"[Model] Loading {model_id} in 4-bit NF4 on GPU 0 ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map={"": 0},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    base_model.config.use_cache = False

    if model_cfg.get("fast_lm_head_patch", True):
        patched = patch_ling3_fast_lm_head(base_model)
        print(f"[Model] FastLMHead patch active={patched}")

    use_gc = bool(train_cfg.get("gradient_checkpointing", True))
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_gc else None,
    )

    peft_config = LoraConfig(
        r=int(lora_cfg_dict["r"]),
        lora_alpha=int(lora_cfg_dict["lora_alpha"]),
        lora_dropout=float(lora_cfg_dict.get("lora_dropout", 0.05)),
        bias=str(lora_cfg_dict.get("bias", "none")),
        target_modules=list(lora_cfg_dict["target_modules"]),
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, peft_config)

    # Architectural isolation assertions: strictly 0 routed experts & 0 router gates
    lora_a_names = [n for n, _ in model.named_modules() if n.endswith("lora_A.default")]
    routed_hits = [n for n in lora_a_names if ".experts." in n]
    gate_hits = [n for n in lora_a_names if ".gate." in n and "gate_proj" not in n]
    if not lora_a_names:
        raise RuntimeError("No LoRA target modules matched in Ling-3.0-tiny!")
    if routed_hits:
        raise RuntimeError(f"MoE isolation violated: routed experts targeted: {routed_hits[:3]}")
    if gate_hits:
        raise RuntimeError(f"MoE isolation violated: router gates targeted: {gate_hits[:3]}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[LoRA] Verified {len(lora_a_names)} attention modules (0 routed experts, 0 router gates) | "
        f"trainable={trainable_params:,} ({trainable_params / total_params * 100:.4f}%)"
    )

    eval_strategy = "no" if args.max_steps > 0 else str(train_cfg.get("eval_strategy", "epoch"))
    save_strategy = "no" if args.max_steps > 0 else str(train_cfg.get("save_strategy", "epoch"))
    load_best = False if args.max_steps > 0 else bool(train_cfg.get("load_best_model_at_end", True))

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", batch_size)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.06)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        optim=str(train_cfg.get("optim", "paged_adamw_8bit")),
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=int(train_cfg.get("logging_steps", 5)),
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        load_best_model_at_end=load_best,
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "eval_loss")),
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to="none",
        seed=seed,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if eval_strategy != "no" else None,
        data_collator=KdaSafePadCollator(tokenizer.pad_token_id),
    )

    torch.cuda.reset_peak_memory_stats(0)
    print("[Train] Starting QLoRA training (note: Step 1 takes ~2-4 min while flash-linear-attention JIT-compiles Triton kernels) ...")
    t0 = time.perf_counter()
    train_out = trainer.train()
    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
    peak_resv_gb = round(torch.cuda.max_memory_reserved(0) / (1024**3), 2)

    best_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(best_adapter_dir))
    tokenizer.save_pretrained(str(best_adapter_dir))

    log_history = list(trainer.state.log_history)
    (out_dir / "train_log_history.json").write_text(
        json.dumps(log_history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "model_id": model_id,
        "gpu_name": gpu_name,
        "compute_dtype": str(compute_dtype),
        "lora_r": int(lora_cfg_dict["r"]),
        "lora_alpha": int(lora_cfg_dict["lora_alpha"]),
        "lora_modules": len(lora_a_names),
        "trainable_params": trainable_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": epochs,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": lr,
        "global_step": trainer.state.global_step,
        "train_loss": round(float(train_out.training_loss), 4),
        "best_metric_eval_loss": (
            round(float(trainer.state.best_metric), 4)
            if trainer.state.best_metric is not None
            else None
        ),
        "elapsed_sec": elapsed_sec,
        "peak_allocated_gb": peak_alloc_gb,
        "peak_reserved_gb": peak_resv_gb,
        "best_adapter_dir": str(best_adapter_dir),
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Done] Finished in {elapsed_sec}s | train_loss={summary['train_loss']} | "
        f"peak_alloc={peak_alloc_gb} GB | peak_reserved={peak_resv_gb} GB"
    )
    print(f"[Done] Saved best adapter to {best_adapter_dir}")


if __name__ == "__main__":
    main()
