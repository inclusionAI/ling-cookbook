#!/usr/bin/env python3
"""Surgical MoE LoRA / QLoRA Trainer for Ling-3.0-tiny Subagent Delegation Router.

Supports:
  - `--source modelscope` (default, fast domestic download) or `--source huggingface`
  - `--precision bf16` (24GB A10/4090/L4, FusedMoE + Masked LM Head),
    `--precision 4bit` (16GB T4/P100 NF4 QLoRA), or `--precision auto` (VRAM-based)
  - Surgical 234-module LoRA (KDA/MLA attention + shared experts + layer-0 dense MLP;
    strictly 0 routed experts and 0 router gates)
  - Exact prompt-prefix completion-only loss masking verified before step 0
  - Validation-driven best-checkpoint selection (`load_best_model_at_end=True`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

SCRIPT_DIR = Path(__file__).resolve().parent
RECIPE_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, RECIPE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_loader import load_ling3_model_and_tokenizer
from prompts import build_messages

DEFAULT_CONFIG_PATH = SCRIPT_DIR / "train_config.yaml"


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class CompletionOnlyRouterDataset(Dataset):
    """Pre-tokenized completion-only SFT dataset with verified prompt-prefix masking."""

    def __init__(self, jsonl_path: str | Path, tokenizer: Any, max_seq_len: int = 2048):
        self.samples: list[dict[str, Any]] = []
        self.lengths: list[int] = []

        raw_rows = [
            json.loads(line)
            for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not raw_rows:
            raise ValueError(f"Empty dataset file: {jsonl_path}")

        for row in raw_rows:
            messages = row.get("messages")
            if not messages:
                messages = build_messages(
                    conversation_history=row["conversation_history"],
                    context_items=row["context_items"],
                    available_subagents=row["available_subagents"],
                    user_request=row["user_request"],
                    target_decision=row["target_decision"],
                )

            prompt_str = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            full_ids = tokenizer.encode(full_str, add_special_tokens=False)

            if full_ids[: len(prompt_ids)] != prompt_ids:
                # Fallback if tokenizer BPE merges across assistant prefix boundary
                target_ids = tokenizer.encode(
                    messages[-1]["content"], add_special_tokens=False
                )
                if tokenizer.eos_token_id is not None:
                    target_ids = target_ids + [tokenizer.eos_token_id]
                full_ids = prompt_ids + target_ids

            if len(full_ids) > max_seq_len:
                raise ValueError(
                    f"Sample {row.get('id', '?')} length {len(full_ids)} exceeds max_seq_len={max_seq_len}"
                )

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            supervised = sum(1 for tok in labels if tok != -100)
            if supervised < 5:
                raise ValueError(
                    f"Sample {row.get('id', '?')} has too few supervised tokens ({supervised})"
                )

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
            self.lengths.append(len(full_ids))

        avg_sup = sum(
            sum(1 for t in s["labels"] if t != -100) for s in self.samples
        ) / len(self.samples)
        avg_tot = sum(self.lengths) / len(self.lengths)
        max_tot = max(self.lengths)
        print(
            f"[Dataset] {Path(jsonl_path).name}: n={len(self.samples)}, "
            f"avg_total={avg_tot:.1f} tok (max={max_tot}), "
            f"avg_supervised={avg_sup:.1f} tok ({avg_sup / avg_tot * 100:.1f}%)"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


class TensorCorePadCollator:
    """Right-pads batches to a multiple of 8 for Tensor Core efficiency."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        max_len = ((max_len + 7) // 8) * 8
        input_ids, attn_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attn_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def parse_args() -> argparse.Namespace:
    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    m_cfg = cfg["model"]
    l_cfg = cfg["lora"]
    t_cfg = cfg["training"]

    ap = argparse.ArgumentParser(
        description="Fine-tune Ling-3.0-tiny for Subagent Delegation & Context Isolation Routing."
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--model-id", type=str, default=m_cfg["base_model_id"])
    ap.add_argument(
        "--source",
        type=str,
        choices=["modelscope", "huggingface"],
        default=m_cfg.get("source", "modelscope"),
    )
    ap.add_argument(
        "--precision",
        type=str,
        choices=["auto", "bf16", "4bit"],
        default=m_cfg.get("precision", "bf16"),
    )
    ap.add_argument("--cache-dir", type=str, default=None)
    ap.add_argument(
        "--train-file", type=Path, default=RECIPE_DIR / "data" / "train.jsonl"
    )
    ap.add_argument("--val-file", type=Path, default=RECIPE_DIR / "data" / "val.jsonl")
    ap.add_argument("--out-dir", type=Path, default=RECIPE_DIR / "outputs")
    ap.add_argument(
        "--summary-path",
        type=Path,
        default=RECIPE_DIR / "results" / "training_summary.json",
    )
    ap.add_argument("--rank", type=int, default=int(l_cfg["r"]))
    ap.add_argument("--alpha", type=int, default=int(l_cfg["lora_alpha"]))
    ap.add_argument("--dropout", type=float, default=float(l_cfg["lora_dropout"]))
    ap.add_argument("--max-seq-len", type=int, default=int(t_cfg["max_seq_len"]))
    ap.add_argument("--epochs", type=float, default=float(t_cfg["num_train_epochs"]))
    ap.add_argument("--lr", type=float, default=float(t_cfg["learning_rate"]))
    ap.add_argument(
        "--batch-size", type=int, default=int(t_cfg["per_device_train_batch_size"])
    )
    ap.add_argument(
        "--grad-accum", type=int, default=int(t_cfg["gradient_accumulation_steps"])
    )
    ap.add_argument("--eval-steps", type=int, default=int(t_cfg["eval_steps"]))
    ap.add_argument("--logging-steps", type=int, default=int(t_cfg["logging_steps"]))
    ap.add_argument("--seed", type=int, default=int(t_cfg["seed"]))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    target_modules: list[str] = list(cfg["lora"]["target_modules"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.out_dir / "adapter"

    model, tokenizer, meta = load_ling3_model_and_tokenizer(
        model_id=args.model_id,
        source=args.source,
        precision=args.precision,
        for_training=True,
        cache_dir=args.cache_dir,
    )
    resolved_precision = meta["precision"]

    train_ds = CompletionOnlyRouterDataset(
        args.train_file, tokenizer, max_seq_len=args.max_seq_len
    )
    val_ds = CompletionOnlyRouterDataset(
        args.val_file, tokenizer, max_seq_len=args.max_seq_len
    )

    if resolved_precision == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    # Strict MoE Isolation Assertion: 0 routed experts, 0 router gates
    lora_a_names = [n for n, _ in model.named_modules() if n.endswith("lora_A.default")]
    routed_hits = [n for n in lora_a_names if ".experts." in n]
    gate_hits = [n for n in lora_a_names if ".gate." in n and "gate_proj" not in n]
    assert len(routed_hits) == 0, (
        f"MoE isolation violated! Routed experts targeted: {routed_hits[:3]}"
    )
    assert len(gate_hits) == 0, (
        f"MoE isolation violated! Router gates targeted: {gate_hits[:3]}"
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Train] Surgical MoE LoRA verified: {len(lora_a_names)} modules "
        f"(0 routed experts, 0 router gates), "
        f"trainable={trainable_params:,} ({trainable_params / total_params * 100:.3f}%)"
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    if resolved_precision == "bf16" and not use_bf16:
        raise RuntimeError(
            "Requested --precision bf16, but this GPU does not support native BF16. "
            "Use --precision 4bit (or --precision auto) on T4/P100 GPUs."
        )

    training_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=cfg["training"].get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(cfg["training"].get("warmup_ratio", 0.06)),
        weight_decay=float(cfg["training"].get("weight_decay", 0.01)),
        max_grad_norm=float(cfg["training"].get("max_grad_norm", 1.0)),
        bf16=use_bf16,
        fp16=use_fp16,
        optim="paged_adamw_8bit",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=int(cfg["training"].get("save_total_limit", 2)),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=TensorCorePadCollator(tokenizer.pad_token_id),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_res = trainer.train()
    elapsed_sec = round(time.perf_counter() - t0, 1)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history = list(trainer.state.log_history)
    (args.out_dir / "train_log_history.json").write_text(
        json.dumps(log_history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    eval_curve = [
        {"step": int(e["step"]), "eval_loss": round(float(e["eval_loss"]), 4)}
        for e in log_history
        if "eval_loss" in e
    ]
    train_curve = [
        {"step": int(e["step"]), "loss": round(float(e["loss"]), 4)}
        for e in log_history
        if "loss" in e
    ]

    summary = {
        "training_status": "complete",
        "model_id": args.model_id,
        "source": args.source,
        "gpu_name": meta["device_name"],
        "gpu_vram_gb": meta["vram_gb"],
        "precision": resolved_precision,
        "patched_moe_layers": meta["patched_moe_layers"],
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "lora_modules": len(lora_a_names),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_params / total_params * 100.0, 4),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "global_steps": int(trainer.state.global_step),
        "train_loss": round(float(train_res.training_loss), 4),
        "best_val_loss": (
            round(float(trainer.state.best_metric), 4)
            if trainer.state.best_metric is not None
            else None
        ),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "elapsed_sec": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "adapter_dir": str(adapter_dir),
        "train_loss_curve": train_curve,
        "eval_loss_curve": eval_curve,
    }
    args.summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[Train] COMPLETED!")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
