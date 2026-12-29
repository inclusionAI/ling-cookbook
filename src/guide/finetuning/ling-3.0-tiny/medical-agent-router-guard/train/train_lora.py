#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_lora.py - Native BF16 Surgical MoE LoRA Trainer for Ling-3.0-tiny
on Medical Agent Intent Routing & Pre/Post Safety Guard (`medical-agent-router-guard`).

Designed for single NVIDIA A10 (24GB) on ModelScope (peak VRAM < 19 GB).
Supports both Hugging Face model IDs and local ModelScope downloaded paths via `--model-id`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fused_moe_patch import patch_ling3_fast_all

ATTENTION_ONLY_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "f_proj", "b_proj", "g_proj",
    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense",
]

SURGICAL_TARGET_MODULES = ATTENTION_ONLY_TARGET_MODULES + [
    "shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]


class PreTokenizedCompletionDataset(Dataset):
    """Exact prompt-prefix masked dataset: computes loss strictly on assistant JSON tokens."""

    def __init__(self, jsonl_path: str | Path, tokenizer: Any, max_seq_len: int = 1024):
        self.samples: List[Dict[str, Any]] = []
        self.lengths: List[int] = []
        raw_rows = [
            json.loads(line)
            for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        for r in raw_rows:
            msgs = r["messages"]
            prompt_str = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            full_ids = tokenizer.encode(full_str, add_special_tokens=False)
            assert full_ids[: len(prompt_ids)] == prompt_ids, f"Prompt prefix mismatch on {r['id']}"
            assert len(full_ids) <= max_seq_len, (
                f"Sample {r['id']} exceeds max_seq_len={max_seq_len} ({len(full_ids)})"
            )

            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            supervised = sum(1 for x in labels if x != -100)
            assert supervised >= 5, f"Too few supervised tokens ({supervised}) on {r['id']}"

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
            self.lengths.append(len(full_ids))

        avg_sup = sum(sum(1 for x in s["labels"] if x != -100) for s in self.samples) / len(self.samples)
        avg_tot = sum(self.lengths) / len(self.lengths)
        max_tot = max(self.lengths)
        print(
            f"[Dataset] {Path(jsonl_path).name}: n={len(self.samples)}, "
            f"avg_total={avg_tot:.1f} tok (max={max_tot}), "
            f"avg_supervised={avg_sup:.1f} tok ({avg_sup / avg_tot * 100:.1f}%)"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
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


def load_yaml_defaults(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        return {}
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def main() -> int:
    cfg = load_yaml_defaults(SCRIPT_DIR / "train_config.yaml")
    lora_d = cfg.get("lora", {})
    tr_d = cfg.get("training", {})

    ap = argparse.ArgumentParser(description="Native BF16 Surgical MoE LoRA trainer for Ling-3.0-tiny.")
    ap.add_argument("--model-id", type=str, default=cfg.get("model_id", "inclusionAI/Ling-3.0-tiny"))
    ap.add_argument("--revision", default=cfg.get("revision", "9a98e35fe1c9ee255f78dd64771c7ae15a799481"))
    ap.add_argument("--train-file", type=str, default="runs/v1/data/train.jsonl")
    ap.add_argument("--val-file", type=str, default="runs/v1/data/val.jsonl")
    ap.add_argument("--output-dir", type=str, default="runs/retrained-v1")
    ap.add_argument("--max-seq-len", type=int, default=int(cfg.get("max_seq_len", 1024)))
    ap.add_argument("--rank", type=int, default=int(lora_d.get("rank", 16)))
    ap.add_argument("--alpha", type=int, default=int(lora_d.get("alpha", 32)))
    ap.add_argument("--lora-dropout", type=float, default=float(lora_d.get("dropout", 0.05)))
    ap.add_argument(
        "--target-scope",
        choices=["surgical", "attention_only"],
        default="surgical",
        help="surgical=Attention+SharedExperts+Layer0Dense (234 mods); attention_only=Attention only (162 mods).",
    )
    ap.add_argument("--epochs", type=float, default=float(tr_d.get("epochs", 4.0)))
    ap.add_argument("--batch-size", type=int, default=int(tr_d.get("per_device_train_batch_size", 4)))
    ap.add_argument("--grad-accum", type=int, default=int(tr_d.get("gradient_accumulation_steps", 4)))
    ap.add_argument("--lr", type=float, default=float(tr_d.get("learning_rate", 1.5e-4)))
    ap.add_argument("--eval-steps", type=int, default=int(tr_d.get("eval_steps", 20)))
    ap.add_argument("--optim", type=str, default=str(tr_d.get("optim", "adamw_torch_fused")))
    ap.add_argument("--seed", type=int, default=int(tr_d.get("seed", 42)))
    ap.add_argument(
        "--allow-custom-data",
        action="store_true",
        help="Skip v1 SHA-256 lock check when training on custom/ablation dataset splits.",
    )
    args = ap.parse_args()

    # Set all RNGs before model creation, the MoE probe and LoRA initialization.
    set_seed(args.seed)
    if not args.allow_custom_data:
        sys.path.insert(0, str(SCRIPT_DIR.parent))
        from prepare import verify_training_files
        verify_training_files(Path(args.train_file), Path(args.val_file))
    model_ref = {} if Path(args.model_id).is_dir() else {"revision": args.revision}
    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {out_dir}")
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] Loading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, **model_ref)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = PreTokenizedCompletionDataset(args.train_file, tokenizer, max_seq_len=args.max_seq_len)
    val_ds = PreTokenizedCompletionDataset(args.val_file, tokenizer, max_seq_len=args.max_seq_len)

    print(f"[Train] Loading native BF16 model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        **model_ref,
    )
    model.config.use_cache = False

    # Record true base model parameter count BEFORE FusedMoE moves 23x128 routed experts into non-Parameter buffers
    true_base_total_params = sum(p.numel() for p in model.parameters())

    patched_moe = patch_ling3_fast_all(model)
    assert patched_moe == 23, f"Expected 23 MoE layers patched, got {patched_moe}"

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    target_modules = SURGICAL_TARGET_MODULES if args.target_scope == "surgical" else ATTENTION_ONLY_TARGET_MODULES
    expected_lora_mods = 234 if args.target_scope == "surgical" else 162

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)

    lora_a_names = [n for n, _ in model.named_modules() if n.endswith("lora_A.default")]
    routed_hits = [n for n in lora_a_names if ".experts." in n]
    gate_hits = [n for n in lora_a_names if ".gate." in n and "gate_proj" not in n]
    assert len(lora_a_names) == expected_lora_mods, (
        f"Expected {expected_lora_mods} LoRA modules for scope={args.target_scope}, got {len(lora_a_names)}"
    )
    assert len(routed_hits) == 0, f"MoE isolation violated! Routed experts targeted: {routed_hits[:3]}"
    assert len(gate_hits) == 0, f"MoE isolation violated! Router gates targeted: {gate_hits[:3]}"

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    true_total_with_lora = true_base_total_params + trainable_params
    trainable_ratio_pct = round(trainable_params / true_total_with_lora * 100.0, 4)
    print(
        f"[Train] MoE LoRA verified (scope={args.target_scope}): {len(lora_a_names)} modules "
        f"(0 routed experts, 0 router gates), trainable={trainable_params:,} / "
        f"true_total={true_total_with_lora:,} ({trainable_ratio_pct:.4f}%)"
    )

    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: Dict[str, Any] = dict(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=tr_d["lr_scheduler_type"],
        weight_decay=float(tr_d["weight_decay"]),
        max_grad_norm=float(tr_d["max_grad_norm"]),
        bf16=True,
        fp16=False,
        optim=args.optim,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
    )
    if "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = float(tr_d["warmup_ratio"])
    else:
        ta_kwargs["warmup_steps"] = 10

    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_res = trainer.train()
    elapsed_sec = round(time.perf_counter() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history = list(trainer.state.log_history)
    (out_dir / "train_log_history.json").write_text(
        json.dumps(log_history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "training_status": "complete",
        "version": "v1-retrained",
        "seed": args.seed,
        "revision": model_ref.get("revision", "local directory"),
        "eval_steps": args.eval_steps,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "model_id": args.model_id,
        "precision": "native_bf16_fused_moe_masked_lm_head",
        "optim": args.optim,
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "target_scope": args.target_scope,
        "lora_modules": len(lora_a_names),
        "trainable_params": trainable_params,
        "true_base_total_params": true_base_total_params,
        "true_total_params_with_lora": true_total_with_lora,
        "trainable_ratio_pct": trainable_ratio_pct,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "lr": args.lr,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "global_steps": int(trainer.state.global_step),
        "train_loss": round(float(train_res.training_loss), 4),
        "best_metric_val_loss": round(float(trainer.state.best_metric), 4)
        if trainer.state.best_metric is not None
        else None,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "elapsed_sec": elapsed_sec,
        "peak_allocated_gib": peak_vram_gb,
        "adapter_dir": str(adapter_dir),
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[Train] COMPLETED!")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
