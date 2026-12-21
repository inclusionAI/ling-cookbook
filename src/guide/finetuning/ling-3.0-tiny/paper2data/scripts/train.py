#!/usr/bin/env python3
"""Completion-only SFT trainer for Paper2Data (Model C) on Ling-3.0-tiny.

Saves an adapter checkpoint at the end of every epoch so checkpoint selection can
be performed strictly by validation strict full-record micro-F1 (v0.2 Section 5.2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.fused_moe_patch import patch_ling3_fast_all

BF16_SURGICAL_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "f_proj",
    "b_proj",
    "g_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "dense",
    "shared_experts.gate_proj",
    "shared_experts.up_proj",
    "shared_experts.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

QLORA_ATTN_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "dense",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize_completion_only(tokenizer, rows: List[Dict[str, Any]], max_len: int) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    truncated = 0
    for r in rows:
        msgs = r["messages"]
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(full_ids) > max_len:
            truncated += 1
            full_ids = full_ids[:max_len]
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        if all(x == -100 for x in labels):
            continue
        items.append(
            {
                "request_id": r["request_id"],
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )
    print(f"[train] Tokenized {len(items)} items (truncated={truncated}, max_len={max_len}).", flush=True)
    return items


@torch.no_grad()
def compute_val_loss(model, val_items: List[Dict[str, Any]]) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for it in val_items:
        input_ids = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda")
        attention_mask = torch.tensor([it["attention_mask"]], dtype=torch.long, device="cuda")
        labels = torch.tensor([it["labels"]], dtype=torch.long, device="cuda")
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        val = float(out.loss.detach().cpu().item())
        if math.isfinite(val):
            total_loss += val
            n += 1
    model.train()
    return total_loss / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--val-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--route", type=str, choices=["bf16_lora", "qlora_nf4"], default="bf16_lora")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    train_items = tokenize_completion_only(tokenizer, train_rows, args.max_len)
    val_items = tokenize_completion_only(tokenizer, val_rows, args.max_len)

    if args.route == "bf16_lora":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map={"": 0},
            trust_remote_code=True,
        )
        # Count full base model parameters BEFORE FusedMoE converts routed experts to non-parameter buffers
        full_base_params = sum(p.numel() for p in model.parameters())
        patch_ling3_fast_all(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        target_modules = BF16_SURGICAL_TARGETS
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            quantization_config=bnb_cfg,
            attn_implementation="eager",
            device_map={"": 0},
            trust_remote_code=True,
        )
        full_base_params = sum(p.numel() for p in model.parameters())
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        target_modules = QLORA_ATTN_TARGETS

    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    routed_trainable = [n for n in trainable_names if ".experts." in n or ".gate." in n]
    assert len(routed_trainable) == 0, f"Routed experts/gates unexpectedly trainable: {routed_trainable[:5]}"

    steps_per_epoch = math.ceil(len(train_items) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    full_total_with_lora = full_base_params + n_trainable
    print(
        f"[train] Exact parameter count (incl. fused routed experts): "
        f"trainable={n_trainable:,} / full_base={full_base_params:,} "
        f"({n_trainable / max(full_total_with_lora, 1) * 100:.4f}%)",
        flush=True,
    )

    # Save exact training config & trainable module inventory
    config_record = {
        "model_dir": args.model_dir,
        "route": args.route,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "trainable_tensor_count": len(trainable_names),
        "trainable_params": n_trainable,
        "full_base_params_incl_routed_experts": full_base_params,
        "trainable_pct_of_full_model": round(n_trainable / max(full_total_with_lora, 1) * 100, 4),
        "non_buffer_params_after_fuse": sum(p.numel() for p in model.parameters()),
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "train_items": len(train_items),
        "val_items": len(val_items),
        "seed": args.seed,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    init_val_loss = compute_val_loss(model, val_items)
    print(f"[train] Initial val_loss (epoch 0): {init_val_loss:.5f}", flush=True)

    history: List[Dict[str, Any]] = [{"epoch": 0, "global_step": 0, "val_loss": round(init_val_loss, 5)}]
    global_step = 0
    model.train()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        rng = random.Random(args.seed + epoch)
        indices = list(range(len(train_items)))
        rng.shuffle(indices)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0
        ep_losses: List[float] = []

        for idx_pos, item_idx in enumerate(indices):
            it = train_items[item_idx]
            is_last = idx_pos == len(indices) - 1
            remaining_in_chunk = len(indices) - (idx_pos // args.grad_accum) * args.grad_accum
            denom = min(args.grad_accum, remaining_in_chunk)

            input_ids = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda")
            attention_mask = torch.tensor([it["attention_mask"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([it["labels"]], dtype=torch.long, device="cuda")

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss_raw = float(out.loss.detach().cpu().item())
            if not math.isfinite(loss_raw):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} sample {idx_pos}: {loss_raw}")

            (out.loss / denom).backward()
            accum_loss += loss_raw
            accum_count += 1
            ep_losses.append(loss_raw)

            if accum_count == denom or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or is_last:
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[train] ep {epoch}/{args.epochs} step {global_step}/{total_steps} | "
                        f"loss={accum_loss/accum_count:.4f} | lr={lr_now:.2e} | "
                        f"peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f}GB",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_count = 0

        val_loss = compute_val_loss(model, val_items)
        ep_sec = time.time() - ep_t0
        ckpt_dir = args.out_dir / f"checkpoint-epoch{epoch}"
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss_mean": round(sum(ep_losses) / len(ep_losses), 5),
            "val_loss": round(val_loss, 5),
            "epoch_sec": round(ep_sec, 2),
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
            "checkpoint_dir": str(ckpt_dir),
        }
        history.append(row)
        print(
            f"[train] Finished Epoch {epoch}: train_loss={row['train_loss_mean']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | time={ep_sec:.1f}s -> saved {ckpt_dir}",
            flush=True,
        )

    summary = {
        "config": config_record,
        "total_wall_sec": round(time.time() - t0, 2),
        "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        "history": history,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] Done in {summary['total_wall_sec']:.1f}s. Peak VRAM alloc={summary['peak_vram_alloc_gb']}GB", flush=True)


if __name__ == "__main__":
    main()
