#!/usr/bin/env python3
"""QLoRA (or BF16 LoRA) SFT for the support-ticket triage assistant.

The objective is assistant-response-only loss: prompt tokens are masked with
-100 and only the canonical JSON target plus EOS are learned. The script
follows the Ling-3.0-tiny runtime choices validated by the repository's
traceable-dialogue-memory recipe (Transformers + PEFT, eager attention,
attention-projection LoRA, gradient checkpointing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ATTENTION_PROJECTIONS = {
    "q_proj", "k_proj", "v_proj", "q_a_proj", "q_b_proj",
    "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "dense",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=os.environ.get("LING_MODEL_DIR", "inclusionAI/Ling-3.0-tiny"),
                        help="local snapshot path or Hugging Face/ModelScope repo id")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "support-ticket-qlora")
    parser.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means epochs-based training")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-adapter", type=Path, default=None,
                        help="initialize trainable LoRA weights from a saved adapter directory")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        import torch
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def verify_manifest(data_dir: Path) -> dict:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}; run data/build_dataset.py first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest.get("files_sha256", {}).items():
        actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match manifest sha256; rerun data/build_dataset.py")
    return manifest


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer
    local_only = Path(model_dir).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=local_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if not isinstance(ids, list):
        raise ValueError("unexpected tokenizer.apply_chat_template output")
    return ids


def encode_row(tokenizer, row: dict, max_length: int) -> tuple[list[int], list[int]]:
    prompt = prompt_ids(tokenizer, row["messages"])
    target_text = json.dumps(row["expected"], ensure_ascii=False, separators=(",", ":"))
    target = tokenizer.encode(target_text, add_special_tokens=False)
    target.append(tokenizer.eos_token_id)
    ids = prompt + target
    if len(ids) > max_length:
        raise ValueError(
            f"{row['id']} uses {len(ids)} tokens, exceeding --max-length {max_length}; "
            "refusing to truncate the target JSON")
    return ids, [-100] * len(prompt) + target


def collate(rows: list[tuple[list[int], list[int]]], pad_token_id: int):
    import torch
    width = max(len(ids) for ids, _ in rows)
    input_ids, labels, attention = [], [], []
    for ids, label_ids in rows:
        pad = width - len(ids)
        input_ids.append(ids + [pad_token_id] * pad)
        labels.append(label_ids + [-100] * pad)
        attention.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required for training this recipe")
    local_only = Path(args.model_dir).exists()
    kwargs = {
        "trust_remote_code": True,
        "local_files_only": local_only,
        "torch_dtype": torch.bfloat16,
        "device_map": {"": 0},
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
    }
    if args.precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return AutoModelForCausalLM.from_pretrained(args.model_dir, **kwargs)


def attach_lora(model, args):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    if args.precision == "nf4":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if args.resume_adapter:
        tuned = PeftModel.from_pretrained(model, str(args.resume_adapter), is_trainable=True)
    else:
        targets = [
            name for name, module in model.named_modules()
            if name.rsplit(".", 1)[-1] in ATTENTION_PROJECTIONS
            and ".attention." in name
            and isinstance(module, torch.nn.Linear)
        ]
        if not targets:
            raise ValueError("no compatible attention projections matched for Ling-3.0-tiny")
        print(f"LoRA target projections: {len(targets)}; example {targets[:6]}", flush=True)
        tuned = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            bias="none",
            target_modules=targets,
        ))
    tuned.config.use_cache = False
    tuned.enable_input_require_grads()
    tuned.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tuned.print_trainable_parameters()
    return tuned


def to_device(batch: dict, device: str) -> dict:
    return {key: value.to(device) for key, value in batch.items()}


def main() -> None:
    args = parse_args()
    import torch

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = verify_manifest(args.data_dir)
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "validation.jsonl")
    print(f"Loaded {len(train_rows)} train / {len(val_rows)} validation rows", flush=True)

    tokenizer = load_tokenizer(args.model_dir)
    train_encoded = [encode_row(tokenizer, row, args.max_length) for row in train_rows]
    val_encoded = [encode_row(tokenizer, row, args.max_length) for row in val_rows]
    lengths = [len(ids) for ids, _ in train_encoded]
    print(f"Token length min={min(lengths)} mean={sum(lengths)/len(lengths):.1f} max={max(lengths)}",
          flush=True)

    model = load_model(args)
    model = attach_lora(model, args)
    model.train()

    micro_batches_per_step = max(1, args.grad_accum // args.batch_size)
    rows_per_step = micro_batches_per_step * args.batch_size
    steps_per_epoch = len(train_encoded) // rows_per_step
    if steps_per_epoch == 0:
        raise ValueError("not enough training rows for one optimizer step")
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps,
        pct_start=args.warmup_ratio, anneal_strategy="cosine")

    device = "cuda:0"
    rng = random.Random(args.seed)
    eval_pool = val_encoded[: min(len(val_encoded), args.eval_samples)]

    @torch.no_grad()
    def evaluate_loss() -> float:
        model.eval()
        losses = []
        for ids, labels in eval_pool:
            batch = to_device(collate([(ids, labels)], tokenizer.pad_token_id), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses.append(model(**batch).loss.item())
        model.train()
        if not losses or any(not math.isfinite(value) for value in losses):
            raise RuntimeError("validation loss is not finite")
        return sum(losses) / len(losses)

    def save_checkpoint(path: Path, step: int) -> None:
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path / "adapter", safe_serialization=True)
        torch.save({
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, path / "trainer_state.pt")
        print(f"Saved checkpoint: {path}", flush=True)

    train_history, eval_history = [], []
    global_step = 0
    started = time.monotonic()
    model.train()

    for epoch in range(1, args.epochs + 1):
        order = list(range(steps_per_epoch * rows_per_step))
        rng.shuffle(order)
        epoch_losses = []
        for step_idx in range(steps_per_epoch):
            if global_step >= total_steps:
                break
            step_rows = order[step_idx * rows_per_step:(step_idx + 1) * rows_per_step]
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(micro_batches_per_step):
                chunk = step_rows[micro * args.batch_size:(micro + 1) * args.batch_size]
                batch = to_device(collate([train_encoded[i] for i in chunk], tokenizer.pad_token_id), device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {global_step + 1}")
                (loss / micro_batches_per_step).backward()
                step_loss += loss.item() / micro_batches_per_step
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_losses.append(step_loss)
            train_history.append({"step": global_step, "epoch": epoch, "loss": step_loss})

            if global_step % args.log_steps == 0 or global_step == total_steps:
                recent = epoch_losses[-args.log_steps:]
                print(
                    f"step {global_step}/{total_steps} epoch={epoch} "
                    f"loss={sum(recent)/len(recent):.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"elapsed={time.monotonic()-started:.1f}s", flush=True)
            if args.save_steps > 0 and global_step % args.save_steps == 0 and global_step < total_steps:
                save_checkpoint(args.output_dir / f"checkpoint-{global_step:04d}", global_step)
        if global_step >= total_steps:
            break
        val_loss = evaluate_loss()
        eval_history.append({"step": global_step, "epoch": epoch, "val_loss": val_loss})
        print(f"epoch {epoch} validation loss={val_loss:.4f}", flush=True)

    final_dir = args.output_dir / "adapter-final"
    save_checkpoint(final_dir, global_step)
    summary = {
        "args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "data_manifest_files_sha256": manifest.get("files_sha256"),
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "global_step": global_step,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "train_history": train_history,
        "eval_history": eval_history,
        "elapsed_s": time.monotonic() - started,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "peft": __import__("peft").__version__,
        },
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Training finished in {summary['elapsed_s']:.1f}s; adapter saved to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
