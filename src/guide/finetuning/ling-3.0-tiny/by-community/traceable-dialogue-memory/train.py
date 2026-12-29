"""Assistant-response-only SFT with PEFT, checkpointing and shared GPU yielding."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import math
import os
import random
import time

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel

from data import json_rows
from model_runtime import GPUWatch, YieldGPU, load_runtime, prompt_ids, save_json, training_row

SEED = 42
LR = 1e-4
ATTENTION_PROJECTIONS = {"q_proj", "k_proj", "v_proj", "q_a_proj", "q_b_proj",
                         "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "dense"}

def attach_lora(model, rank, precision, checkpoint):
    if precision == "nf4":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if checkpoint:
        tuned = PeftModel.from_pretrained(model, str(checkpoint / "adapter"), is_trainable=True)
    else:
        targets = [name for name, mod in model.named_modules()
                   if name.rsplit(".", 1)[-1] in ATTENTION_PROJECTIONS
                   and ".attention." in name and isinstance(mod, torch.nn.Linear)]
        if not targets:
            raise ValueError("no compatible attention projections matched")
        print(f"LoRA projection count {len(targets)}; example {targets[:8]}", flush=True)
        tuned = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
            bias="none", target_modules=targets,
        ))
    tuned.config.use_cache = False
    tuned.enable_input_require_grads()
    tuned.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tuned.print_trainable_parameters()
    return tuned

def tensor_batch(row):
    ids, labels = row
    return {"input_ids": torch.tensor([ids], device="cuda", dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), device="cuda", dtype=torch.long),
            "labels": torch.tensor([labels], device="cuda", dtype=torch.long), "use_cache": False}

@torch.no_grad()
def check_causality(model, tokenizer, row):
    was_training = model.training
    model.eval()
    prefix = prompt_ids(tokenizer, row["input"])
    ids, _ = training_row(tokenizer, row, 4096)
    def logits(tokens, at):
        x = torch.tensor([tokens], device="cuda", dtype=torch.long)
        return model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, at].float()
    standalone = logits(prefix, -1)
    with_suffix = logits(ids, len(prefix) - 1)
    difference = (standalone - with_suffix).abs()
    max_diff, mean_diff = difference.max().item(), difference.mean().item()
    print(f"Causal prefix probe: max={max_diff:.4f}, mean={mean_diff:.4f}", flush=True)
    if was_training:
        model.train()
    if not math.isfinite(max_diff) or max_diff > 2.0 or mean_diff > 0.20:
        raise RuntimeError("causal prefix check failed")

@torch.no_grad()
def dev_loss(model, samples, watch):
    model.eval()
    losses = []
    for sample in samples:
        watch.check()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses.append(model(**tensor_batch(sample)).loss.item())
    model.train()
    if not losses or any(not math.isfinite(loss) for loss in losses):
        raise RuntimeError("validation loss is not finite")
    return sum(losses) / len(losses)

def find_checkpoint(root):
    candidates = [path for path in root.glob("checkpoint-*")
                  if path.is_dir() and (path / "trainer.pt").is_file()
                  and (path / "adapter" / "adapter_config.json").is_file()
                  and path.name.split("-")[-1].isdigit()]
    return max(candidates, key=lambda path: int(path.name.split("-")[-1]), default=None)

def checkpoint(model, optimizer, scheduler, root, step, metadata):
    dest = root / f"checkpoint-{step:04d}"
    if dest.exists():
        return dest
    temp = root / f".writing-{step:04d}-{os.getpid()}"
    temp.mkdir()
    model.save_pretrained(temp / "adapter", safe_serialization=True)
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "config": metadata},
               temp / "trainer.pt")
    temp.rename(dest)
    print(f"Saved {dest.name}", flush=True)
    return dest

def checked_data_manifest(data):
    manifest = data / "manifest.json"
    approved = Path("runs/data-approved.sha256")
    if not approved.is_file():
        raise ValueError("training requires explicit approval of this data manifest")
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if approved.read_text().strip() != digest:
        raise ValueError("training data manifest changed after approval")
    metadata = json.loads(raw)
    names = {"train.jsonl", "validation.jsonl", "test.jsonl", "replay.jsonl"}
    if not metadata.get("generators") or set(metadata.get("data_sha256", {})) != names:
        raise ValueError("formal AI-generated dataset is incomplete")
    for name in names:
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != metadata["data_sha256"][name]:
            raise ValueError(f"training data file changed: {name}")
    return digest

def main(args):
    data = Path(args.data_dir)
    data_digest = checked_data_manifest(data)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    watch = GPUWatch()
    watch.check(force=True, free_min=20000 if args.precision == "nf4" else 22500)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    started = time.monotonic()
    previous = find_checkpoint(root)
    tokenizer, model = load_runtime(args.precision)
    train_rows = list(json_rows(data / "train.jsonl"))
    val_rows = list(json_rows(data / "validation.jsonl"))
    max_length = args.max_length
    if args.smoke:
        train_rows = train_rows[:16]
        val_rows = val_rows[:8]
    training = [training_row(tokenizer, row, max_length) for row in train_rows]
    validation = [training_row(tokenizer, row, max_length) for row in val_rows]
    lengths = [len(ids) for ids, _ in training + validation]
    print(f"Prepared {len(training)} train and {len(validation)} dev; max sequence={max(lengths)}")
    if args.smoke and not previous:
        check_causality(model, tokenizer, train_rows[0])
    tuned = attach_lora(model, args.rank, args.precision, previous)
    metadata = {"precision": args.precision, "rank": args.rank, "max_length": max_length,
                "data_manifest_sha256": data_digest, "seed": SEED, "lr": LR, "epochs": 2, "accumulation": 8, "smoke": args.smoke}
    tuned.train()
    parameters = [p for p in tuned.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR)
    accumulation = 8
    per_epoch = math.ceil(len(training) / accumulation)
    total_steps = 4 if args.smoke else 2 * per_epoch
    warmup_steps = max(1, int(total_steps * 0.03))
    def lr_factor(i):
        if i < warmup_steps:
            return (i + 1) / warmup_steps
        return max(0.05, (total_steps - i) / max(1, total_steps - warmup_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    step = 0
    if previous:
        state = torch.load(previous / "trainer.pt", map_location="cpu", weights_only=True)
        if state["config"] != metadata:
            raise ValueError("resume configuration differs from checkpoint")
        step = state["step"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        print(f"Resuming optimizer step {step}")
    best_path, best_loss = None, math.inf
    for item in root.glob("dev-*.json"):
        info = json.loads(item.read_text())
        if (info["loss"], info["checkpoint"]) < (best_loss, best_path or ""):
            best_loss, best_path = info["loss"], info["checkpoint"]
    optimizer.zero_grad(set_to_none=True)
    try:
        for epoch in range(2):
            ids = list(range(len(training)))
            random.Random(SEED + epoch).shuffle(ids)
            if not args.smoke:
                epoch_end = (epoch + 1) * per_epoch
                first_batch = max(0, step - epoch * per_epoch)
            else:
                epoch_end = (epoch + 1) * 2
                first_batch = max(0, step - epoch * 2)
            for batch_index in range(first_batch, per_epoch):
                if step >= epoch_end:
                    break
                watch.check()
                batch = ids[batch_index * accumulation:(batch_index + 1) * accumulation]
                total_loss = 0.0
                for row_index in batch:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = tuned(**tensor_batch(training[row_index])).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("training loss is not finite")
                    (loss / len(batch)).backward()
                    total_loss += loss.item() / len(batch)
                grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
                if not math.isfinite(grad) or (step == 0 and grad <= 0):
                    raise RuntimeError(f"invalid gradient norm: {grad}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                if args.smoke or step == 1 or step % 5 == 0:
                    peak = torch.cuda.max_memory_reserved() / 1024 ** 3
                    print(f"step={step}/{total_steps} loss={total_loss:.4f} grad={grad:.3f} "
                          f"peak_reserved_GiB={peak:.2f} elapsed_s={time.monotonic()-started:.1f}", flush=True)
                if step % 25 == 0:
                    checkpoint(tuned, optimizer, scheduler, root, step, metadata)
                watch.check()
            if step == epoch_end:
                saved = checkpoint(tuned, optimizer, scheduler, root, step, metadata)
                dev_path = root / f"dev-{step:04d}.json"
                if not dev_path.exists():
                    loss = dev_loss(tuned, validation, watch)
                    save_json(dev_path, {"checkpoint": saved.name, "loss": loss})
                    print(f"Validation {saved.name}: {loss:.4f}")
                    if loss < best_loss:
                        best_loss, best_path = loss, saved.name
    except YieldGPU:
        if step:
            checkpoint(tuned, optimizer, scheduler, root, step, metadata)
        raise
    if not best_path:
        raise RuntimeError("no validation checkpoint available")
    save_json(root / "completed.json", {**metadata, "steps": step, "best_dev_loss": best_loss,
                                       "best_adapter": f"{best_path}/adapter",
                                       "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
                                       "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024 ** 3,
                                       "elapsed_seconds_this_session": time.monotonic() - started})
    print(f"TRAIN_DONE {root / best_path / 'adapter'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--smoke", action="store_true")
    try:
        main(parser.parse_args())
    except YieldGPU as exc:
        print(f"YIELD_GPU {exc}", flush=True)
        raise SystemExit(75)
