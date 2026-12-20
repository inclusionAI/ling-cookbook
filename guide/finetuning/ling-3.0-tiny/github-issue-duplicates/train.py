"""Train a BF16 attention LoRA on six-way duplicate selection."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from metrics import summarize
from pairs import check_splits
from peft import LoraConfig, get_peft_model
from selector import (
    CONFIG,
    LABELS,
    batches,
    label_ids,
    load_model,
    load_rows,
    prompt,
    scores,
)
from transformers import get_cosine_schedule_with_warmup, set_seed


def encode(tokenizer, rows):
    return [(prompt(tokenizer, row), LABELS.index(row["label"])) for row in rows]


def add_adapter(base):
    depth = base.config.num_hidden_layers
    first = depth - CONFIG["last_layers"]
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=CONFIG["rank"],
        lora_alpha=CONFIG["alpha"],
        target_modules=CONFIG["target_modules"],
        layers_to_transform=list(range(first, depth)),
        lora_dropout=0,
        bias="none",
    )
    model = get_peft_model(base, config)
    model.peft_config["default"].base_model_name_or_path = "inclusionAI/Ling-3.0-tiny"
    model.print_trainable_parameters()
    return model, first


def train(args):
    set_seed(CONFIG["seed"])
    train_rows, validation = load_rows(args.train), load_rows(args.validation)
    check_splits([train_rows, validation])
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer, base = load_model(args.model)
    token_ids = label_ids(tokenizer, LABELS)
    train_set = encode(tokenizer, train_rows)
    valid_set = encode(tokenizer, validation)
    model, first = add_adapter(base)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CONFIG["learning_rate"])
    size = CONFIG["batch_size"]
    steps = math.ceil(len(train_set) / size) * CONFIG["epochs"]
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    best = -1
    history = []
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        # The checkpoint's inference MoE runs under no_grad. Only use that
        # fast path in the frozen prefix, before any trainable projection.
        for layer in base.model.layers[:first]:
            layer.eval()
        random.shuffle(train_set)
        total_loss = 0.0
        start = time.perf_counter()
        for step, batch in enumerate(batches(train_set, size), 1):
            optimizer.zero_grad(set_to_none=True)
            sequences, targets = zip(*batch)
            logits = scores(base, sequences, token_ids)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor(targets, device="cuda")
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total_loss += loss.item() * len(batch)
            if step == 1 or step % 10 == 0:
                print(
                    f"epoch={epoch} batch={step} loss={loss.item():.3f} elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )
        model.eval()
        predictions = []
        with torch.no_grad():
            for batch in batches(valid_set, size):
                logits = scores(base, [s for s, _ in batch], token_ids)
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite validation logits")
                predictions.extend(LABELS[i] for i in logits.argmax(1).tolist())
        metrics = summarize(validation, predictions)
        objective = metrics["balanced_accuracy"]
        if objective is None:
            raise ValueError("Validation needs both covered and missing originals")
        if objective > best:
            best = objective
            model.save_pretrained(args.output, safe_serialization=True)
        report = {
            "epoch": epoch,
            "loss": total_loss / len(train_set),
            "validation": metrics,
            "elapsed_s": time.perf_counter() - start,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        print(json.dumps(report), flush=True)
        history.append(report)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "validation", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    train(parser.parse_args())
