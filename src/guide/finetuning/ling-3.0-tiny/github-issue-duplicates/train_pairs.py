"""Train one fresh attention LoRA using hard pairs from the training split."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from calibrate import calibration
from evaluate import removed
from metrics import SLOTS
from pairs import PAIR_WIDTH, check_splits, margins
from selector import CONFIG, batches, label_ids, load_model, load_rows, prompt, scores
from train import add_adapter
from transformers import get_cosine_schedule_with_warmup, set_seed


def encode(tokenizer, row, rivals):
    gold = SLOTS.find(row["label"])
    if (
        len(rivals) != 2
        or len(set(rivals)) != 2
        or any(i not in range(5) or i == gold for i in rivals)
    ):
        raise ValueError("Expected two distinct non-gold candidates")
    # Keep three positions per query to avoid recompiling kernels for each shape.
    # The first is ignored by both loss terms for a missing original.
    first = gold if gold >= 0 else rivals[0]
    return [prompt(tokenizer, row, i) for i in [first, *rivals]], gold >= 0


def objective(values, covered):
    # Give positives and negatives equal total weight, independent of their counts.
    positive, negatives = values[:, 0], values[:, 1:]
    denom = covered.sum().clamp(min=1)
    pos_loss = (F.softplus(-positive) * covered).sum() / denom
    neg_loss = F.softplus(negatives).mean()
    ranking = F.softplus(1.0 + negatives - positive[:, None]).mean(dim=1)
    return (pos_loss + neg_loss + (ranking * covered).sum() / denom) / 3


def train(args):
    set_seed(CONFIG["seed"])
    rows, validation = load_rows(args.train), load_rows(args.validation)
    check_splits([rows, validation])
    mined = json.loads(args.mined.read_text())
    if mined["sha256"] != hashlib.sha256(args.train.read_bytes()).hexdigest():
        raise ValueError("Mined negatives are for a different training file")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer, base = load_model(args.model)
    ids = label_ids(tokenizer, "YN")
    examples = [encode(tokenizer, row, mined["negatives"][row["id"]]) for row in rows]
    print(
        "Training queries",
        len(rows),
        "covered",
        sum(e[1] for e in examples),
        "negatives",
        2 * len(rows),
        flush=True,
    )
    model, first = add_adapter(base)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CONFIG["learning_rate"])
    size = CONFIG["batch_size"]
    steps = math.ceil(len(rows) / size) * CONFIG["epochs"]
    schedule = get_cosine_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    controls = list(removed(validation))
    best = -1
    history = []
    for epoch in range(1, CONFIG["epochs"] + 1):
        start = time.perf_counter()
        model.train()
        for layer in base.model.layers[:first]:
            layer.eval()
        random.shuffle(examples)
        total = 0
        for step, batch in enumerate(batches(examples, size), 1):
            optimizer.zero_grad(set_to_none=True)
            sequences = [s for triples, _ in batch for s in triples]
            mask = torch.tensor([covered for _, covered in batch], device="cuda")
            logits = scores(base, sequences, ids, pad_to=PAIR_WIDTH)
            loss = objective((logits[:, 0] - logits[:, 1]).view(-1, 3), mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
            if step == 1 or step % 10 == 0:
                print(
                    f"epoch={epoch} step={step} loss={loss.item():.3f} elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )
        model.eval()
        report = calibration(
            validation,
            margins(base, tokenizer, validation),
            margins(base, tokenizer, controls),
        )
        report.update(
            epoch=epoch,
            loss=total / len(rows),
            elapsed_s=time.perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if report["utility"] > best:
            best = report["utility"]
            model.save_pretrained(
                args.output, safe_serialization=True, save_embedding_layers=False
            )
            (args.output / "threshold.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
        print(json.dumps(report), flush=True)
        history.append(report)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "mined", "validation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    train(parser.parse_args())
