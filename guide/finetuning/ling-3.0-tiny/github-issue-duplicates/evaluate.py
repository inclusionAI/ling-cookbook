"""Compare the frozen and adapted model on identical, ordered candidates."""

import argparse
import json
import math
import random
import time
import warnings
from pathlib import Path

from metrics import SLOTS, accepted_stats, pointwise, rotate, summarize
from pairs import check_splits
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


def removed(rows):
    """Substitute the next retrieved issue in the original's slot."""
    for row in rows:
        if row["label"] == "N" or not row.get("extra_candidate"):
            continue
        texts = row["candidates"].copy()
        texts[SLOTS.index(row["label"])] = row["extra_candidate"]
        yield {
            "id": row["id"],
            "query": row["query"],
            "candidates": texts,
            "label": "N",
        }


def predict(base, tokenizer, rows, pairwise=False, batch_size=8):
    import torch

    ids = label_ids(tokenizer, "YN" if pairwise else LABELS)
    answers = []
    for group in batches(rows, batch_size):
        if pairwise:
            prompts = [prompt(tokenizer, r, i) for r in group for i in range(5)]
            logits = scores(base, prompts, ids)
            margins = (logits[:, 0] - logits[:, 1]).reshape(-1, 5)
            answers.extend(pointwise(values) for values in margins.tolist())
        else:
            logits = scores(base, [prompt(tokenizer, r) for r in group], ids)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits")
            answers.extend(LABELS[i] for i in logits.argmax(1).tolist())
    return answers


def measure(base, tokenizer, rows, pairwise, answers, count):
    import torch

    # A single query per call, including tokenization and the device-to-host copy.
    predict(base, tokenizer, rows[:1], pairwise)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    indices = random.Random(CONFIG["seed"]).sample(
        range(len(rows)), min(count, len(rows))
    )
    matches = 0
    predictions = []
    for index in indices:
        start = time.perf_counter()
        result = predict(base, tokenizer, [rows[index]], pairwise)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        matches += result[0] == answers[index]
        predictions.append(result[0])
    return {
        "queries": len(times),
        "metrics": summarize([rows[i] for i in indices], predictions),
        "batch_agreement": matches / len(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def evaluate(base, tokenizer, rows, pairwise, latency):
    import torch

    predict(base, tokenizer, rows[:8], pairwise)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    answers = predict(base, tokenizer, rows, pairwise)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    rotated = None
    if not pairwise:
        rotated = predict(base, tokenizer, [rotate(row) for row in rows])
    metrics = summarize(rows, answers, rotated)
    metrics.update(accepted_stats(rows, answers))
    metrics.update(batch_elapsed_s=elapsed, batch_peak_mib=peak)
    controls = list(removed(rows))
    if controls:
        control_answers = predict(base, tokenizer, controls, pairwise)
        metrics.update(
            removed_n=len(controls),
            removed_false_selections=sum(a != "N" for a in control_answers),
        )
    if latency:
        metrics["single_query"] = measure(
            base, tokenizer, rows, pairwise, answers, latency
        )
    return metrics


def check_weights(tuned, adapter):
    """Check the loaded LoRA tensors against the local checkpoint."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(adapter / "adapter_model.safetensors")
    loaded = get_peft_model_state_dict(tuned, save_embedding_layers=False)
    if (
        not saved
        or saved.keys() != loaded.keys()
        or any(not torch.equal(t.cpu(), saved[name]) for name, t in loaded.items())
    ):
        raise ValueError("Reloaded tensors differ from the saved adapter")


def check_reload(tuned, tokenizer, adapter, validation):
    """Separate weight integrity from possible numerical drift in BF16 MoE inference."""
    import torch

    check_weights(tuned, adapter)
    history = json.loads((adapter / "history.json").read_text())
    best = max(history, key=lambda h: h["validation"]["balanced_accuracy"])
    base = tuned.get_base_model()
    with torch.no_grad():
        answers = predict(base, tokenizer, validation)
        repeat = predict(base, tokenizer, validation)
    if answers != repeat:
        raise ValueError("Validation predictions changed on an identical second pass")
    replay = summarize(validation, answers)
    if replay != best["validation"]:
        warnings.warn(
            "Validation metrics shifted after reload. Inspect validation_replay."
        )
    return {
        "exact_weights": True,
        "repeat_identical": True,
        "epoch": best["epoch"],
        "training": best["validation"],
        "reloaded": replay,
    }


def main():
    import torch
    from peft import PeftModel
    from transformers import set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--train", type=Path, help="Check the training IDs against validation and test"
    )
    parser.add_argument(
        "--validation", type=Path, help="Replay validation on the saved adapter"
    )
    parser.add_argument("--data", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--pairs", action="store_true", help="Also run the Y/N pair scoring diagnostic"
    )
    parser.add_argument(
        "--latency",
        type=int,
        default=0,
        help="Time N sampled queries on the first dataset",
    )
    args = parser.parse_args()
    set_seed(CONFIG["seed"])
    if args.validation and not args.adapter:
        parser.error("--validation requires --adapter")
    if args.latency < 0 or len({p.stem for p in args.data}) != len(args.data):
        parser.error("Provide non-negative latency count and distinct dataset names")
    datasets = {p.stem: load_rows(p) for p in args.data}
    validation = load_rows(args.validation) if args.validation else []
    check_splits(
        [load_rows(args.train) if args.train else [], validation, *datasets.values()]
    )
    reports = {name: {} for name in datasets}
    for name, rows in datasets.items():
        if all("bm25_top1" in row for row in rows):
            reports[name]["bm25"] = summarize(rows, [r["bm25_top1"] for r in rows])
    tokenizer, base = load_model(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for variant in ("base", "lora") if args.adapter else ("base",):
        if variant == "lora":
            tuned = PeftModel.from_pretrained(
                base, args.adapter, local_files_only=True
            ).eval()
            base = tuned.get_base_model()
            if args.validation:
                replay = check_reload(tuned, tokenizer, args.adapter, validation)
                print("validation replay", json.dumps(replay), flush=True)
                reports["validation_replay"] = replay
        for index, (name, rows) in enumerate(datasets.items()):
            for pairwise in [False, True] if args.pairs else [False]:
                key = variant + ("_pairs" if pairwise else "_list")
                with torch.no_grad():
                    report = evaluate(
                        base,
                        tokenizer,
                        rows,
                        pairwise,
                        args.latency if index == 0 else 0,
                    )
                reports[name][key] = report
                print(name, key, json.dumps(report), flush=True)
                args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
