"""Run the same calibrated decision rule on the base LM or either adapter."""

import argparse
import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path

from calibrate import calibration, choose, confidence, refine
from evaluate import check_weights, evaluate, removed
from metrics import accepted_stats, pointwise, rotate, summarize
from pairs import check_splits, margins
from selector import CONFIG, load_model, load_rows


def single_queries(base, tokenizer, rows, decide, predictions):
    import torch

    margins(base, tokenizer, rows[:1])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, answers = [], []
    for row in rows:
        start = time.perf_counter()
        answers.append(decide(margins(base, tokenizer, [row])[0]))
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    result = summarize(rows, answers)
    result.update(accepted_stats(rows, answers))
    result.update(
        p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        batch_agreement=sum(a == b for a, b in zip(answers, predictions)) / len(rows),
    )
    return result


def benchmark(base, tokenizer, rows, decide, measure):
    import torch

    margins(base, tokenizer, rows[:8])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    values = margins(base, tokenizer, rows)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    # Re-run the model on reordered inputs. Do not just permute stored scores.
    rotations = margins(base, tokenizer, [rotate(r) for r in rows])
    controls = margins(base, tokenizer, list(removed(rows)))
    predictions = [decide(v) for v in values]
    result = summarize(rows, predictions, [decide(v) for v in rotations])
    result.update(accepted_stats(rows, predictions))
    result.update(
        batch_elapsed_s=elapsed,
        batch_peak_mib=peak,
        removed_n=len(controls),
        removed_false_selections=sum(decide(v) != "N" for v in controls),
    )
    if measure:
        result["single_query"] = single_queries(
            base, tokenizer, rows, decide, predictions
        )
    return {
        "rank_only": summarize(rows, [confidence(v)[0] for v in values]),
        "pair_zero": summarize(rows, [pointwise(v) for v in values]),
        "confidence_zero": summarize(rows, [choose(v, 0.0) for v in values]),
        "pair_calibrated": result,
    }


def main():
    import torch
    from peft import PeftModel
    from transformers import set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "train", "validation", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--latency",
        action="store_true",
        help="Also run every query of the first dataset individually",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Calibrate the frozen checkpoint on a finer grid and compare pair scorers",
    )
    args = parser.parse_args()
    if len({p.stem for p in args.data}) != len(args.data):
        parser.error("Use distinct dataset names")
    set_seed(CONFIG["seed"])
    validation = load_rows(args.validation)
    tokenizer, base = load_model(args.model)
    saved = None
    if args.adapter:
        tuned = PeftModel.from_pretrained(
            base, args.adapter, local_files_only=True
        ).eval()
        check_weights(tuned, args.adapter)
        base = tuned.get_base_model()
        path = args.adapter / "threshold.json"
        if path.is_file():
            saved = json.loads(path.read_text())

    values = margins(base, tokenizer, validation)
    controls = margins(base, tokenizer, list(removed(validation)))
    options = []
    if args.refine:
        fit, options = refine(validation, values, controls)
        threshold, method = fit["threshold"], fit["method"]
    else:
        fit = calibration(validation, values, controls)
        threshold, method = (saved or fit)["threshold"], "relative"
    decide = partial(choose, threshold=threshold, method=method)

    replay = summarize(validation, [decide(v) for v in values])
    replay["removed_n"] = len(controls)
    replay["removed_false_rate"] = sum(decide(v) != "N" for v in controls) / len(
        controls
    )
    report = {
        "threshold": threshold,
        "method": method,
        "validation_options": options,
        "validation_fit": fit,
        "validation_replay": replay,
        "splits": {},
    }
    if saved:
        report["saved_epoch"] = saved["epoch"]
    print("threshold", threshold, "validation", json.dumps(replay), flush=True)
    datasets = [load_rows(path) for path in args.data]
    check_splits([load_rows(args.train), validation, *datasets])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i, (path, rows) in enumerate(zip(args.data, datasets)):
        result = benchmark(base, tokenizer, rows, decide, args.latency and i == 0)
        if all("bm25_top1" in row for row in rows):
            result["bm25"] = summarize(rows, [row["bm25_top1"] for row in rows])
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(path.stem, "pair", json.dumps(result["pair_calibrated"]), flush=True)
        if not saved and not args.refine:
            # Keep the original listwise decision and its 8-query batch size.
            with torch.no_grad():
                result["list"] = evaluate(base, tokenizer, rows, False, 0)
            print(path.stem, "list", json.dumps(result["list"]), flush=True)
        report["splits"][path.stem] = result
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
