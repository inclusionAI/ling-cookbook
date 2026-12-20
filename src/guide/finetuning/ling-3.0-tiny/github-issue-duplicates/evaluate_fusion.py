"""Evaluate a locked fusion run and matched controls from cached GPU predictions."""

import argparse
import json
from pathlib import Path

from calibrate import choose
from fusion import category, decide, propose
from metrics import accepted_stats, summarize
from pairs import check_splits
from selector import load_rows
from train_fusion import dataset, digest_file


def report(rows, choices):
    if len(rows) != len(choices):
        raise ValueError("Row count and prediction count differ")
    groups = {k: [] for k in ("hit", "miss", "new", "removed")}
    labels, preds = [], []
    for row, answer in zip(rows, choices):
        kind = category(row)
        groups[kind].append((row["label"], answer))
        if kind != "removed":
            labels.append(row)
            preds.append(answer)
    result = summarize(labels, preds)
    result.update(accepted_stats(labels, preds))
    result["correct"] = sum(r["label"] == p for r, p in zip(labels, preds))
    for kind, items in groups.items():
        result[kind + "_n"] = len(items)
        result[kind + ("_correct" if kind == "hit" else "_false")] = sum(
            p == g if kind == "hit" else p != "N" for g, p in items
        )
    return result


def evaluate_group(all_samples, run, previous):
    rows = [r for r, _ in all_samples["round2"]]
    scores = {"bm25_top1": report(rows, [r["bm25_top1"] for r in rows])}
    for name, model in run["models"].items():
        samples = all_samples[model["source"] or "round2"]
        scores[name] = report(rows, [decide(r, v, model) for r, v in samples])
        if name.endswith("_threshold"):
            scores[name.removesuffix("_threshold") + "_rank"] = report(
                rows, [propose(r, v, model).label for r, v in samples]
            )
    for name, rule in previous.items():
        samples = all_samples[name]
        scores[name + "_previous"] = report(
            rows, [choose(v, rule["threshold"], rule["method"]) for _, v in samples]
        )
    return scores


def evaluate(args):
    run = json.loads(args.heads.read_text())
    for variant, scorer in run["scorers"].items():
        if json.loads((args.cache / variant / "scorer.json").read_text()) != scorer:
            raise ValueError(f"Scorer configuration changed for {variant}")
    previous = {}
    if args.previous:
        for name in run["source"]:
            original = json.loads(
                (args.previous / (name + "-refined.json")).read_text()
            )
            previous[name] = {k: original[k] for k in ("threshold", "method")}
    if len(set(args.splits)) != len(args.splits) or set(args.splits) & (
        set(run["splits"]) | {"all"}
    ):
        raise ValueError("Use distinct test sets only")
    groups = []
    for name, sha in run["splits"].items():
        path = args.data / (name + ".jsonl")
        if digest_file(path) != sha:
            raise ValueError("Fitting split has changed")
        groups.append(load_rows(path))
    tests = {name: args.data / (name + ".jsonl") for name in args.splits}
    check_splits(groups + [load_rows(path) for path in tests.values()])
    result = {
        "heads": digest_file(args.heads),
        "data": {n: digest_file(p) for n, p in tests.items()},
        "previous": previous,
        "splits": {},
    }
    combined = {name: [] for name in run["source"]}
    for split in args.splits:
        samples = {}
        for name, digest in run["source"].items():
            samples[name] = dataset(args.data, args.cache / name, split, digest)
            combined[name].extend(samples[name])
        result["splits"][split] = evaluate_group(samples, run, previous)
    result["splits"]["all"] = evaluate_group(combined, run, previous)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for split, reports in result["splits"].items():
        print(split, {name: r["correct"] for name, r in reports.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "cache", "heads", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument(
        "--previous", type=Path, help="Directory with the previous *-refined.json files"
    )
    parser.add_argument("--splits", nargs="+", required=True)
    evaluate(parser.parse_args())
