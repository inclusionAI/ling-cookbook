"""Export or replay compact reference data without GPU dependencies or question text."""

import argparse
import json
from pathlib import Path
from statistics import mean

from allocate import allocate
from observe import ARMS, P, dump, read
from policy import BUDGETS, MODES, PRICES, choose, utility
from selection import predictions


def export(base, dest):
    metrics = json.loads((base / "results" / "metrics.json").read_text())
    test = read(base / "data" / "test.jsonl")
    preds = predictions(base, test, "test", metrics["deployment"])
    dest.mkdir(parents=True, exist_ok=True)
    dump(
        dest / "routes.jsonl",
        [
            {
                "id": q["id"],
                "ok": q["ok"],
                "actual": q["tokens"],
                "p": x["p"],
                "tokens": x["tokens"],
            }
            for q, x in zip(test, preds, strict=True)
        ],
    )
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def measure(rows, idx, price):
    correct = sum(x["ok"][j] for x, j in zip(rows, idx, strict=True))
    actual = mean(x["actual"][j] for x, j in zip(rows, idx))
    return {
        "correct": correct,
        "tokens": round(actual, 8),
        "counts": [idx.count(i) for i in range(len(ARMS))],
        "utility": round(utility(correct / len(rows), actual, price), 8),
    }


def check(folder):
    rows = read(folder / "routes.jsonl")
    metrics = json.loads((folder / "metrics.json").read_text())
    ref = metrics["deployment"]
    if len(rows) != P["test"] or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Expected the complete test split")
    for mode in MODES:
        for price in PRICES:
            indices = [choose(x["p"], x["tokens"], price, mode) for x in rows]
            got = measure(rows, indices, price)
            expected = metrics[mode][str(price)]["policies"][ref]
            if any(expected[k] != v for k, v in got.items()):
                raise ValueError((mode, price, got))
        for limit in BUDGETS:
            indices = allocate(rows, limit, mode)
            got = measure(rows, indices, P["cost_per_100"])
            expected = metrics[mode + "_budgets"][str(limit)]["selected"]
            if any(expected[k] != v for k, v in got.items()):
                raise ValueError((mode, limit, got))
    print(ref, len(rows), "questions verified at all prices and budgets")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, help="Experiment directory containing full results")
    p.add_argument("--folder", type=Path, default=Path("reference"))
    a = p.parse_args()
    if a.export:
        export(a.export, a.folder)
    check(a.folder)
