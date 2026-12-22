"""Measure warm single-question router latency and agreement with batched evaluation."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from observe import ARMS, P, read
from policy import choose
from route import Router
from selection import predictions


def benchmark(root, model, count):
    lock = json.loads((root / "results" / "selection.json").read_text())
    ref = f"{lock['recipe']}-{lock['seed']}"
    router = Router(root / "bundles" / lock["recipe"] / str(lock["seed"]), model)
    rows = [r for r in read(root / "data" / "questions.jsonl") if r["split"] == "val"]
    batch = predictions(root, rows, "val", ref)
    for x in rows[:3]:
        router(x["question"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    same = []
    diffs = []
    for q, x in zip(rows[:count], batch[:count], strict=True):
        t0 = perf_counter()
        r = router(q["question"])
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - t0))
        same.append(r["strategy"] == ARMS[choose(x["p"], x["tokens"])])
        diffs.extend(abs(r["estimates"][a]["success"] - p) for a, p in zip(ARMS, x["p"]))
    n = len(times)
    return {
        "model": ref,
        "device": torch.cuda.get_device_name(),
        "warmup": 3,
        "count": n,
        "median_ms": median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * n) - 1],
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "matched_decisions": sum(same),
        "mean_abs_probability_difference": mean(diffs),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--model", default=P["router"])
    p.add_argument("--count", type=int, default=64)
    a = p.parse_args()
    if not 1 <= a.count <= P["val"]:
        p.error("Choose a positive count within the validation set")
    result = benchmark(a.root, a.model, a.count)
    (a.root / "results" / "latency.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
