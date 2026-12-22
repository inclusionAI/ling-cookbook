"""Offline replay from raw observations and independent question-only predictions."""

import argparse
import json
import random
from bisect import bisect_right
from pathlib import Path
from statistics import mean, pstdev

from allocate import allocate
from assemble import assemble
from observe import ARMS, P, digest, read
from policy import BUDGETS, MODES, PRICES, RECIPES, SEEDS, choose, runs, utility
from selection import choices, lock, predictions


def replay(rows, idx, price):
    if len(rows) != len(idx) or not rows:
        raise ValueError("Incomplete decisions")
    out = {
        k: mean(q[k][j] for q, j in zip(rows, idx))
        for k in ("ok", "tokens", "thinking_tokens", "prefill", "capped", "unclosed")
    }
    return dict(
        out,
        correct=sum(q["ok"][j] for q, j in zip(rows, idx)),
        counts=[idx.count(i) for i in range(len(ARMS))],
        utility=utility(out["ok"], out["tokens"], price),
    )


def length_predictions(train, test):
    # A cheap baseline: estimate per-arm means within five train-only word-count bins.
    sizes = sorted(len(q["question"].split()) for q in train)
    cuts = [sizes[len(sizes) * i // 5] for i in range(1, 5)]

    def bucket(q):
        return bisect_right(cuts, len(q["question"].split()))

    groups = [[q for q in train if bucket(q) == i] for i in range(5)]

    def avg(group, field):
        return list(map(mean, zip(*(q[field] for q in group))))

    return [
        {
            "p": avg(groups[bucket(q)] or train, "ok"),
            "tokens": avg(groups[bucket(q)] or train, "tokens"),
        }
        for q in test
    ]


def paired(rows, left, right, price, trials=5000):
    # One draw resamples complete questions, including all outcomes for each policy.
    diffs = [
        (int(q["ok"][a]) - int(q["ok"][b]), q["tokens"][a] - q["tokens"][b])
        for q, a, b in zip(rows, left, right, strict=True)
    ]
    n = len(diffs)
    rng = random.Random(P["seed"])
    samples = []
    for _ in range(trials):
        pairs = rng.choices(diffs, k=n)
        a, t = [sum(x) / n for x in zip(*pairs)]
        samples.append((a, t, utility(a, t, price)))
    result = {}
    for key, vector in zip(("accuracy", "tokens", "utility"), zip(*samples)):
        v = sorted(vector)
        result[key] = [v[int(trials * 0.025)], v[int(trials * 0.975)]]
    return {
        "ci95": result,
        "wins": sum(a > 0 for a, t in diffs),
        "losses": sum(a < 0 for a, t in diffs),
    }


def fixed_frontier(points, limit):
    # Accuracy attainable by randomizing between two fixed arms, ignoring the question.
    feasible = [x["ok"] for x in points if x["tokens"] <= limit]
    for a in points:
        for b in points:
            if a["tokens"] < limit < b["tokens"]:
                f = (limit - a["tokens"]) / (b["tokens"] - a["tokens"])
                feasible.append((1 - f) * a["ok"] + f * b["ok"])
    return max(feasible, default=None)


def budget_intervals(rows, arms, assignments, trials=5000):
    """Conditional paired bootstrap. Keep the deployed batch assignments fixed."""
    records = []
    for i, row in enumerate(rows):
        ids = list(range(len(arms))) + [assignment[i] for assignment in assignments.values()]
        records.append([int(row["ok"][j]) for j in ids] + [row["tokens"][j] for j in ids])
    samples = {k: [] for k in assignments}
    rng = random.Random(P["seed"])
    n = len(rows)
    m = len(arms) + len(assignments)
    for _ in range(trials):
        sums = [sum(column) / n for column in zip(*rng.choices(records, k=n))]
        fixed = [{"ok": sums[i], "tokens": sums[i + m]} for i in range(len(arms))]
        for j, k in enumerate(assignments, start=len(arms)):
            baseline = fixed_frontier(fixed, sums[j + m])
            if baseline is not None:
                samples[k].append(sums[j] - baseline)
    return {k: [sorted(v)[int(len(v) * q)] for q in (0.025, 0.975)] for k, v in samples.items()}


def replay_all(root):
    chosen = json.loads((root / "results" / "selection.json").read_text())
    if chosen != lock(root):
        raise ValueError("Validation selection or weights changed")
    data = root / "data"
    train, val, test = [assemble(data, s) for s in ("train", "val", "test")]
    complete = train + val + test
    if any(len({r[k] for r in complete}) != len(complete) for k in ("id", "question")):
        raise ValueError("Overlapping splits")
    for s, rows in zip(("train", "val", "test"), (train, val, test)):
        if read(data / (s + ".jsonl")) != rows:
            raise ValueError("Labels differ from raw outcomes")
    all_preds = {name: predictions(root, test, "test", name) for _, _, name in runs()}
    live = read(root / "predictions" / "serving.jsonl")
    for r, q in zip(live, test, strict=True):
        if (
            r["id"] != q["id"]
            or r["question_sha256"] != digest(q["question"].strip().encode())
            or ARMS[choose(r["p"], r["tokens"])] != r["strategy"]
        ):
            raise ValueError("Single-request decision mismatch")
    all_preds["serving"] = live
    raw = all_preds[f"head-{P['seed']}"]
    lengths = length_predictions(train, test)
    ref = f"{chosen['recipe']}-{chosen['seed']}"
    n = len(test)
    metrics = {"deployment": ref, "test": n, "router_tokens": mean(r["size"] for r in raw)}
    for mode in MODES:
        arms = ARMS[:4] if mode == "native" else ARMS
        fixed = {a: [i] * n for i, a in enumerate(arms)}
        raw_idx = [max(range(len(arms)), key=lambda j: r["raw"][j]) for r in raw]
        tables = {}
        for price in PRICES:
            idx = {
                **fixed,
                "raw": raw_idx,
                "length": choices(lengths, price, mode),
                "oracle": [choose(q["ok"], q["tokens"], price, mode) for q in test],
            }
            idx.update({name: choices(pred, price, mode) for name, pred in all_preds.items()})
            decisions = {k: replay(test, v, price) for k, v in idx.items()}
            main = decisions[ref]
            frontier = fixed_frontier([decisions[k] for k in arms], main["tokens"])
            seeds = {}
            for r in RECIPES:
                score = [decisions[f"{r}-{seed}"]["utility"] for seed in SEEDS]
                seeds[r] = {"mean": mean(score), "sd": pstdev(score)}
            entry = {"policies": decisions, "fixed_mix_accuracy": frontier, "seeds": seeds}
            entry["same_as_serving"] = sum(a == b for a, b in zip(idx[ref], idx["serving"]))
            if price == P["cost_per_100"]:
                best = max(
                    arms, key=lambda a: replay(val, [ARMS.index(a)] * len(val), price)["utility"]
                )
                entry["val_best_fixed"] = best
                entry["against"] = {
                    k: paired(test, idx[ref], idx[k], price)
                    for k in dict.fromkeys(["raw", "length", best, f"head-{P['seed']}"])
                    if k != ref
                }
            tables[str(price)] = entry
        metrics[mode] = tables
        budgets = {}
        assignments = {}
        points = [tables["0.0"]["policies"][a] for a in arms]
        for limit in BUDGETS:
            costs = {}
            for label, preds in (
                ("length", lengths),
                ("selected", all_preds[ref]),
                ("serving", live),
                *((recipe, all_preds[f"{recipe}-{P['seed']}"]) for recipe in RECIPES),
            ):
                ids = allocate(preds, limit, mode)
                if label == "selected":
                    assignments[str(limit)] = ids
                out = replay(test, ids, P["cost_per_100"])
                out["predicted_tokens"] = mean(x["tokens"][j] for x, j in zip(preds, ids))
                out["fixed_mix_accuracy"] = fixed_frontier(points, out["tokens"])
                costs[label] = out
            budgets[str(limit)] = costs
        for key, interval in budget_intervals(test, arms, assignments).items():
            budgets[key]["selected"]["fixed_mix_gap_ci95"] = interval
        metrics[mode + "_budgets"] = budgets
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = replay_all(args.root)
    path = args.root / "results" / "metrics.json"

    # Round floating summaries for portable replay across supported Python versions.
    def rounded(v):
        if isinstance(v, dict):
            return {k: rounded(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rounded(x) for x in v]
        return round(v, 8) if isinstance(v, float) else v

    result = rounded(result)
    if args.check:
        if json.loads(path.read_text()) != result:
            raise ValueError("Stored metrics do not match replay")
        print("Replay verified")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    for mode in MODES:
        print(mode, result["deployment"])
        for price, x in result[mode].items():
            r = x["policies"][result["deployment"]]
            print(price, r["correct"], round(r["tokens"], 2), r["counts"])
