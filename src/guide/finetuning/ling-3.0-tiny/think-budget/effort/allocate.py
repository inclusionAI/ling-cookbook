"""Batch routing at a user-specified *predicted* mean output budget."""

import argparse
import math
from pathlib import Path

from observe import ARMS, P, digest, dump, read, strategy
from policy import MODES, choose


def allocate(preds, budget, mode="native"):
    if not preds or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Pass a nonempty batch and a positive finite budget")
    limit = budget * len(preds)

    # Each request has a nonincreasing chosen cost as the price increases.
    def at(price):
        return [choose(x["p"], x["tokens"], price, mode) for x in preds]

    def cost(ids):
        return math.fsum(x["tokens"][i] for x, i in zip(preds, ids))

    free = at(0)
    if cost(free) <= limit:
        return free
    n = len(ARMS) - int(mode == "native")
    minimum = [min(range(n), key=lambda j: (x["tokens"][j], -x["p"][j])) for x in preds]
    if cost(minimum) > limit:
        raise ValueError(f"Budget below cheapest prediction ({cost(minimum) / len(preds):.2f})")
    lo, hi = 0.0, 1.0
    while cost(at(hi)) > limit and hi < 2**40:
        hi *= 2
    best = minimum
    for _ in range(40):
        mid = (lo + hi) * 0.5
        trial = at(mid)
        if cost(trial) > limit:
            lo = mid
        else:
            hi = mid
            best = trial
    # Split tied thresholds deterministically instead of dropping an entire bucket.
    left = limit - cost(best)
    for i, (x, j) in enumerate(zip(preds, at(lo))):
        extra = x["tokens"][j] - x["tokens"][best[i]]
        if 0 < extra <= left and x["p"][j] > x["p"][best[i]]:
            best[i] = j
            left -= extra
    return best


if __name__ == "__main__":
    import json

    from route import Router

    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--budget", required=True, type=float)
    p.add_argument("--mode", choices=MODES, default="native")
    p.add_argument("--model", default=P["router"])
    p.add_argument("--bundle", type=Path)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Choose a distinct output path")
    if not args.bundle:
        selected = json.loads(Path("results/selection.json").read_text())
        args.bundle = Path("bundles") / selected["recipe"] / str(selected["seed"])
    router = Router(args.bundle, args.model)
    rows = read(args.input)
    preds = []
    for row in rows:
        est = router(row["question"])["estimates"]
        preds.append(
            {"p": [est[a]["success"] for a in ARMS], "tokens": [est[a]["tokens"] for a in ARMS]}
        )
    idx = allocate(preds, args.budget, args.mode)
    plans = [
        dict(
            id=q.get("id", i),
            question_sha256=digest(q["question"].strip().encode()),
            strategy=ARMS[j],
            expected_tokens=x["tokens"][j],
            success=x["p"][j],
            **strategy(ARMS[j]),
        )
        for i, (q, x, j) in enumerate(zip(rows, preds, idx))
    ]
    dump(args.output, plans)
    print("Predicted mean output", sum(x["expected_tokens"] for x in plans) / len(plans))
