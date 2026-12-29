"""Replay all list orders. Count stability by observation, never as six independent incidents."""

import argparse
from collections import defaultdict
from pathlib import Path

from pair_score import replay

from .augment import ORDERS, presentations
from .tools import HOME, THRESHOLD, dumps, ensure, lines

DEV_SERIES = {"80e556fe7790521d49dc2542", "713d6ec491ce1d86c8cb4a6b", "a6afcef2e32d372c4e39e8c6"}


def development():
    # Hold out whole acquisition series *before* creating alternative orders.
    refs = DEV_SERIES
    sources = lines(HOME / "audit/lineage.jsonl")
    dev = {s["snapshot"] for r in sources for s in r["source"] if s["reference"] in refs}
    rows = lines(HOME / "data/train.jsonl")
    keep = [
        row
        for row, origin in zip(rows, sources, strict=True)
        if not any(s["snapshot"] in dev for s in origin["source"])
    ]
    views = dict(lines(HOME / "data/train_views.jsonl"))
    ensure(len(keep) == 291 and len(dev) == 111, "development split")
    return keep, {sid: views[sid] for sid in sorted(dev)}


def report(predictions, originals):
    """Score by measurements only. The instrument-key joint score is reported separately."""
    views = dict(presentations(originals))
    observed = replay(predictions, views)
    groups = defaultdict(list)
    for key, step in observed.items():
        groups[key.split(".")[0]].append(step)
    ensure(all(len(g) == len(ORDERS) for g in groups.values()), "incomplete orders")

    def counts(rows):
        return {
            "n": len(rows),
            "proof": sum(x["proof"] for x in rows),
            "early_stop": sum(
                x["measured"] and x["answer"] == "below_limit" and x["path"] == "query_rx_changes"
                for x in rows
            ),
            "wrong_port": sum(bool(x["selected"]) and x["measured"] and not x["selected_hot"] for x in rows),
            "false_recheck": sum(not x["measured"] and x["answer"] == "recheck_rx" for x in rows),
            "invalid": sum(x["answer"] == "invalid" for x in rows),
        }

    def stable(rows):
        return sum(all(r["proof"] for r in group) for group in rows)

    mixed = [
        g
        for sid, g in groups.items()
        if 0 < sum(p["drop_db"] >= THRESHOLD for p in originals[sid]["changes"]["ports"]) < 3
    ]

    # Give every mixed observation equal weight. Depending on how many receivers qualify,
    # there are either two or four permutations with an eligible first receiver.
    def within_list(first):
        rates = []
        for group in mixed:
            subset = [r for r in group if r["first_is_hot"] == first]
            ensure(len(subset) in (2, 4), "missing first-position condition")
            rates.append(sum(r["proof"] for r in subset) / len(subset))
        return sum(rates) / len(rates) if rates else None

    hot = [s for s in observed.values() if s["measured"]]
    singles = {i: [] for i in range(3)}
    for k, view in views.items():
        hot_indices = [i for i, p in enumerate(view["changes"]["ports"]) if p["drop_db"] >= THRESHOLD]
        if len(hot_indices) == 1:
            singles[hot_indices[0]].append(observed[k])
    return {
        "observations": len(groups),
        "all_six": stable(groups.values()),
        "mixed": len(mixed),
        "mixed_all_six": stable(mixed),
        "mixed_first_eligible_rate": within_list(True),
        "mixed_skip_first_rate": within_list(False),
        # A rejected tool request supplies no decision. Count those under invalid instead.
        "changed_decision": sum(
            len({step["answer"] for step in g if step["answer"] != "invalid"}) > 1 for g in groups.values()
        ),
        "presentations": counts(list(observed.values())),
        "original": counts([s for k, s in observed.items() if k.endswith(".012")]),
        "sole_eligible": [counts(singles[i]) for i in range(3)],
        "first_eligible": counts([s for s in hot if s["first_is_hot"]]),
        "must_skip_first": counts([s for s in hot if not s["first_is_hot"]]),
        "below_threshold": counts([s for s in observed.values() if not s["measured"]]),
    }


def detailed(path, views, settings):
    """Partition all joint failures, counting physical measurement/setting disagreement first."""
    from .score import label

    raw = replay(path, views)
    ensure(set(raw) == set(settings), "missing settings")
    groups = defaultdict(list)
    for sid, info in raw.items():
        p = label(sid, info, settings[sid])
        if p["reset"]:
            continue
        if p["measured"] != p["actual"]:
            verdict = "conflict"
        elif p["passed"]:
            verdict = "passed"
        elif p["answer"] == "below_limit" and p["measured"] and p["path"] == "query_rx_changes":
            verdict = "early_stop"
        elif p["false_recheck"]:
            verdict = "false_recheck"
        elif p["answer"] == "invalid":
            verdict = "invalid"
        elif p["selected"] and not p["selected_hot"]:
            verdict = "wrong_port"
        else:
            verdict = "unsupported"
        groups[verdict].append(sid)
    steps = [s for k, s in raw.items() if settings[k]["kind"] != "reset"]
    skipped = [s for s in steps if s["measured"] and not s["first_is_hot"]]
    ensure(len(steps) == sum(map(len, groups.values())), "unclassified row")
    return {
        "n": len(steps),
        "proof": sum(s["proof"] for s in steps),
        "nonleading": len(skipped),
        "nonleading_proof": sum(s["proof"] for s in skipped),
        "outcomes": {key: len(value) for key, value in groups.items()},
        "failures": {key: value for key, value in groups.items() if key != "passed"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    samples = development()[1] if args.development else dict(lines(HOME / "data/views.jsonl"))
    print(dumps(report(args.predictions, samples)))
