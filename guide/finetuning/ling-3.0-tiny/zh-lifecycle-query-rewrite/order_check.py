"""Does the adapter help beyond a constant shift? Offline A-D replay, Python 3.11+."""

import argparse
from bisect import bisect_left, bisect_right
import csv
from io import StringIO
import json
from statistics import mean
from zipfile import ZipFile

from lesson_search import RATES, priorities
from quickfit import ROOT, digest, expect
from replay import attribute, curves, read

ARCHIVE = "9831d669efe665d427b23d3c1b1ada62a98a9eaff87dae2be656428519c36a55"
HEADS = ("base", "lesson", "shift", "order")
REFERENCES = ("svm_all_tuned", "first")


def packet():
    """Only logits and rate indices are needed here. Labels and ranks stay in the worksheets."""
    path = ROOT / "order-lesson.zip"
    expect(digest(path.read_bytes()) == ARCHIVE, "Changed order lesson archive")
    with ZipFile(path) as data:
        scores = StringIO(data.read("scores.csv").decode("ascii"))
        offset = json.loads(data.read("offset.json"))
        adapter = data.read("adapter_model.safetensors")
        config = json.loads(data.read("adapter_config.json"))
    cache = {}
    for key, i, j, *values in list(csv.reader(scores))[1:]:
        z = list(map(float, values))
        shifted = [a + b for a, b in zip(z[4:8], offset, strict=True)]
        logits = dict(zip(HEADS, (z[:4], z[4:8], shifted, z[8:]), strict=True))
        cache[key] = (RATES[int(i)], RATES[int(j)]), logits
    expect(len(cache) == 2000, "Incomplete predictions")
    return cache, offset, adapter, config


def schedule(rows, cache):
    """Use identical candidate spellings, rates, priorities and tie breaks for every head."""
    for name in HEADS:
        queue = []
        for r in rows:
            key = r["id"]
            rates, predictions = cache[key]
            logits = predictions[name]
            options = [(r["number1"], rates[0]), (r["number2"], rates[1])]
            r[name] = [0, 0]
            r[name + "_gap"] = logits[0] - logits[1]
            for j, value in enumerate(priorities(logits, options)):
                tie = digest(f"{key}|{j}".encode())
                queue.append((-value, tie, r, j))
        for position, (_, _, r, j) in enumerate(sorted(queue), 1):
            r[name][j] = position


def auc(rows, name):
    """Compare the two single-fault logits directly, before applying the historical rates."""
    early, late = [
        sorted(r[name + "_gap"] for r in rows if r["gold"] == state)
        for state in ("10", "01")
    ]
    credit = sum(bisect_left(late, x) + bisect_right(late, x) for x in early)
    return credit / (2 * len(early) * len(late))


def choice(row, name):
    return int(row[name][1] < row[name][0])


def joint(row, name):
    j = choice(row, name)
    return row["gold"][j] == "1" and row["bare"][j] > 0


def run(ticket=None):
    cache, *_ = packet()
    batches = [read(tag) for tag in "ABCD"]
    rows = [r for batch in batches for r in batch]
    expect(
        len(rows) == len(cache) and {r["id"] for r in rows} == cache.keys(),
        "Different IDs",
    )
    for batch in batches:
        schedule(batch, cache)

    print(
        "One bare query per ticket. Joint = affected version AND source issue in top five."
    )
    print(
        "method          joint  early  late  both  source   AUC    joint by batch A B C D"
    )
    for name in HEADS + REFERENCES:
        hits = [r for r in rows if joint(r, name)]
        groups = [sum(r["gold"] == state for r in hits) for state in ("10", "01", "11")]
        found = sum(r["bare"][choice(r, name)] > 0 for r in rows)
        area = f"{auc(rows, name):.4f}" if name in HEADS else "     -"
        counts = [sum(joint(r, name) for r in batch) for batch in batches]
        print(
            f"{name:15} {len(hits):5} {groups[0]:6} {groups[1]:5} {groups[2]:5} "
            f"{found:7} {area:>7}   ",
            *counts,
        )
    print("Paired joint hits (order wins / losses)")
    for name in ("base", "lesson", "shift", *REFERENCES):
        diff = [int(joint(r, "order")) - int(joint(r, name)) for r in rows]
        print(f"vs {name:14} {diff.count(1)} / {diff.count(-1)}")
    print("Choices correct on early-only / late-only tickets (ignore source rank)")
    for name in HEADS:
        for state in ("10", "01"):
            group = [r for r in rows if r["gold"] == state]
            n = sum(r["gold"][choice(r, name)] == "1" for r in group)
            print(f"{name} {state} {n}/{len(group)} ({n / len(group):.2%})", end="  ")
        print()

    print("Separate shared queues. Mean ordinary/strict coverage over prefixes 1..K")
    for name in HEADS:
        traces = [curves(batch, name, "bare") for batch in batches]
        print(f"{name:15}", end="")
        for k in (10, 100, 1000):
            a, b = [mean(t[i] for trace in traces for t in trace[:k]) for i in (0, 1)]
            print(f" K={k} {a:.3f}/{b:.3f}", end="")
        print()
    change = [attribute(batch, "order", "lesson") for batch in batches]
    print(
        "Strict change vs lesson, full queue (required / extra timing)",
        *(round(mean(d[k] for d in change), 4) for k in ("needed", "extra")),
    )
    if ticket:
        expect(ticket in cache, "Use an A-D ID such as a001")
        row = next(r for r in rows if r["id"] == ticket)
        print(ticket, row["repo"], row["issue"], "gold", row["gold"])
        for name in HEADS + REFERENCES:
            j = choice(row, name)
            print(
                name,
                row[f"number{j + 1}"],
                "top-five rank (0 = miss)",
                row["bare"][j],
                "joint",
                joint(row, name),
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ticket", help="Inspect a single decision after scoring all tickets"
    )
    run(parser.parse_args().ticket)
