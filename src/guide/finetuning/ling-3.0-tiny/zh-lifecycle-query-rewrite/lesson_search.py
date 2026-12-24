"""Use your freshly trained adapter to order 128 searches for 64 archived examples. No network."""

import argparse
from pathlib import Path
import json
import math
import re
from statistics import mean
from urllib.parse import urlsplit

from quickfit import (
    ROOT,
    SIZES,
    STATES,
    expect,
    digest,
    read_rows,
    features,
    reload_weights,
    probability,
    scores,
    lesson_member,
    examples,
    compressed,
)
from replay import read, curves, attribute

VERSION = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,5}){1,3}(?!\d|\.\d)")
PREFIX = re.compile(r"(?<![A-Za-z0-9_./@])([A-Za-z][A-Za-z_-]{0,19})$")
RATES = (0.9437453737971873, 0.14705882352941177, 0.2900763358778626)


def candidates(row, prefix):
    seen = {}
    for msg in row["turns"]:
        for match in VERSION.finditer(msg):
            before = msg[: match.start()]
            letter = before[-1:]
            rate = (
                RATES[1]
                if letter.lower() == "v"
                else RATES[2]
                if re.fullmatch("[a-zA-Z]", letter)
                else RATES[0]
            )
            start = PREFIX.search(before)
            term = (start[1] if prefix and start else "") + match[0]
            seen.setdefault(match[0], (term, rate))
    expect(len(seen) == 2, "Expected two distinct dotted versions")
    return list(seen.values())


def priorities(z, options):
    a, b, both, _ = probability(z)

    def one(p, other, historical):
        q = min(1.0 - 1e-9, max(1e-9, p + 0.9 * both))
        log_odds = math.log(q / (1.0 - q)) - other
        return historical / (1.0 + math.exp(-log_odds))

    result = [one(a, b, options[0][1]), one(b, a, options[1][1])]
    higher = int(result[1] > result[0])
    result[1 - higher] *= 1.0 - 0.75 * result[higher]
    return result


def plan(root, adapter, prefix):
    training = json.loads((adapter / "training.json").read_bytes())
    expect(
        training["config"]["expert"] is False and training["config"]["letters"],
        "Use the quickfit adapter",
    )
    weights = reload_weights(adapter, training, training["config"]["rank"])
    expect(
        training["n"] in (SIZES["dev"], 3593),
        "Use the 128-ticket lesson or 3593-ticket course adapter",
    )
    data = lesson_member(root / "A", "lesson-sources.jsonl")
    repos = {}
    for line in data.splitlines():
        row = json.loads(line)
        url = urlsplit(row["urls"][0])
        expect(
            url.scheme == "https" and url.hostname == "github.com", "Unexpected source"
        )
        expect(row["id"] not in repos, "Repeated lesson source")
        repos[row["id"]] = "/".join(url.path.split("/")[1:3]).lower()
    output = []
    for arm in ["A", "B"]:
        rows = read_rows(root / arm / "raw.jsonl")
        for r, (key, x, raw) in zip(rows, features(root / arm), strict=True):
            expect(key == r["id"], "Cache order")
            options = candidates(r, prefix)
            native = priorities(raw, options)
            adapted = priorities(scores(weights, x, raw)[0], options)
            for j, (term, rate) in enumerate(options):
                query = f'repo:{repos[key]} is:issue "{term}"'
                output.append(
                    dict(
                        id=key,
                        slot=j,
                        repo=repos[key],
                        term=term,
                        rate=rate,
                        query=query,
                        base=native[j],
                        fitted=adapted[j],
                        tie=digest(f"{key}|{j}".encode()),
                    )
                )
    expect(len(output) == 128, "Use the small teaching subset")
    return {
        k: sorted(output, key=lambda v: (-v[k], v["tie"])) for k in ("base", "fitted")
    }


def check_gold(rows, root=ROOT):
    """A legal-looking label from the wrong worksheet must not enter the evaluation."""
    table = {r["id"]: r for r in rows}
    expect(len(table) == len(rows), "Duplicate worksheet ID")
    expected = set()
    for arm in ("A", "B"):
        refs = read_rows(root / arm / "labels.jsonl")
        expect(len(refs) == SIZES[arm], "Wrong lesson size")
        for ref in refs:
            k = ref["id"]
            expect(k not in expected and k in table, "Missing or repeated reference")
            expected.add(k)
            expect(
                table[k]["batch"] == arm
                and ref["gold"] in STATES
                and table[k]["gold"] == ref["gold"],
                "Inconsistent worksheet label at " + k,
            )
    return table, expected


def evaluate(orders, tickets, prefix, root=ROOT):
    # Read reference decisions and retrieval ranks only after both permutations have been built.
    table, expected = check_gold(
        [x for g in ["A", "B"] for x in read(g, tickets)], root
    )
    expect(set(orders) == {"base", "fitted"}, "Missing comparison")
    slots = {(k, s) for k in expected for s in (0, 1)}
    selected = []
    for method, queue in orders.items():
        expect(
            len(queue) == len(slots) and {(x["id"], x["slot"]) for x in queue} == slots,
            "Missing or duplicated request",
        )
        for i, item in enumerate(queue, 1):
            key = item["id"]
            slot = item["slot"]
            row = table[key]
            if method == "base" and slot == 0:
                selected.append(row)
            expect(row["repo"].lower() == item["repo"], "Wrong repository")
            column = ("prefix" if prefix else "number") + str(slot + 1)
            expect(row[column] == item["term"], "Search spelling differs")
            v = row.setdefault(method, [0, 0])
            expect(not v[slot], "Repeated slot")
            v[slot] = i
    expect(len(selected) == 64, "Teaching set size")
    spelling = "prefix" if prefix else "bare"
    changes = attribute(selected, "fitted", "base", spelling)
    points = {k: curves(selected, k, spelling) for k in orders}
    expect(points["base"][-1] == points["fitted"][-1], "End count mismatch")
    return points, changes


def run(adapter, budget=10, prefix=False, root=ROOT, tickets=None, show=3):
    orders = plan(root, adapter, prefix)
    training = json.loads((adapter / "training.json").read_bytes())
    print("Adapter trained on", training["n"], "tickets")
    expect(1 <= budget <= 128 and 0 <= show <= 128, "Budget range")
    for j, r in enumerate(orders["fitted"][: min(show, budget)], 1):
        print(j, r["id"], r["query"])
    report, change = evaluate(orders, tickets or root / "tickets.csv", prefix, root)
    print(
        "64 teaching tickets | first",
        budget,
        "requests | ordinary, strict, all required",
    )
    for k, curve in report.items():
        print(
            k,
            curve[budget - 1],
            "all-budget means",
            [round(mean(x), 3) for x in zip(*curve, strict=True)],
        )
    print("Mean differences", {k: round(v, 3) for k, v in change.items()})
    return orders, report, change


def example_rows(root=ROOT, messages=None):
    """Make the displayed teaching dialogue agree with the actual cached prompt."""
    if messages is None:
        messages = [
            json.loads(s)
            for s in (root / "example.jsonl").read_bytes().splitlines()
            if s.strip()
        ]
    rows = read_rows(root / "example" / "raw.jsonl")
    projects = json.loads(lesson_member(root / "example", "projects.json"))
    expect(
        messages == [dict(r, project=projects[r["id"]]) for r in rows],
        "example.jsonl differs from the cache. Restore the examples or encode fresh data and pass --data.",
    )
    return messages


def predict(adapter, data=None, *, budget=4, prefix=False, root=ROOT):
    """Use the exact same fitted projection with authored or newly encoded messages."""
    training = json.loads((adapter / "training.json").read_bytes())
    weights = reload_weights(adapter, training, training["config"]["rank"])
    if data is None:
        example_rows(root)
        data = root / "example"
        rows = read_rows(data / "raw.jsonl")
        projects = json.loads(lesson_member(data, "projects.json"))
        vectors = examples(data, rows, compressed)
    else:
        rows = read_rows(data / "raw.jsonl", loose=True)
        projects = json.loads((data / "projects.json").read_bytes())
        vectors = examples(data, rows)
    expect(set(projects) == {r["id"] for r in rows}, "Project IDs differ")
    expect(
        1 <= budget <= len(rows) * 2,
        "Use a budget between 1 and twice the ticket count",
    )
    decisions = []
    requests = []
    for row, (key, x, base) in zip(rows, vectors, strict=True):
        expect(
            set(row) == {"id", "turns"} and row["id"] == key and len(row["turns"]) == 2,
            "Message schema",
        )
        repo = projects[key]
        expect(
            re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) and ".." not in repo,
            "Bad owner/repository name",
        )
        options = candidates(row, prefix)
        z = scores(weights, x, base)[0]
        fitted = STATES[z.index(max(z))]
        decisions.append(
            dict(
                id=key,
                versions=[v for v, _ in options],
                native=STATES[base.index(max(base))],
                fitted=fitted,
                probabilities=dict(zip(STATES, probability(z), strict=True)),
            )
        )
        for slot, ((term, _), score) in enumerate(
            zip(options, priorities(z, options), strict=True)
        ):
            requests.append(
                dict(
                    id=key,
                    slot=slot + 1,
                    query=f'repo:{repo} is:issue "{term}"',
                    priority=score,
                    review=fitted == "00",
                )
            )
    requests.sort(
        key=lambda r: (
            -r["priority"],
            digest((r["id"] + "|" + str(r["slot"] - 1)).encode()),
        )
    )
    return dict(training=training["n"], decisions=decisions, requests=requests[:budget])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--budget", type=int, help="Default 10 in replay and 4 in the demo")
    p.add_argument("--show", type=int, default=3)
    p.add_argument("--prefix", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--demo", action="store_true", help="Four authored examples, no labels"
    )
    g.add_argument(
        "--data", type=Path, help="Fresh folder from workshop.py encode --track lora"
    )
    args = p.parse_args()
    if args.demo or args.data is not None:
        n = (4 if args.demo else 1) if args.budget is None else args.budget
        print(
            json.dumps(
                predict(args.adapter, args.data, budget=n, prefix=args.prefix),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
    else:
        run(
            args.adapter,
            10 if args.budget is None else args.budget,
            args.prefix,
            show=args.show,
        )
