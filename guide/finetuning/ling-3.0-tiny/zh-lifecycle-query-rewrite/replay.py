"""Offline replay. Python 3.11+, standard library only. One position is one issue search."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
PUBLISHED_AB = "952a3f09e51b6bd8e735ba3e6135f221ee17993de28481006b12f99c5525b526"
BASELINES = (
    "trained",
    "native",
    "first",
    "previous",
    "svm_all_tuned",
    "old_training",
    "prior_state",
    "refit_state",
    "without_ling",
    "one_pass",
    "native_lora",
    "lora",
)

ADDITIONAL = (
    "enhanced",
    "focus",
    "focus_reader",
    "guided",
    "unguided",
    "characters",
    "character_blend",
    "role_blend",
    "expert_joint",
    "expert_disabled",
    "expert_frozen",
    "expert_blend",
    "no_expert",
    "expert_off",
    "native_words",
    "bf16_single_centered",
    "nf4_single_centered",
    "bf16_binary_examples_centered",
    "nf4_binary_examples_centered",
    "context",
    "roles",
    "no_extra_labels",
    "enhanced_removed",
    "enhanced_shuffled",
    "svm_independent",
    "earlier_state",
    "direct",
    "direct_original",
    "compact_lora",
    "joint",
    "disabled",
    "frozen",
    "bf16_binary_examples",
    "nf4_binary_examples",
    "bf16_single",
    "nf4_single",
)


def methods(batch):
    return ADDITIONAL + BASELINES if batch in ("C", "D") else BASELINES


def table(batch):
    return ROOT / ("confirmation.csv" if batch in ("C", "D") else "tickets.csv")


def pair(value):
    a, b = value.split("/")
    return int(a), int(b)


def read(batch, path=None):
    """Read one cohort. A method column stores the two request positions, counted from one."""
    file = Path(path or table(batch))
    payload = file.read_bytes()
    signature = PUBLISHED_AB
    if batch in ("C", "D"):
        manifest = file.with_name("settings.json")
        marker = file.with_suffix(".sha256")
        if manifest.exists():
            signature = json.loads(manifest.read_bytes())["files"]["confirmation.csv"]
        elif marker.is_file():
            signature = marker.read_text(encoding="ascii").strip()
        else:
            raise ValueError(
                "Keep settings.json or confirmation.sha256 with confirmation.csv"
            )
    if hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest() != signature:
        raise ValueError("Changed worksheet, including search ranks or request order")
    with io.StringIO(payload.decode("utf-8"), newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["batch"] == batch]
    if not rows or len({row["repo"] for row in rows}) != len(rows):
        raise ValueError("Expected one ticket per repository")
    for row in rows:
        if row["gold"] not in {"00", "10", "01", "11"}:
            raise ValueError("Invalid outcome")
        for name in (*methods(batch), "bare", "prefix"):
            row[name] = pair(row[name])
        if any(k not in range(6) for k in (*row["bare"], *row["prefix"])):
            raise ValueError("Source ranks must be in 0..5")
    for method in methods(batch):
        visits = sorted(p for row in rows for p in row[method])
        if visits != list(range(1, 2 * len(rows) + 1)):
            raise ValueError(f"Invalid request order for {method}")
    return rows


def times(row, method, spelling, end):
    """Earliest match, last required match and first extra request. end means not observed."""
    visits = row[method]
    wanted = [i for i, bit in enumerate(row["gold"]) if bit == "1"]
    hits = [visits[i] for i in wanted if row[spelling][i] > 0]
    first = min(hits, default=end)
    full = max(hits) if hits and len(hits) == len(wanted) else end
    extra = min((k for i, k in enumerate(visits) if i not in wanted), default=end)
    return first, full, extra


def curves(rows, method, spelling):
    """Compute each prefix from ticket events. An extra query can remove a strict match."""
    n = 2 * len(rows)
    events = [[0, 0, 0] for _ in range(n + 2)]
    for row in rows:
        first, full, extra = times(row, method, spelling, n + 1)
        events[first][0] += 1
        events[full][2] += 1
        if full < extra:
            events[full][1] += 1
            events[extra][1] -= 1
    for i in range(1, n + 1):
        events[i] = [x + y for x, y in zip(events[i], events[i - 1], strict=True)]
        covered, strict, needed = events[i]
        if not 0 <= strict <= needed <= covered <= len(rows):
            raise ValueError("Inconsistent curve")
    return events[1 : n + 1]


def attribute(rows, method="trained", against="first", spelling="bare", cap=None):
    """Split strict lift into changes in correct and extra request times. Average the two replacement orders."""
    n = 2 * len(rows)
    cap = n if cap is None else cap
    if not 1 <= cap <= n:
        raise ValueError("Invalid budget")

    def credit(good, bad):
        return max(0, min(cap + 1, bad) - good)

    ordinary = single = dual = delayed = complete = 0
    for row in rows:
        first, x, y = times(row, method, spelling, n + 1)
        before, a, b = times(row, against, spelling, n + 1)
        ordinary += credit(first, n + 1) - credit(before, n + 1)
        complete += credit(x, n + 1) - credit(a, n + 1)
        net = credit(x, y) - credit(a, b)
        if row["gold"] == "11":
            dual += net
        else:
            earlier = (credit(x, b) - credit(a, b) + credit(x, y) - credit(a, y)) / 2
            single += earlier
            delayed += net - earlier
    return dict(
        ordinary=ordinary / cap,
        strict=(single + dual + delayed) / cap,
        single=single / cap,
        dual=dual / cap,
        needed=(single + dual) / cap,
        extra=delayed / cap,
        balance=(single + dual - delayed) / cap,
        all_required=complete / cap,
    )


def describe(rows, ticket, spelling, selected=None):
    row = next((r for r in rows if r["id"] == ticket), None)
    if not row:
        raise ValueError("Case absent from this batch")
    print(f"{row['id']}  https://github.com/{row['repo']}/issues/{row['issue']}")
    print(
        "Reported versions",
        row["gold"],
        "source ranks",
        row[spelling],
        "(0 = absent from top 5)",
    )
    for j in (0, 1):
        key = (spelling if spelling == "prefix" else "number") + str(j + 1)
        print(f'  {j + 1}. repo:{row["repo"]} is:issue "{row[key]}"')
    end = 2 * len(rows) + 1
    for name in selected or methods(row["batch"]):
        found, full, extra = times(row, name, spelling, end)
        clock = " / ".join(str(n) if n < end else "-" for n in (found, full, extra))
        print(
            f"{name:15} requests {row[name][0]:4} / {row[name][1]:4}    first, complete, extra    {clock}"
        )


def summarize_time(rows, method, against, spelling):
    end = 2 * len(rows) + 1
    counts = {"first match": [], "all required": [], "both faults complete": []}
    for row in rows:
        new = times(row, method, spelling, end)
        old = times(row, against, spelling, end)
        if (new[0] == end) != (old[0] == end) or (new[1] == end) != (old[1] == end):
            raise ValueError("Methods differ in which issues are reachable")
        if new[0] < end:
            counts["first match"].append(old[0] - new[0])
        if new[1] < end:
            counts["all required"].append(old[1] - new[1])
            if row["gold"] == "11":
                counts["both faults complete"].append(old[1] - new[1])
    return {
        key: dict(
            n=len(a),
            earlier=sum(t > 0 for t in a),
            later=sum(t < 0 for t in a),
            tied=a.count(0),
            total_saved=sum(a),
        )
        for key, a in counts.items()
    }


def run(
    batch="A",
    budget=100,
    prefix=False,
    case=None,
    against="first",
    path=None,
    method=None,
    all_methods=False,
):
    options = methods(batch)
    method = method or options[0]
    if method not in options or against not in options or method == against:
        raise ValueError("Select two different methods available for this batch")
    rows = read(batch, path)
    if not 1 <= budget <= len(rows) * 2:
        raise ValueError("Use a budget between 1 and twice the number of tickets")
    spelling = "prefix" if prefix else "bare"
    if not all_methods:
        options = (method, against)
    if case:
        describe(rows, case, spelling, options)
    print(
        f"\n{batch} | {len(rows)} tickets | {spelling} | at {budget}, mean to {budget}, all-prefix mean"
    )
    width = max(15, max(map(len, options)))
    print(
        "method".ljust(width)
        + " ordinary strict    ordinary  strict     ordinary  strict"
    )
    terminal = set()
    records = {}
    for name in options:
        data = curves(rows, name, spelling)
        x, y, _ = data[budget - 1]
        a, b, _ = [mean(col) for col in zip(*data[:budget], strict=True)]
        c, d, _ = [mean(col) for col in zip(*data, strict=True)]
        print(f"{name:{width}} {x:7d} {y:6d}   {a:9.3f} {b:7.3f}   {c:10.3f} {d:7.3f}")
        records[name] = data
        terminal.add(tuple(data[-1]))
    if len(terminal) != 1:
        raise ValueError("Methods differ after all requests")
    print("Final covered, strict and complete", terminal.pop())
    clocks = summarize_time(rows, method, against, spelling)
    for key, row in clocks.items():
        n = row["n"]
        if n:
            print(
                f"{key} ({n})   earlier {row['earlier']}, tied {row['tied']}, later {row['later']}, mean positions saved {row['total_saved'] / n:+.2f}"
            )
    for cap in dict.fromkeys([budget, len(rows) * 2]):
        out = attribute(
            rows, method=method, against=against, spelling=spelling, cap=cap
        )
        for i, key in enumerate(("ordinary", "strict", "all_required")):
            lhs = sum(
                x[i] - y[i]
                for x, y in zip(
                    records[method][:cap], records[against][:cap], strict=True
                )
            )
            if abs(lhs / cap - out[key]) > 1e-9:
                raise ValueError("Timing and curve deltas disagree")
        if cap == len(rows) * 2:
            for key, metric in zip(
                clocks, ("ordinary", "all_required", "dual"), strict=True
            ):
                if abs(clocks[key]["total_saved"] / cap - out[metric]) > 1.0e-9:
                    raise ValueError("Observed completion time mismatch")
        print(
            f"{method} vs {against} (1..{cap})",
            " ".join(f"{k}={v:+.3f}" for k, v in out.items()),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--batch",
        choices=("A", "B", "C", "D", "both", "AB", "CD", "all"),
        default="both",
    )
    cli.add_argument("--budget", type=int, default=100)
    cli.add_argument("--prefix", action="store_true")
    cli.add_argument(
        "--all-methods",
        action="store_true",
        help="Print the table of other archived methods too",
    )
    cli.add_argument("--case", help="One ticket id, with a single --batch")
    cli.add_argument("--against", choices=ADDITIONAL + BASELINES, default="first")
    cli.add_argument("--method", choices=ADDITIONAL + BASELINES)
    opts = cli.parse_args()
    cohorts = {"all": "ABCD", "both": "AB"}.get(opts.batch, opts.batch)
    if opts.case and len(cohorts) > 1:
        cli.error("Select one batch for --case")
    for cohort in cohorts:
        if not table(cohort).is_file():
            cli.error(f"Missing {table(cohort).name}. Use the audit download.")
        if opts.against not in methods(cohort) or (
            opts.method and opts.method not in methods(cohort)
        ):
            cli.error(f"Method unavailable in {cohort}")
        if opts.against == (opts.method or methods(cohort)[0]):
            cli.error("Select two different methods")
        run(
            cohort,
            opts.budget,
            opts.prefix,
            opts.case,
            opts.against,
            method=opts.method,
            all_methods=opts.all_methods,
        )
