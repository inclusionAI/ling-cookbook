"""E–H request replay. The worksheet and replay.py are enough. No packages or network."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

from replay import attribute, curves, describe, pair, times

ROOT = Path(__file__).resolve().parent
COMMON = ("enhanced", "first", "previous", "svm_all_tuned", "native", "trained",
          "characters", "prior_state", "earlier_state", "svm_independent")
LATE = ("selected", "matched_frozen", "matched_disabled", "reader", "control",
        "mla_joint", "mla_frozen", "mla_disabled", "visible_risk", "visible_control",
        "visible_native", "pre_risk", "pre_native", "char_risk")
INFO = ("batch", "id", "repo", "issue", "number1", "number2", "prefix1", "prefix2",
        "gold", "bare", "prefix")
ALL = ("E", "F", "G", "H")


def methods(batch):
    if batch not in ALL:
        raise ValueError("Use one of E F G H")
    return LATE + COMMON if batch in ("G", "H") else COMMON


def read_sheet(batch, root=ROOT):
    """Verify the worksheet hash and the two charged slots for every ticket."""
    names = methods(batch)
    path = Path(root) / "checkpoints.csv"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    marker = path.with_suffix(".sha256")
    manifest = path.with_name("settings.json")
    reference = (json.loads(manifest.read_bytes())["files"][path.name] if manifest.is_file()
                 else marker.read_text(encoding="ascii").strip())
    if hashlib.sha256(data).hexdigest() != reference:
        raise ValueError("Changed worksheet")
    sheet = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    if len(sheet) != 1222 or len({r["id"] for r in sheet}) != len(sheet):
        raise ValueError("Incomplete worksheet")
    rows = [r for r in sheet if r["batch"] == batch]
    n = 500 if batch in ("G", "H") else 111
    if len(rows) != n or len({r["repo"] for r in rows}) != n:
        raise ValueError("Expected separate project for each example")
    for r in rows:
        if r["gold"] not in ("00", "10", "01", "11"):
            raise ValueError("Missing label")
        for col in ("bare", "prefix", *names):
            r[col] = pair(r[col])
        if any(not 0 <= i <= 5 for i in r["bare"] + r["prefix"]):
            raise ValueError("Invalid source position")
    for name in names:
        if sorted(i for r in rows for i in r[name]) != list(range(1, 2*n+1)):
            raise ValueError(f"Invalid request order for {name}")
    return rows


def compare(batch, against="first", budget=100, method=None, prefix=False, case=None, root=ROOT):
    """Compare the area under two prefix curves, and separate required from extra actions."""
    rows = read_sheet(batch, root)
    names = methods(batch)
    method = method or names[0]
    if method not in names or against not in names or method == against:
        raise ValueError("Select two different available methods")
    size = 2 * len(rows)
    if not 1 <= budget <= size:
        raise ValueError(f"Budget must be in 1..{size}")
    form = "prefix" if prefix else "bare"
    if case:
        describe(rows, case, form, (method, against))
    out = {}
    ends = set()
    print(f"{batch} | {form} | {method} vs {against} | ordinary, strict")
    for name in (method, against):
        curve = curves(rows, name, form)
        ends.add(tuple(curve[-1]))
        out[name] = {
            "at": curve[budget-1][:2],
            "early": [mean(x[i] for x in curve[:budget]) for i in (0, 1)],
            "all": [mean(x[i] for x in curve) for i in (0, 1)],
            "end": curve[-1][:2],
        }
        print(f"  {name}", "  ".join(f"{k} {a:.3f} {b:.3f}" for k, (a,b) in out[name].items()))
    if len(ends) != 1:
        raise ValueError("Unequal final coverage")
    for k, cap in (("early", budget), ("all", size)):
        part = attribute(rows, method, against, form, cap)
        for i, metric in enumerate(("ordinary", "strict")):
            if abs(out[method][k][i] - out[against][k][i] - part[metric]) > 1.e-9:
                raise ValueError("Attribution does not sum to the curve difference")
        out[k] = part
        print(" ", k, " ".join(f"{v} {part[v]:+.3f}" for v in ("ordinary","strict","needed","extra")))
    for i, key in [(0, "first_hit"), (1, "all_needed")]:
        deltas = []
        for row in rows:
            a, b = (times(row, m, form, size+1)[i] for m in (method, against))
            if a <= size and b <= size:
                deltas.append(b-a)
        out[key] = [sum(x > 0 for x in deltas), deltas.count(0), sum(x < 0 for x in deltas)]
        print(f"  {key} earlier/equal/later", *out[key])
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", choices=[*ALL, "EF", "GH", "EFGH"], default="GH")
    cli.add_argument("--budget", type=int, default=100)
    cli.add_argument("--method")
    cli.add_argument("--against", default="first")
    cli.add_argument("--case", help="One ticket ID such as g001")
    cli.add_argument("--prefix", action="store_true")
    args = cli.parse_args()
    if args.case and len(args.batch) != 1:
        cli.error("Select one batch with --case")
    for cohort in args.batch:
        compare(cohort, args.against, args.budget, args.method, args.prefix, args.case)
