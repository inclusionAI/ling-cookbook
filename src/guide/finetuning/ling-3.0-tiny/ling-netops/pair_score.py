"""Compare two raw prediction files on the original port order, using the same evidence checks."""

import argparse
from pathlib import Path

from rx.actions import by_measurement
from rx.actions import row as action_row
from rx.eval import inputs
from rx.score import compare, inspect, label, rates
from rx.tools import HOME, Session, dumps, ensure, lines


def sessions(path, views):
    rows = lines(path)
    ensure(len(rows) == len(views) and {r["id"] for r in rows} == set(views), "incomplete or duplicate IDs")
    observed = {}
    for row in rows:
        sid = row["id"]
        session = Session(views[sid])
        for text, complete in row["texts"]:
            ensure(isinstance(text, str) and isinstance(complete, bool), "invalid generation record")
            session.accept(text, complete)
        ensure(session.stop and session.stop == row["stop"], "inconsistent stopping condition")
        observed[sid] = session
    return observed


def replay(path, views):
    return {sid: inspect(session) for sid, session in sessions(path, views).items()}


def small_steps(rows):
    """Partition the 152 lower settings, keeping unsupported stops distinct from wrong decisions."""
    low = [r for r in rows if not r["reset"] and not r["actual"]]
    counts = {
        "supported_stop": sum(r["passed"] for r in low),
        "unsupported_stop": sum(r["answer"] == "below_limit" and not r["proof"] for r in low),
        "recheck": sum(r["answer"] == "recheck_rx" for r in low),
        "invalid": sum(r["answer"] == "invalid" for r in low),
        "review": sum(r["answer"] == "review" for r in low),
    }
    ensure(sum(counts.values()) == len(low) == 152, "incomplete breakdown")
    return counts


def score(base, adapter):
    views = inputs()
    runs = {"base": sessions(base, views), "adapted": sessions(adapter, views)}
    settings = dict(lines(HOME / "audit/operations.jsonl"))
    ensure(set(settings) == set(views), "mismatched observations and instrument settings")
    paired = {
        name: {sid: label(sid, inspect(ep), settings[sid]) for sid, ep in episodes.items()}
        for name, episodes in runs.items()
    }
    result = {name: rates(list(rows.values())) for name, rows in paired.items()}
    for name, episodes in runs.items():
        result[name]["actions"] = by_measurement([action_row(ep) for ep in episodes.values()])
    result["comparison"] = compare(paired["base"], paired["adapted"])
    result["small_steps"] = {name: small_steps(rows.values()) for name, rows in paired.items()}
    for name in ("base", "adapted"):
        ensure(
            result[name]["false_recheck"] == result["small_steps"][name]["recheck"],
            "reset counted as low setting",
        )
    return result


def print_comparison(systems):
    """Show the joint score alongside diagnostics with their own denominators."""
    print("system        joint (rate)       inventory  power    skip     false    reset   mean calls")
    for name, m in systems.items():
        n = m["large"]["n"] + m["smaller"]["n"]
        high = m["actions"]["high"]
        skips = m["nonleading"]
        print(
            f"{name:13} {m['sweep']:3}/{n} ({m['sweep'] / n:.2%})   "
            f"{high['bound_port']:3}/{high['n']}  {high['confirmed']:3}/{high['n']}  "
            f"{skips['passed']:2}/{skips['n']}   {m['false_recheck']:2}/{m['smaller']['n']}   "
            f"{m['reset']['passed']}/{m['reset']['n']}     {m['mean_calls']:.3f}"
        )
    print("Inventory requests in one reply on lists with an eligible port")
    for name, m in systems.items():
        h = m["actions"]["high"]
        print(name, "named", h["asked_topology"], "two", h["two_lookups"], "three", h["three_lookups"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    print(dumps(score(args.base, args.adapter)))
