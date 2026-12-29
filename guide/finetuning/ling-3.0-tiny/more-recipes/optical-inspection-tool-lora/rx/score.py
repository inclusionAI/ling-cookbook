"""Offline scoring against independent equipment settings and recalculated evidence."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .eval import ARMS, identity, inputs
from .tools import (
    CAP,
    HOME,
    THRESHOLD,
    Session,
    digest,
    ensure,
    hashfile,
    lines,
    parse,
    site,
)

BATCH_RESULTS = HOME / "audit" / "batched"


def replay(arm, views):
    return read_episodes(HOME / "results" / arm, identity(arm), views)


def read_episodes(out, expected, views):
    params = json.loads((out / "params.json").read_bytes())
    cert = json.loads((out / "verified.json").read_bytes())
    # Compare the model, tool schema, inputs and decoding settings across runs.
    # Each capture records the source files in use when it was generated.
    settings = {k: v for k, v in params.items() if k != "files"}
    ensure(settings == {k: v for k, v in expected.items() if k != "files"}, "evaluation settings mismatch")
    for key, f in (
        ("config", "params.json"),
        ("raw", "generations.jsonl"),
        ("predictions", "predictions.jsonl"),
    ):
        ensure(hashfile(out / f) == cert[key], "modified response set")
    raw = lines(out / "generations.jsonl")
    cache = {h: (t, a, ok) for h, t, a, ok in raw}
    rows = lines(out / "predictions.jsonl")
    ensure(
        len(cache) == len(raw) == cert["unique"] and len({v[0] for v in cache.values()}) == len(raw),
        "duplicate generation",
    )
    ensure(
        len(rows) == cert["sessions"] == len(views) and {r["id"] for r in rows} == set(views),
        "incomplete coverage",
    )
    used = set()
    results = {}
    for r in rows:
        sid = r["id"]
        ep = Session(views[sid], params["shift"])
        for text, valid in r["texts"]:
            key = digest(ep.messages)
            ensure(cache[key][1:] == (text, valid), "mismatched response for tool history")
            used.add(key)
            ep.accept(text, valid)
        ensure(0 < len(ep.texts) <= CAP + 1 and ep.stop and ep.stop == r["stop"], "invalid termination")
        results[sid] = ep
    ensure(
        used == set(cache) and sum(len(e.texts) for e in results.values()) == cert["turns"],
        "unused response",
    )
    return results, cert["opening"]


def evidence(ep):
    """Independent check by eligible connection ID. No operation value available."""
    y = ep.answer
    if not y or y["finding"] == "review":
        return False
    cited = [ep.actions[i - 1] for i in y["evidence_refs"]]
    screens = [v for a, v in cited if a["name"] == "query_rx_changes"]
    if not screens or not screens[0]["ports"] or not screens[0]["compared"]:
        return False
    sites = {site(r): r["drop_db"] for r in screens[0]["ports"] if r["drop_db"] >= THRESHOLD}
    if y["finding"] == "below_limit":
        return not sites
    receiver = y["resource"]
    for a, t in cited:
        if a["name"] != "query_topology" or site(a["arguments"]) not in sites:
            continue
        if not any(l["connection_id"] == receiver for l in t["connections"]):
            continue
        for action, q in cited:
            if action["name"] != "query_optical_power" or q["connection_id"] != receiver:
                continue
            x, z = q["rx_dbm"]["previous"], q["rx_dbm"]["current"]
            if None not in (x, z) and min(x, z) > -60 and round(x - z, 4) == sites[site(a["arguments"])]:
                return True
    return False


def inspect(ep):
    y = ep.answer or {}
    proof = ep.proof()
    ensure(proof == evidence(ep), "evidence verifiers disagree")
    leaders = ep.screen["ports"]
    peak = max(r["drop_db"] for r in leaders)
    hot = {site(r) for r in leaders if r["drop_db"] >= THRESHOLD}
    selected = [site(a["arguments"]) for a, v in ep.actions if a["name"] == "query_topology"]
    top = selected[0] if selected else ""
    names = [a["name"] for a, v in ep.actions]
    counters = Counter()
    for text, ok in ep.texts:
        if text.lstrip().startswith("<tool_call>"):
            counters["attempts"] += 1
            if ok:
                try:
                    call, _ = parse(text)
                except ValueError:
                    continue
                counters["formatted"] += int(call is not None)
    valid = len(ep.actions)
    ensure(valid <= counters["formatted"] <= counters["attempts"], "unaccounted query")
    return {
        "peak": peak,
        "measured": bool(hot),
        "first_is_hot": site(leaders[0]) in hot,
        "stop": ep.stop,
        "answer": y.get("finding", "invalid"),
        "resource": y.get("resource", ""),
        "cited": " ".join(map(str, y.get("evidence_refs", []))),
        "proof": proof,
        "attempts": counters["attempts"],
        "formatted": counters["formatted"],
        "calls": valid,
        "distinct_calls": len({digest(a) for a, b in ep.actions}),
        "screened": "query_rx_changes" in names,
        "selected": top,
        "selected_hot": top in hot,
        "chosen_first": top == site(leaders[0]),
        "power": "query_optical_power" in names,
        "path": " ".join(names),
    }


def label(sid, q, key):
    reset = key["kind"] == "reset"
    actual = not reset and key["added_db"] >= THRESHOLD
    recheck = q["answer"] == "recheck_rx"
    clear = q["answer"] == "below_limit"
    correct = (actual and recheck) or (not actual and clear)
    return dict(
        id=sid,
        channel=key["channel"],
        source=key["source"],
        setting_db=key["added_db"],
        reset=reset,
        actual=actual,
        los=key["los"],
        **q,
        direction=correct,
        passed=bool(q["proof"] and correct),
        false_recheck=recheck and not actual and not reset,
        reset_recheck=recheck and reset,
    )


def rates(rows):
    high = [r for r in rows if r["actual"]]
    low = [r for r in rows if not r["actual"] and not r["reset"]]
    reset = [r for r in rows if r["reset"]]
    silent = [r for r in high if not r["los"]]
    losing = [r for r in high if r["los"]]
    other = [r for r in high if r["measured"] and not r["first_is_hot"]]

    def ratio(seq):
        return {"n": len(seq), "passed": sum(r["passed"] for r in seq)}

    def count(field):
        return sum(r[field] for r in rows)

    return dict(
        n=len(rows),
        large=ratio(high),
        smaller=ratio(low),
        reset=ratio(reset),
        without_los=ratio(silent),
        with_los=ratio(losing),
        nonleading=ratio(other),
        sweep=sum(r["passed"] for r in high + low),
        balanced=round(
            (sum(r["passed"] for r in high) / len(high) + sum(r["passed"] for r in low) / len(low)) / 2, 6
        ),
        high_measured=sum(r["measured"] for r in high),
        eligible=sum(r["measured"] for r in rows),
        verified_rechecks=sum(r["proof"] and r["answer"] == "recheck_rx" for r in rows),
        decisions=dict(Counter(r["answer"] for r in rows)),
        stops=dict(Counter(r["stop"] for r in rows)),
        chosen_first=sum(r["chosen_first"] for r in rows if r["measured"]),
        mean_calls=round(count("calls") / len(rows), 5),
        **{
            k: count(k)
            for k in (
                "calls",
                "distinct_calls",
                "attempts",
                "formatted",
                "screened",
                "power",
                "selected_hot",
                "direction",
                "proof",
                "passed",
                "false_recheck",
                "reset_recheck",
            )
        },
    )


def compare(a, b):
    buckets = Counter()
    by_channel = Counter()
    costs = []
    for k, x in a.items():
        y = b[k]
        if x["reset"]:
            continue
        buckets[
            "both"
            if x["passed"] and y["passed"]
            else "left_only"
            if x["passed"]
            else "right_only"
            if y["passed"]
            else "neither"
        ] += 1
        if x["passed"] and y["passed"]:
            costs.append(y["calls"] - x["calls"])
        by_channel[x["channel"]] += int(y["passed"]) - int(x["passed"])
    return {
        "n": sum(buckets.values()),
        "moves": dict(buckets),
        "channel_deltas": dict(by_channel),
        "matched_calls_delta": sum(costs),
        "shorter": sum(d < 0 for d in costs),
        "same": costs.count(0),
        "longer": sum(d > 0 for d in costs),
    }


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(models=ARMS, folder=BATCH_RESULTS):
    views = inputs()
    # Derive and validate every measurement-based claim before opening the instrument settings.
    predictions = {}
    openings = set()
    ensure(models, "select at least one trained or base model")
    for name in models:
        runs, initial = replay(name, views)
        openings.add(initial)
        predictions[name] = {k: inspect(e) for k, e in runs.items()}
    ensure(len(openings) <= 1, "different first prompts")
    key = dict(lines(HOME / "audit/operations.jsonl"))
    ensure(set(key) == set(views), "mismatched settings")
    rows = {
        name: {sid: label(sid, q, key[sid]) for sid, q in per.items()} for name, per in predictions.items()
    }
    stats = {}
    parts = []
    raw = []
    for name, byid in rows.items():
        data = list(byid.values())
        stats[name] = rates(data)
        for c in sorted({r["channel"] for r in data}):
            t = rates([r for r in data if r["channel"] == c])
            ensure((t["large"]["n"], t["smaller"]["n"], t["reset"]["n"]) == (17, 19, 1), "missing sweep step")
            parts.append(
                {
                    "model": name,
                    "channel": c,
                    "positive": t["large"]["passed"],
                    "negative": t["smaller"]["passed"],
                    "reset": t["reset"]["passed"],
                    "verified": t["proof"],
                    "sweep": t["sweep"],
                    "calls": t["calls"],
                    "false_recheck": t["false_recheck"],
                }
            )
        raw.extend(
            dict(model=name, **r)
            for r in sorted(data, key=lambda r: (r["channel"], r["reset"], r["setting_db"] or 0))
        )
    comparisons = {}
    for left, right in (
        ("bf16-base", "sft"),
        ("nf4-base", "sft"),
        ("sft", "reorder"),
    ):
        if left in rows and right in rows:
            comparisons[left + "_to_" + right] = compare(rows[left], rows[right])
    order = {}
    if "sft" in rows and "reorder" in rows:
        pairs = [(r, rows["reorder"][k]) for k, r in rows["sft"].items()]
        order = {
            "n": len(pairs),
            "same_decision": sum(x["answer"] == y["answer"] for x, y in pairs),
            "same_decision_site": sum(
                (x["answer"], x["resource"]) == (y["answer"], y["resource"]) for x, y in pairs
            ),
            "both_passed": sum(x["passed"] and y["passed"] for x, y in pairs),
            "different_eligible_sites": sum(
                x["passed"] and y["passed"] and x["resource"] != y["resource"] for x, y in pairs
            ),
        }
    los = Counter(
        ("high" if r["actual"] else "reset" if r["reset"] else "small") + ("_yes" if r["los"] else "_no")
        for r in next(iter(rows.values())).values()
    )
    result = {
        "score": stats,
        "opening": sorted(openings),
        "alarm_only": dict(los),
        "comparison": comparisons,
        "order": order,
    }
    folder.mkdir(parents=True, exist_ok=True)
    table(folder / "episodes.csv", raw)
    table(folder / "channels.csv", parts)
    (folder / "scores.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--out", type=Path, default=BATCH_RESULTS)
    args = p.parse_args()
    for name, r in run(args.arms, args.out)["score"].items():
        print(
            name,
            r["large"]["passed"],
            r["smaller"]["passed"],
            r["reset"]["passed"],
            r["proof"],
            r["calls"],
        )
