# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Prepare and audit paired context windows for public lifecycle discussions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
from urllib.parse import urlsplit

from evaluate import digest, frozen_inputs, history_baseline_queries, measure, ndcg, read_json, read_jsonl
from retrieve_long_context import LongContextRanker


ROOT = Path(__file__).resolve().parent
VIEWS = ("full", "recent")
COHORTS = {"original_follow_up", "editorial_probe"}


def jsonl_bytes(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def validate(cases, corpus, older_sources):
    by_doc = {doc["doc_id"]: doc for doc in corpus}
    ids, sources = set(), set()
    if not cases:
        raise ValueError("The benchmark must have labeled discussions")
    for case in cases:
        source = case["source_url"]
        trace = case["provenance"]
        history = case["history"]
        if case["id"] in ids or source in sources or source in older_sources:
            raise ValueError(f"Duplicate case or discussion: {case['id']}")
        ids.add(case["id"])
        sources.add(source)
        if case["cohort"] not in COHORTS or len(history) < 6:
            raise ValueError(f"Expected a supported cohort and at least six prior messages: {case['id']}")
        turns = trace["history"]
        if len(turns) != len(history) or len({turn["url"] for turn in turns}) != len(turns):
            raise ValueError(f"One source anchor per history message is required: {case['id']}")
        times = [turn["posted_at_utc"] for turn in turns]
        if times != sorted(times):
            raise ValueError(f"History sources are out of chronological order: {case['id']}")
        if len({turn["speaker"] for turn in turns}) < 2:
            raise ValueError(f"Expected multiple source participants: {case['id']}")
        anchors = [source, trace["follow_up_url"], *(turn["url"] for turn in turns)]
        if any(urlsplit(url).scheme != "https" for url in anchors):
            raise ValueError(f"Public HTTPS sources are required: {case['id']}")
        if case["cohort"] == "original_follow_up":
            if trace["source_follow_up_at_utc"] < times[-1]:
                raise ValueError(f"A history source postdates the original follow-up: {case['id']}")
            if trace["follow_up_url"] in {turn["url"] for turn in turns}:
                raise ValueError(f"The original follow-up is already in the history: {case['id']}")
        for turn, anchor in zip(history, turns):
            role = "user" if anchor["speaker"] == trace["focus_speaker"] else "assistant"
            if turn["role"] != role or not turn["content"].strip():
                raise ValueError(f"History text or speaker proxy changed: {case['id']}")
        relevant = case["relevance"]
        if set(relevant) != set(trace["label_sources"]) or not relevant:
            raise ValueError(f"Every target needs a source: {case['id']}")
        for doc_id in relevant:
            doc = by_doc.get(doc_id)
            if doc is None or doc["project"] != case["project"] or doc["event"] != case["category"]:
                raise ValueError(f"Wrong project or event for {doc_id}")
            if doc["source_url"] != trace["label_sources"][doc_id]:
                raise ValueError(f"Gold source differs from frozen corpus for {doc_id}")


def context_windows(cases, keep):
    for case in cases:
        for view in VIEWS:
            history = case["history"] if view == "full" else case["history"][-keep:]
            yield {
                "id": f"{case['id']}:{view}",
                "history": history,
                "follow_up": case["follow_up"],
            }


def prepare(args, protocol, cases):
    inputs = jsonl_bytes(context_windows(cases, protocol["recent_history_messages"]))
    fingerprint = sha256(inputs).hexdigest()
    if fingerprint != protocol["gpu_cases_sha256"]:
        raise ValueError("Context windows differ from the frozen benchmark")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "gpu-cases.jsonl").write_bytes(inputs)
    write_json(args.output / "gpu-protocol.json", {
        "n": len(cases) * len(VIEWS),
        "cases_sha256": fingerprint,
        "data_manifest_sha256": protocol["data_manifest_sha256"],
        "generation": protocol["generation"],
    })


def paired_delta(scored, first, second):
    diffs = [record["methods"][first]["nDCG@10"] - record["methods"][second]["nDCG@10"]
             for record in scored]
    return {
        "mean": fmean(diffs),
        "improved": sum(delta > 1e-12 for delta in diffs),
        "unchanged": sum(abs(delta) <= 1e-12 for delta in diffs),
        "degraded": sum(delta < -1e-12 for delta in diffs),
    }


def score(args, protocol, cases, corpus):
    if args.predictions is None:
        raise ValueError("score requires --predictions")
    generated = read_jsonl(args.predictions)
    by_id = {row["id"]: row["queries"] for row in generated}
    expected = {item["id"] for item in context_windows(cases, protocol["recent_history_messages"])}
    if len(by_id) != len(generated) or by_id.keys() != expected:
        raise ValueError("The predictions must cover every frozen window exactly once")
    queries = []
    for case in cases:
        case_id = case["id"]
        full, recent = (by_id[f"{case_id}:{view}"] for view in VIEWS)
        if not all(set(item) == {"raw", "base", "qlora"} and item["raw"] == case["follow_up"]
                   for item in (full, recent)):
            raise ValueError(f"Frozen follow-up or model methods differ for {case_id}")
        queries.append({
            "id": case_id,
            "queries": {
                **full, **history_baseline_queries(case),
                "base_recent": recent["base"], "qlora_recent": recent["qlora"],
            },
        })
    report, scored = measure(cases, corpus, queries)
    by_case = {case["id"]: case for case in cases}
    by_cohort = defaultdict(list)
    router = LongContextRanker(corpus)
    optional_scores = []
    rules = defaultdict(int)
    for record in scored:
        case = by_case[record["id"]]
        record["source_url"] = case["source_url"]
        record["follow_up_url"] = case["provenance"]["follow_up_url"]
        record["cohort"] = case["cohort"]
        record["history_messages"] = len(case["history"])
        by_cohort[case["cohort"]].append(record)
        full = by_id[f"{case['id']}:full"]
        doc_ids, rule = router.rank(case, full["base"], full["qlora"])
        score = ndcg(doc_ids, case["relevance"])
        optional_scores.append(score)
        rules[rule] += 1
        record["optional_application"] = {"rule": rule, "nDCG@10": score, "doc_ids": doc_ids}
    report["by_cohort"] = {
        cohort: {
            "n": len(items),
            "nDCG@10": {name: fmean(row["methods"][name]["nDCG@10"] for row in items)
                        for name in report["nDCG@10"]},
            "qlora_minus_base": paired_delta(items, "qlora", "base"),
        }
        for cohort, items in sorted(by_cohort.items())
    }
    report["optional_application"] = {
        "nDCG@10": fmean(optional_scores),
        "by_rule": dict(sorted(rules.items())),
        "developed_on_this_diagnostic": True,
    }
    report["qlora_full_minus_recent"] = paired_delta(scored, "qlora", "qlora_recent")
    report["history_messages"] = [min(row["history_messages"] for row in scored),
                                  max(row["history_messages"] for row in scored)]
    report["cases_sha256"] = protocol["cases_sha256"]
    report["data_manifest_sha256"] = protocol["data_manifest_sha256"]
    report["predictions_sha256"] = digest(args.predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "long-threads-metrics.json", report)
    (args.output / "long-threads-rankings.jsonl").write_bytes(jsonl_bytes(scored))
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cases", type=Path, default=ROOT / "long-threads.jsonl")
    parser.add_argument("--previous-cases", type=Path, default=ROOT / "public-scenarios.jsonl")
    parser.add_argument("--protocol", type=Path, default=ROOT / "long-threads-protocol.json")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _, corpus, manifest_sha = frozen_inputs(args.data_dir, "test")
    protocol = read_json(args.protocol)
    if (protocol["data_manifest_sha256"] != manifest_sha
            or protocol["cases_sha256"] != digest(args.cases)
            or protocol["previous_cases_sha256"] != digest(args.previous_cases)):
        raise ValueError("A frozen data file or corpus manifest changed")
    cases = read_jsonl(args.cases)
    if len(cases) != protocol["n"]:
        raise ValueError("The benchmark case count changed")
    older_sources = {row["scenario_source_url"] for row in read_jsonl(args.previous_cases)}
    validate(cases, corpus, older_sources)
    if args.command == "prepare":
        prepare(args, protocol, cases)
    else:
        score(args, protocol, cases, corpus)


if __name__ == "__main__":
    main()
