# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Replay the frozen multi-version challenge and compare QLoRA with ordinal correction."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

from evaluate import digest, frozen_inputs, history_baseline_queries, measure, read_json, read_jsonl, write_json, write_jsonl
from version_order import correct_version_order, named_versions


ROOT = Path(__file__).resolve().parent
ORIGINAL = "qlora"
CORRECTED = "qlora_with_version_order"


def augment(cases, predictions):
    by_id = {row["id"]: row for row in cases}
    augmented = []
    for prediction in predictions:
        case_id = prediction["id"]
        case = by_id[case_id]
        queries = {**prediction["queries"], **history_baseline_queries(case)}
        queries[CORRECTED] = correct_version_order(case["history"], case["follow_up"], queries[ORIGINAL])
        augmented.append({"id": case_id, "queries": queries})
    return augmented


def count_changes(predictions):
    return sum(row["queries"][ORIGINAL] != row["queries"][CORRECTED] for row in predictions)


def entity_diagnostics(cases, predictions):
    methods = ("base", ORIGINAL, CORRECTED)
    by_id = {row["id"]: row["queries"] for row in predictions}
    exact = {}
    groups = defaultdict(list)
    for case in cases:
        case_id = case["id"]
        target = named_versions(case["target_entity"])
        if len(target) != 1:
            raise ValueError(f"Expected one verified target entity for {case_id}")
        exact[case_id] = {method: named_versions(by_id[case_id][method]) == target for method in methods}
        groups[case["category"]].append(case_id)
        if case.get("pair_id"):
            groups[case["pair_id"]].append(case_id)

    def counts(case_ids):
        return {method: sum(exact[case_id][method] for case_id in case_ids) for method in methods}

    pairs = [case_ids for name, case_ids in groups.items() if name not in ("position_pair", "guard")]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("Each reference pair needs exactly two follow-ups")
    pair_ids = groups["position_pair"]
    return {
        "by_category": {category: counts(groups[category]) for category in ("position_pair", "guard")},
        "pairs_correct_on_both": {
            method: sum(all(exact[case_id][method] for case_id in pair) for pair in pairs)
            for method in methods
        },
        "position_pair_entity_losses": [
            case_id for case_id in pair_ids if exact[case_id][ORIGINAL] and not exact[case_id][CORRECTED]
        ],
        "position_pair_entity_wins": [
            case_id for case_id in pair_ids if not exact[case_id][ORIGINAL] and exact[case_id][CORRECTED]
        ],
    }


def pair_interval(cases, ranked):
    pair_by_case = {row["id"]: row["pair_id"] for row in cases if "pair_id" in row}
    deltas = defaultdict(list)
    for result in ranked:
        pair = pair_by_case.get(result["id"])
        if pair:
            metrics = result["methods"]
            deltas[pair].append(metrics[CORRECTED]["nDCG@10"] - metrics[ORIGINAL]["nDCG@10"])
    averages = [statistics.fmean(group) for group in deltas.values()]
    rng = random.Random(3017)
    draws = sorted(statistics.fmean(rng.choices(averages, k=len(averages))) for _ in range(4000))
    return {"groups": len(averages), "resamples": len(draws), "lower": draws[100], "upper": draws[3899]}


def replay(cases, corpus, predictions):
    changed = augment(cases, predictions)
    summary, ranked = measure(cases, corpus, changed)
    summary["query_changes"] = count_changes(changed)
    return summary, ranked, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--official-predictions", type=Path, default=ROOT / "results/test/predictions.jsonl")
    parser.add_argument("--cases", type=Path, default=ROOT / "version-order-cases.jsonl")
    parser.add_argument("--predictions", type=Path, default=ROOT / "version-order-predictions.jsonl")
    parser.add_argument("--protocol", type=Path, default=ROOT / "version-order-protocol.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    official, corpus, manifest_sha = frozen_inputs(args.data_dir, "test")
    protocol = read_json(args.protocol)
    if (protocol["cases_sha256"] != digest(args.cases)
            or protocol["rule_sha256"] != digest(ROOT / "version_order.py")
            or protocol["data_manifest_sha256"] != manifest_sha):
        raise ValueError("Cases, rules or corpus differ from the frozen protocol")
    cases = read_jsonl(args.cases)
    pair_cases = [row for row in cases if row["category"] == "position_pair"]
    guard_ids = {row["id"] for row in cases if row["category"] == "guard"}
    if (len(pair_cases) != protocol["n_pair_cases"] or len(guard_ids) != protocol["n_guard_cases"]
            or len(cases) != len(pair_cases) + len(guard_ids)
            or len({row["pair_id"] for row in pair_cases}) != protocol["n_pairs"]):
        raise ValueError("Panel sizes differ from the frozen protocol")

    original, _, _ = replay(official, corpus, read_jsonl(args.official_predictions))
    challenge, ranked, augmented = replay(cases, corpus, read_jsonl(args.predictions))
    entities = entity_diagnostics(cases, augmented)
    guard_changes = count_changes([row for row in augmented if row["id"] in guard_ids])
    pair_scores = challenge["by_category"]["position_pair"]["nDCG@10"]
    entity_counts = entities["by_category"]["position_pair"]
    pair_gain = pair_scores[CORRECTED] - pair_scores[ORIGINAL]
    entity_gain = entity_counts[CORRECTED] - entity_counts[ORIGINAL]
    required = protocol["acceptance"]
    accepted = (
        pair_gain >= required["min_pair_ndcg_at_10_gain"]
        and entity_gain >= required["min_pair_correct_entity_gain"]
        and len(entities["position_pair_entity_losses"]) <= required["max_pair_entity_losses"]
        and guard_changes <= required["max_guard_query_changes"]
        and original["query_changes"] <= required["max_official_query_changes"]
    )
    result = {
        "accepted": accepted,
        "official": original,
        "challenge": challenge,
        "entities": entities,
        "pair_gain_ndcg_at_10": pair_gain,
        "pair_cluster_bootstrap_95pct": pair_interval(cases, ranked),
        "guard_query_changes": guard_changes,
        "data_manifest_sha256": manifest_sha,
        "cases_sha256": digest(args.cases),
        "predictions_sha256": digest(args.predictions),
    }
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "version-order-metrics.json", result)
        write_jsonl(args.output / "version-order-ranked.jsonl", ranked)
        write_jsonl(args.output / "version-order-queries.jsonl", augmented)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
