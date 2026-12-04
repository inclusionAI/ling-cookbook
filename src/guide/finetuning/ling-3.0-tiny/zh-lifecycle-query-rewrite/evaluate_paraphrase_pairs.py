# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Replay two equivalent phrasings for each independent lifecycle discussion."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from evaluate import digest, frozen_inputs, history_baseline_queries, ndcg, read_json, read_jsonl
from evaluate_long_threads import jsonl_bytes, validate, write_json
from retrieve_long_context import LongContextRanker


ROOT = Path(__file__).resolve().parent
PHRASINGS = ("a", "b")
METHODS = ("raw", "history_user", "history_all", "base", "qlora", "long_context")


def generation_cases(pairs):
    for pair in pairs:
        for label, follow_up in zip(PHRASINGS, pair["follow_ups"]):
            yield {
                "id": f"{pair['id']}:{label}",
                "history": pair["history"],
                "follow_up": follow_up,
            }


def load_frozen(args):
    _, corpus, manifest_sha = frozen_inputs(args.data_dir, "test")
    protocol = read_json(args.protocol)
    if protocol["data_manifest_sha256"] != manifest_sha or protocol["cases_sha256"] != digest(args.cases):
        raise ValueError("The cases or corpus manifest changed")
    if protocol["public_scenarios_sha256"] != digest(ROOT / "public-scenarios.jsonl"):
        raise ValueError("The earlier public scenarios changed")
    if protocol["long_threads_sha256"] != digest(ROOT / "long-threads.jsonl"):
        raise ValueError("The earlier long-context cases changed")
    for name, expected in protocol["ranker_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"The frozen ranker or its dependency changed: {name}")

    pairs = read_jsonl(args.cases)
    if len(pairs) != protocol["n_pairs"] or any(
        len(pair["follow_ups"]) != len(PHRASINGS)
        or len(set(pair["follow_ups"])) != len(PHRASINGS)
        or any(not text.strip() for text in pair["follow_ups"])
        for pair in pairs
    ):
        raise ValueError("Each frozen topic needs exactly two distinct questions")
    old_sources = {row["scenario_source_url"] for row in read_jsonl(ROOT / "public-scenarios.jsonl")}
    old_sources.update(row["source_url"] for row in read_jsonl(ROOT / "long-threads.jsonl"))
    validate([{**pair, "follow_up": pair["follow_ups"][0]} for pair in pairs], corpus, old_sources)
    return pairs, corpus, protocol


def prepare(args, pairs, protocol):
    packed = jsonl_bytes(generation_cases(pairs))
    if sha256(packed).hexdigest() != protocol["gpu_cases_sha256"]:
        raise ValueError("The generated pair inputs changed")
    (args.output / "gpu-cases.jsonl").write_bytes(packed)
    write_json(args.output / "gpu-protocol.json", {
        "n": len(pairs) * len(PHRASINGS),
        "cases_sha256": protocol["gpu_cases_sha256"],
        "data_manifest_sha256": protocol["data_manifest_sha256"],
        "generation": protocol["generation"],
    })


def score_pair(pair, generated, router):
    original = router.version_ranker.rank_bm25
    variants = []
    for label, follow_up in zip(PHRASINGS, pair["follow_ups"]):
        case_id = f"{pair['id']}:{label}"
        outputs = generated[case_id]
        if outputs.keys() != {"raw", "base", "qlora"} or outputs["raw"] != follow_up:
            raise ValueError(f"Prediction methods or prompt changed: {case_id}")
        model_input = {**pair, "follow_up": follow_up}
        queries = {**outputs, **history_baseline_queries(model_input)}
        lists = {key: original.rank(query) for key, query in queries.items()}
        lists["long_context"], rule = router.rank(model_input, outputs["base"], outputs["qlora"])
        variants.append({
            "id": case_id,
            "follow_up": follow_up,
            "ranking_rule": rule,
            "methods": {key: {"nDCG@10": ndcg(ids, pair["relevance"]), "doc_ids": ids}
                        for key, ids in lists.items()},
        })
    return {
        "id": pair["id"], "project": pair["project"], "category": pair["category"],
        "source_url": pair["source_url"], "relevance": pair["relevance"], "variants": variants,
    }


def pair_scores(rows, method):
    scores = [[variant["methods"][method]["nDCG@10"] for variant in row["variants"]] for row in rows]
    minimum = [min(pair) for pair in scores]
    return {
        "mean_pair_min_nDCG@10": fmean(minimum),
        "mean_nDCG@10": fmean(score for pair in scores for score in pair),
        "both_hit@10": sum(value > 0 for value in minimum),
        "both_rank1": sum(value >= 1 - 1e-12 for value in minimum),
    }, minimum


def score(args, pairs, corpus, protocol):
    if args.predictions is None:
        raise ValueError("score requires --predictions")
    rows = read_jsonl(args.predictions)
    generated = {row["id"]: row["queries"] for row in rows}
    if len(rows) != len(generated) or generated.keys() != {case["id"] for case in generation_cases(pairs)}:
        raise ValueError("Predictions must cover both questions of every topic exactly once")

    router = LongContextRanker(corpus)
    scored = [score_pair(pair, generated, router) for pair in pairs]
    stats = {method: pair_scores(scored, method) for method in METHODS}
    diffs = [after - before for after, before in zip(stats["long_context"][1], stats["base"][1])]
    report = {
        "n_pairs": len(scored),
        "n_queries": len(generated),
        "primary_metric": protocol["primary_metric"],
        "methods": {key: stats[key][0] for key in METHODS},
        "long_context_minus_base_pair_min": {
            "mean": fmean(diffs),
            "improved": sum(value > 1e-12 for value in diffs),
            "unchanged": sum(abs(value) <= 1e-12 for value in diffs),
            "degraded": sum(value < -1e-12 for value in diffs),
        },
        "cases_sha256": protocol["cases_sha256"],
        "predictions_sha256": digest(args.predictions),
        "data_manifest_sha256": protocol["data_manifest_sha256"],
    }
    write_json(args.output / "paraphrase-pairs-metrics.json", report)
    (args.output / "paraphrase-pairs-rankings.jsonl").write_bytes(jsonl_bytes(scored))
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cases", type=Path, default=ROOT / "paraphrase-pairs.jsonl")
    parser.add_argument("--protocol", type=Path, default=ROOT / "paraphrase-pairs-protocol.json")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs, corpus, protocol = load_frozen(args)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare(args, pairs, protocol)
    else:
        score(args, pairs, corpus, protocol)


if __name__ == "__main__":
    main()
