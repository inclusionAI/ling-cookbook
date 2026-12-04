# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Measure version-grounded ordering against global BM25 on identical rewrites."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from collections import defaultdict

from evaluate import digest, frozen_inputs, history_baseline_queries, ndcg, read_json, read_jsonl, write_json, write_jsonl
from retrieve_version import GroundedVersionRanker, grounded_query_entity


ROOT = Path(__file__).resolve().parent


def diagnose(rows, corpus, predictions):
    ranker = GroundedVersionRanker(corpus)
    bm25 = ranker.rank_bm25
    by_id = {row["id"]: row["queries"] for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {row["id"] for row in rows}:
        raise ValueError("Predictions must cover each case exactly once")
    scored = []
    for row in rows:
        queries = by_id[row["id"]]
        if queries["raw"] != row["follow_up"]:
            raise ValueError(f"Original follow-up changed for {row['id']}")
        original = queries["qlora"]
        corrected, target = grounded_query_entity(row, original)
        ranks = {
            "raw": bm25.rank(queries["raw"]),
            "base": bm25.rank(queries["base"]),
            "history_user": bm25.rank(history_baseline_queries(row)["history_user"]),
            "qlora": bm25.rank(original),
            "qlora_with_order": bm25.rank(corrected),
            "grounded_version": ranker.rank(row, original),
        }
        scores = {name: ndcg(docs, row["relevance"]) for name, docs in ranks.items()}
        scored.append({"id": row["id"], "project": row["project"], "category": row["category"],
                       "grounded_entity": target, "nDCG@10": scores, "ranked": ranks})

    def aggregates(records):
        methods = records[0]["nDCG@10"]
        value = {method: statistics.fmean(row["nDCG@10"][method] for row in records) for method in methods}
        deltas = [row["nDCG@10"]["grounded_version"] - row["nDCG@10"]["qlora_with_order"] for row in records]
        return {"n": len(records), "nDCG@10": value, "gain_over_qlora_with_order": statistics.fmean(deltas),
                "wins": sum(x > 1e-12 for x in deltas), "losses": sum(x < -1e-12 for x in deltas),
                "grounded_count": sum(row["grounded_entity"] is not None for row in records)}

    def by_group(key):
        group = defaultdict(list)
        for row in scored:
            group[row[key]].append(row)
        return {name: aggregates(records) for name, records in sorted(group.items())}

    return {**aggregates(scored), "by_project": by_group("project"), "by_category": by_group("category")}, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--protocol", type=Path, help="Verify frozen case and ranking hashes before scoring")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows, corpus, manifest_sha = frozen_inputs(args.data_dir, args.split)
    if args.cases:
        rows = read_jsonl(args.cases)
    if args.protocol:
        protocol = read_json(args.protocol)
        if (args.cases is None or len(rows) != protocol["n"]
                or digest(args.cases) != protocol["cases_sha256"]
                or manifest_sha != protocol["data_manifest_sha256"]
                or digest(ROOT / "retrieve_version.py") != protocol["reranker_sha256"]
                or digest(ROOT / "version_order.py") != protocol["order_sha256"]):
            raise ValueError("Cases, corpus or ranking logic differ from the frozen protocol")
    predictions = read_jsonl(args.predictions)
    metrics, assessed = diagnose(rows, corpus, predictions)
    metrics["data_manifest_sha256"] = manifest_sha
    if args.cases:
        metrics["cases_sha256"] = digest(args.cases)
    metrics["predictions_sha256"] = digest(args.predictions)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "retrieval-metrics.json", metrics)
        write_jsonl(args.output / "retrieval-ranked.jsonl", assessed)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
