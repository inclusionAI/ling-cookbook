# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Replay the published adapter on two lifecycle events from the same discussion."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from evaluate import digest, frozen_inputs, measure, read_json, read_jsonl, write_json, write_jsonl
from prepare_data import ndcg
from retrieve_long_context import LongContextRanker

ROOT = Path(__file__).resolve().parent
METHODS = ("raw", "base", "qlora", "existing_application")


def replay(data_dir):
    path = ROOT / "event-contrast-cases.jsonl"
    pred_path = ROOT / "event-contrast-predictions.jsonl"
    protocol = read_json(ROOT / "event-contrast-protocol.json")
    _, corpus, manifest = frozen_inputs(data_dir, "test")
    if (digest(path) != protocol["cases_sha256"]
            or digest(pred_path) != protocol["predictions_sha256"]
            or manifest != protocol["data_manifest_sha256"]):
        raise ValueError("Unexpected data, manifest or predictions")
    cases = read_jsonl(path)
    predictions = read_jsonl(pred_path)
    report, ranked = measure(cases, corpus, predictions)
    if set(report["nDCG@10"]) != set(METHODS[:3]):
        raise ValueError("Expected raw, base and published adapter predictions")
    lookup = {record["id"]:record["queries"] for record in predictions}
    router = LongContextRanker(corpus)
    source_scores = defaultdict(list)
    group_scores = defaultdict(list)
    source_topics = defaultdict(list)
    for case, record in zip(cases, ranked, strict=True):
        if case["id"] != record["id"] or lookup[case["id"]]["raw"] != case["follow_up"]:
            raise ValueError("Prediction order or source query changed")
        labels = case["relevance"]
        queries = lookup[case["id"]]
        documents, rule = router.rank(
            {"history":case["history"],"follow_up":case["follow_up"]},
            queries["base"],queries["qlora"],
        )
        record["methods"]["existing_application"] = {
            "nDCG@10":ndcg(documents,labels), "doc_ids":documents, "rule":rule,
        }
        record["source_url"] = case["source_url"]
        record["topic_id"] = case["topic_id"]
        source_scores[case["source_url"]].append(record["methods"])
        group_scores[case["pair_id"]].append(record["methods"])
        source_topics[case["source_url"]].append((case["event"],case["variant"]))
    required = {("release","a"),("release","b"),("eol","a"),("eol","b")}
    if (len(source_scores) != protocol["sources"] or len(ranked) != protocol["n"]
            or any(len(group) != 4 or set(group) != required for group in source_topics.values())):
        raise ValueError("A source must pair both events and both phrasings")
    metrics = {
        "sources":len(source_scores), "wording_pairs":len(group_scores), "questions":len(ranked),
        "data_manifest_sha256":manifest,"cases_sha256":digest(path),"predictions_sha256":digest(pred_path),
        "methods":{},
    }
    for name in METHODS:
        metrics["methods"][name] = {
            "mean_nDCG@10":fmean(record["methods"][name]["nDCG@10"] for record in ranked),
            "mean_source_min_nDCG@10":fmean(min(scores[name]["nDCG@10"] for scores in group)
                                              for group in source_scores.values()),
            "mean_pair_min_nDCG@10":fmean(min(scores[name]["nDCG@10"] for scores in group)
                                            for group in group_scores.values()),
        }
    return metrics, ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    metrics, ranked = replay(args.data_dir)
    if args.output:
        args.output.mkdir(parents=True,exist_ok=True)
        write_json(args.output/"event-contrast-metrics.json",metrics)
        write_jsonl(args.output/"event-contrast-rankings.jsonl", ranked)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
