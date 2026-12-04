# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""CPU replay of the cross-project lifecycle retrieval study."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
from statistics import fmean

from evaluate import digest, read_json, read_jsonl, write_json, write_jsonl
from prepare_data import BM25, ndcg


def history_query(case, user_only):
    messages = [
        turn["content"] for turn in case["history"]
        if not user_only or turn["role"] == "user"
    ]
    return " ".join([*messages, case["follow_up"]])


def fuse(first, second):
    combined = Counter()
    for ranking in (first, second):
        for rank, doc in enumerate(ranking, 1):
            combined[doc] += 1 / (60 + rank)
    return sorted(combined, key=lambda doc: (-combined[doc], doc))[:10]


def grouped(items, group):
    out = defaultdict(list)
    for item in items:
        out[item[group]].append(item)
    return out


def query_diagnostics(case, queries):
    year = (case.get("time_constraint") or {}).get("value") if isinstance(case.get("time_constraint"), dict) else None
    return {
        mode: {
            "only_target_version": set(re.findall(r"(?<!\d)1\.\d+(?!\d)", query)) == {case["version"]},
            "preserves_year": None if year is None else bool(re.search(r"(?<!\d)" + year + r"(?!\d)", query)),
        }
        for mode, query in queries.items()
    }


def ranks_and_scores(corpus, cases, predictions):
    by_id = {entry["id"]: entry["queries"] for entry in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {case["id"] for case in cases}:
        raise ValueError("Recorded predictions must cover the frozen cases exactly")
    bm25 = BM25(corpus)
    scored = []
    for case in cases:
        row_id = case["id"]
        queries = dict(by_id[row_id])
        queries.update(
            raw=case["follow_up"], history_user=history_query(case, True),
            history_all=history_query(case, False),
        )
        ranks = {tag: bm25.rank(query) for tag, query in queries.items()}
        if "base" in ranks:
            ranks["base_history_fusion"] = fuse(ranks["base"], ranks["history_user"])
        if "v1" in ranks:
            ranks["v1_history_fusion"] = fuse(ranks["v1"], ranks["history_user"])
        scored.append({
            "id": row_id, "project": case["project"], "topic_id": case["topic_id"],
            "paraphrase_id": case["paraphrase_id"], "source_url": case["source_url"],
            "target": f"{case['project']} {case['version']} {case['event']}",
            "scores": {tag: ndcg(ranked, case["relevance"]) for tag, ranked in ranks.items()},
            "top10": ranks,
            "diagnostics": query_diagnostics(case, {k: q for k, q in queries.items() if k in {"base","v1","candidate"}}),
        })
    return scored


def measure_groups(rows, method):
    topics = grouped(rows, "topic_id").values()
    pairs = grouped(rows, "paraphrase_id").values()
    return {
        "mean_ndcg_at_10": fmean(r["scores"][method] for r in rows),
        "topic_min_ndcg_at_10": fmean(min(r["scores"][method] for r in group) for group in topics),
        "paraphrase_min_ndcg_at_10": fmean(min(r["scores"][method] for r in group) for group in pairs),
        "topics_all_hit_top10": sum(all(r["scores"][method] > 0 for r in group) for group in topics),
        "paraphrases_both_hit_top10": sum(all(r["scores"][method] > 0 for r in group) for group in pairs),
    }


def confidence(rows, candidate, baseline):
    differences = [
        min(r["scores"][candidate] for r in topic) - min(r["scores"][baseline] for r in topic)
        for topic in grouped(rows, "topic_id").values()
    ]
    rng = random.Random(20261204)
    replicates = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(4000))
    return {
        "topic_min_gain": fmean(differences), "topic_wins": sum(value > 1e-12 for value in differences),
        "topic_losses": sum(value < -1e-12 for value in differences),
        "exploratory_topic_bootstrap_95": [replicates[100], replicates[3899]],
    }


def report(rows):
    methods = list(rows[0]["scores"])
    return {
        "questions": len(rows), "topics": len(grouped(rows, "topic_id")),
        "paraphrase_pairs": len(grouped(rows, "paraphrase_id")),
        "methods": {tag: measure_groups(rows, tag) for tag in methods},
        "by_project": {
            project: {tag: measure_groups(entries, tag) for tag in methods}
            for project, entries in grouped(rows, "project").items()
        },
        "comparisons": {
            paste: confidence(rows, "candidate", paste) for paste in ("v1", "base", "history_user")
            if "candidate" in methods and paste in methods
        },
    }


def frozen_inputs(study):
    protocol = read_json(study / "transfer-protocol.json")
    cases, corpus = study / "transfer-cases.jsonl", study / "transfer-corpus.jsonl"
    if digest(cases) != protocol["cases_sha256"] or digest(corpus) != protocol["corpus_sha256"]:
        raise ValueError("The test cases or fixed supplementary corpus changed")
    rows, docs = read_jsonl(cases), read_jsonl(corpus)
    if len(rows) != protocol["questions"] or len(docs) != protocol["documents"]:
        raise ValueError("Unexpected size for frozen inputs")
    if not {doc_id for row in rows for doc_id in row["relevance"]} <= {doc["doc_id"] for doc in docs}:
        raise ValueError("A reference document is missing")
    return protocol, rows, docs


def replay(study, predictions, output):
    protocol, cases, corpus = frozen_inputs(study)
    rankings = ranks_and_scores(corpus, cases, read_jsonl(predictions))
    metrics = report(rankings)
    metrics["predictions_sha256"] = digest(predictions)
    metrics["cases_sha256"] = protocol["cases_sha256"]
    metrics["corpus_sha256"] = protocol["corpus_sha256"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", metrics)
    write_jsonl(output / "rankings.jsonl", rankings)
    return metrics


def decide(protocol, metrics, dev_pass):
    key = "topic_min_ndcg_at_10"
    vals = metrics["methods"]
    if "candidate" not in vals:
        return {"accepted": False, "reason": "no_completed_candidate"}
    margin = vals["candidate"][key] - vals["v1"][key]
    baseline_gap = vals["candidate"][key] - max(vals[tag][key] for tag in ("base", "history_user"))
    per_project_gaps = {
        project: v["candidate"]["mean_ndcg_at_10"] - v["v1"]["mean_ndcg_at_10"]
        for project, v in metrics["by_project"].items()
    }
    gate = protocol["direct_adoption"]
    return {
        "accepted": (dev_pass and margin >= gate["minimum_candidate_gain_over_v1"]
                     and baseline_gap > 0 and min(per_project_gaps.values()) >= -1e-12),
        "development_pass": dev_pass, "candidate_minus_v1_topic_min": margin,
        "candidate_minus_strongest_required_baseline_topic_min": baseline_gap,
        "candidate_minus_v1_mean_by_project": per_project_gaps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "predictions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    opts = parser.parse_args()
    result = replay(opts.study, opts.predictions, opts.output)
    print(result["methods"])
