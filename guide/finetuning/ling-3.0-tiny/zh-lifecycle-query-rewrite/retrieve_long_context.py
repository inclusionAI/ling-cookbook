# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Rank lifecycle records using both rewrites when long context is available."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import frozen_inputs, read_json
from retrieve_version import CROSS_VERSION_QUESTION, NEGATED_TARGET, GroundedVersionRanker, grounded_query_entity
from version_order import named_versions


class LongContextRanker:
    def __init__(self, corpus):
        self.version_ranker = GroundedVersionRanker(corpus)
        self.known_versions = set(self.version_ranker.entities.values())

    def versions(self, text):
        result = set()
        for project, version in named_versions(text):
            key = (project, version)
            if key not in self.known_versions and version.endswith(".0"):
                major = (project, version[:-2])
                if major in self.known_versions:
                    key = major
            result.add(key)
        return result

    def rank(self, case, base_query, qlora_query, k=10):
        ranker = self.version_ranker
        if len(case["history"]) < 6:
            return ranker.rank(case, qlora_query, k), "original_version_ranking"

        focus = case["follow_up"]
        fallback = base_query.strip() or qlora_query
        if (CROSS_VERSION_QUESTION.search(focus) or NEGATED_TARGET.search(focus)
                or len(self.versions(focus)) > 1):
            return ranker.rank_bm25.rank(fallback, k), "base_rewrite"

        query, grounded = grounded_query_entity(case, qlora_query)
        if grounded in self.known_versions:
            return ranker.rank(case, qlora_query, k), "existing_version_evidence"

        base_versions = self.versions(base_query)
        lora_versions = self.versions(query)
        context = " ".join([*(turn["content"] for turn in case["history"]), focus])
        if (len(base_versions) == 1 and base_versions == lora_versions
                and base_versions <= self.known_versions and base_versions <= self.versions(context)):
            entity = next(iter(base_versions))
            ranked = ranker.rank_bm25.rank(query, k=len(ranker.entities))
            ranked.sort(key=lambda doc_id: ranker.entities[doc_id] != entity)
            return ranked[:k], "rewrite_agreement"

        return ranker.rank_bm25.rank(fallback, k), "base_rewrite"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dialogue", type=Path, required=True)
    parser.add_argument("--base-query", required=True)
    parser.add_argument("--qlora-query", required=True)
    args = parser.parse_args()
    _, corpus, _ = frozen_inputs(args.data_dir, "test")
    ranked, rule = LongContextRanker(corpus).rank(read_json(args.dialogue), args.base_query, args.qlora_query)
    by_id = {doc["doc_id"]: doc for doc in corpus}
    keys = ("doc_id", "entity", "event", "date", "precision", "status", "source_url")
    print(json.dumps({
        "ranking_rule": rule,
        "candidate_documents": [{key: by_id[doc_id][key] for key in keys} for doc_id in ranked],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
