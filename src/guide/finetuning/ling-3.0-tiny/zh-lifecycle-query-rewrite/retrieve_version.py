# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Prefer grounded lifecycle records while keeping the fixed BM25 scores."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from evaluate import BM25, frozen_inputs, read_json
from version_order import correct_version_order, named_versions


CROSS_VERSION_QUESTION = re.compile(
    r"哪个版本|哪些版本|哪个分支|哪些分支|分别|各个版本|各版本|比较|对比|区别|哪一版|"
    r"任一版本|相邻版本|后续版本|更高版本|最新版本|另一个版本"
)
NEGATED_TARGET = re.compile(r"不是|并非|不要查|不查|排除|跳过|别查")


def grounded_query_entity(case, original_query):
    """Return the rewritten query and an unambiguous version grounded in the user text."""
    follow_up = case["follow_up"]
    query = correct_version_order(case["history"], follow_up, original_query)
    if CROSS_VERSION_QUESTION.search(follow_up) or NEGATED_TARGET.search(follow_up):
        return query, None
    versions = named_versions(query)
    if len(versions) != 1:
        return query, None
    if query != original_query:
        return query, versions[0]

    current = named_versions(follow_up)
    if not current:
        context = " ".join(turn["content"] for turn in case["history"] if turn["role"] == "user")
        if NEGATED_TARGET.search(context):
            return query, None
        current = named_versions(context)
    if versions == current:
        return query, versions[0]
    return query, None


class GroundedVersionRanker:
    def __init__(self, corpus):
        self.rank_bm25 = BM25(corpus)
        self.entities = {
            doc["doc_id"]: (doc["project"].casefold(), doc["version"]) for doc in corpus
        }

    def rank(self, case, original_query, k=10):
        query, grounded = grounded_query_entity(case, original_query)
        if grounded is None:
            return self.rank_bm25.rank(query, k)
        ranked = self.rank_bm25.rank(query, k=len(self.entities))
        preferred = [doc_id for doc_id in ranked if self.entities[doc_id] == grounded]
        remainder = [doc_id for doc_id in ranked if self.entities[doc_id] != grounded]
        return (preferred + remainder)[:k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dialogue", type=Path, required=True)
    parser.add_argument("--query", required=True, help="One rewrite produced by the selected adapter")
    args = parser.parse_args()
    _, corpus, _ = frozen_inputs(args.data_dir, "test")
    for index, doc_id in enumerate(GroundedVersionRanker(corpus).rank(read_json(args.dialogue), args.query), 1):
        print(f"{index:2d}  {doc_id}")


if __name__ == "__main__":
    main()
