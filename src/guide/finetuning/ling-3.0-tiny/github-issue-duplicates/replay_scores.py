"""Replay validation and test decisions from text-free scores with Python 3.10+.

This checks split identities, thresholds and metrics using the saved coefficients.
It does not rerun retrieval, language model inference, or weight fitting.
"""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from calibrate import refine
from evaluate_fusion import evaluate_group
from fusion import category, controls, lexical
from metrics import SLOTS
from pairs import check_splits
from train_fusion import calibrated, digest_file

RESULTS = Path(__file__).resolve().parent / "results" / "fusion"
SOURCES = ("base", "round1", "round2")
SCORES_SHA256 = "3bdcc68e4352a42ecfdf9512b63343e9b0809310f24e5a7722cffbf32522313b"


def check_row(r):
    ids = r["candidate_ids"]
    extra = r["extra_candidate_id"]
    gold = r["gold_id"]
    if (
        len(ids) != 5
        or len(set(ids)) != 5
        or extra in ids
        or r["query_id"] in [*ids, extra, gold]
        or r["reviewed_unique"] != (gold is None)
        or r["label"] != (SLOTS[ids.index(gold)] if gold in ids else "N")
    ):
        raise ValueError("Inconsistent query, candidates or label")
    lexical(r)
    scores = r["bm25_scores"]
    first = min(range(5), key=lambda i: (-scores[i], ids[i]))
    if r["bm25_top1"] != SLOTS[first] or (
        extra is not None and not 0 <= r["extra_score"] <= min(scores)
    ):
        raise ValueError("Inconsistent retrieval metadata")
    vectors = [r["margins"]]
    if (r["control_margins"] is not None) != (gold in ids and extra is not None):
        raise ValueError("Missing or spurious removal control")
    if r["control_margins"] is not None:
        vectors.append(r["control_margins"])
    for block in vectors:
        for name in SOURCES:
            if len(block[name]) != 5 or not all(map(math.isfinite, block[name])):
                raise ValueError(f"Invalid margins for {name}")


def load_scores(path, manifest):
    groups = {name: [] for name in manifest}
    queries = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            check_row(row)
            key = row["repo"], row["query_id"]
            if key in queries:
                raise ValueError("Repeated query")
            queries.add(key)
            # Only placeholders are needed to swap the sixth result into the gold slot.
            row.update(
                candidates=list(SLOTS),
                extra_candidate="F" if row["extra_candidate_id"] is not None else None,
            )
            groups[row["split"]].append(row)
    check_splits(groups.values())
    for name, rows in groups.items():
        meta = manifest[name]
        counts = Counter(category(r) for r in rows)
        if (
            len(rows) != meta["n"]
            or counts["hit"] != meta["covered"]
            or counts["new"] != meta["new"]
            or counts["miss"] != meta["missing"]
            # Repository names are pseudonyms in the score archive.
            or sorted(Counter(r["repo"] for r in rows).values())
            != sorted(meta["by_repo"].values())
        ):
            raise ValueError(f"Unexpected data composition for {name}")
    return groups


def samples(rows):
    removed = list(controls(rows))
    return {
        source: [(r, r["margins"][source]) for r in rows]
        + [(r, r["control_margins"][source]) for r in removed]
        for source in SOURCES
    }


def load_samples(path):
    """Load the published snapshot, with removal controls after each split's main rows."""
    path = Path(path)
    if digest_file(path) != SCORES_SHA256:
        raise ValueError("Expected the original scores.jsonl.gz archive")
    groups = load_scores(path, json.loads((RESULTS / "splits.json").read_text()))
    return {name: samples(rows) for name, rows in groups.items()}


def replay(path):
    heads = json.loads((RESULTS / "heads.json").read_text())
    expected = json.loads((RESULTS / "results.json").read_text())
    if digest_file(RESULTS / "heads.json") != expected["heads"]:
        raise ValueError("Saved coefficients differ from the reported run")
    groups = load_samples(path)
    # Earlier thresholds were fitted only on the original validation split.
    for source, rule in expected["previous"].items():
        val = groups["validation"][source]
        main = [(r, v) for r, v in val if not r.get("removed")]
        removed = [v for r, v in val if r.get("removed")]
        fit, _ = refine([r for r, _ in main], [v for _, v in main], removed)
        if any(fit[k] != rule[k] for k in ("method", "threshold")):
            raise ValueError(f"Previous decision rule changed for {source}")
    for name, model in heads["models"].items():
        source = model["source"] or "round2"
        validation = groups["validation"][source] + groups["multi_validation"][source]
        if calibrated(model, validation) != model:
            raise ValueError(f"Validation threshold or metrics changed for {name}")
    print(
        "Verified validation fits:",
        len(heads["models"]),
        "and previous rules:",
        len(expected["previous"]),
    )
    tests = {k: groups[k] for k in expected["data"]}
    tests["all"] = {
        k: [item for group in tests.values() for item in group[k]] for k in SOURCES
    }
    for name, rows in tests.items():
        results = evaluate_group(rows, heads, expected["previous"])
        if results != expected["splits"][name]:
            raise ValueError(f"Evaluation metrics changed for {name}")
        ranked, gated = results["fusion_rank"], results[heads["selected"]]
        print(
            f"{name}: {len(results)} comparisons verified, "
            f"fusion top-1 {ranked['hit_correct']}/{ranked['hit_n']}, "
            f"with abstention {gated['correct']}/{gated['n']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="scores.jsonl.gz")
    replay(parser.parse_args().input)
