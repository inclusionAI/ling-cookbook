"""Mine weak negatives in the training split using the frozen Ling model."""

import argparse
import hashlib
import json
from pathlib import Path

from metrics import SLOTS
from pairs import margins, ordered_indices
from selector import CONFIG, load_model, load_rows


def candidates(row, values):
    """Take the highest-scoring impostor and a distinct lexical or semantic rival."""
    gold = SLOTS.find(row["label"])
    order = ordered_indices(row)
    if "gold_id" in row:
        matches = [i for i in order if row["candidate_ids"][i] == row["gold_id"]]
        if matches != ([gold] if gold >= 0 else []):
            raise ValueError("Candidate IDs disagree with the gold label")
    rivals = [i for i in order if i != gold]
    if gold >= 0:
        rivals = [i for i in rivals if row["candidates"][i] != row["candidates"][gold]]
    if len(rivals) < 2:
        raise ValueError("Need two distinct rivals")
    rivals.sort(key=lambda i: -values[i])
    top = SLOTS.index(row["bm25_top1"]) if "bm25_top1" in row else None
    second = top if top in rivals[1:] else rivals[1]
    return [rivals[0], second]


def main():
    from transformers import set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    set_seed(CONFIG["seed"])
    rows = load_rows(args.train)
    tokenizer, base = load_model(args.model)
    values = margins(base, tokenizer, rows)
    negatives = {r["id"]: candidates(r, v) for r, v in zip(rows, values)}
    report = {
        "sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "negatives": negatives,
        "impostor_scored_above_zero": sum(
            v[negatives[r["id"]][0]] > 0 for r, v in zip(rows, values)
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Mined {len(negatives) * 2} weak negatives for {len(rows)} training queries")


if __name__ == "__main__":
    main()
