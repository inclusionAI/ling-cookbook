"""Run the same six-way decision twice, always starting from text and disk weights."""

import argparse
import json
from pathlib import Path

from common import answer, open_model, predict, read_rows


def run_split(model_dir, adapter, split, path):
    rows = read_rows(split)
    texts = [row["text"] for row in rows]
    if not texts or len({row["id"] for row in rows}) != len(texts):
        raise ValueError(f"Empty split or duplicate ID in {split}")
    print(f"{split}: evaluating base on {len(texts)} tickets", flush=True)
    model, tokenizer = open_model(model_dir)
    base = predict(model, tokenizer, texts)
    del model
    print(f"{split}: evaluating saved adapter", flush=True)
    model, tokenizer = open_model(model_dir, adapter)
    tuned = predict(model, tokenizer, texts)
    lines = []
    for row, before, after in zip(rows, base, tuned, strict=True):
        entry = {
            "id": row["id"],
            "base": answer(before),
            "tuned": answer(after),
            "base_scores": before,
            "tuned_scores": after,
        }
        lines.append(json.dumps(entry, allow_nan=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="work/adapters")
    parser.add_argument("--results-dir", type=Path, default=Path("work/results"))
    parser.add_argument("--split", choices=("test", "contrast", "both"), default="both")
    args = parser.parse_args()
    for asset in ("adapter_config.json", "adapters.safetensors"):
        if not (Path(args.adapter) / asset).is_file():
            parser.error(f"{asset} missing: train first or install the verified adapter.")
    for split, name in (("test", "predictions.jsonl"), ("contrast", "contrast_predictions.jsonl")):
        if args.split in ("both", split):
            run_split(args.model, args.adapter, split, args.results_dir / name)


if __name__ == "__main__":
    main()
