#!/usr/bin/env python3
"""Prepare frozen Paper2Data splits, fixed & auto-scan manifests, SFT JSONL, and stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.data_prep import (
    build_split_requests,
    build_table_gold_index,
    file_sha256,
    load_and_split_mltables,
    select_fixed_few_shot_examples,
)
from paper2data.prompts import SYSTEM_PROMPT


def make_token_counter(model_dir: str | None):
    if model_dir and Path(model_dir).exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        print(f"[prepare_data] Using official tokenizer from {model_dir}")

        def _count(text: str) -> int:
            return len(tok.encode(text, add_special_tokens=False))

        return _count, tok

    print("[prepare_data] Tokenizer not provided; using conservative char/3.0 heuristic.")

    def _approx(text: str) -> int:
        return int(len(text) / 3.0) + 1

    return _approx, None


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory with train.json, dev.json, test.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for frozen artifacts")
    ap.add_argument("--model-dir", type=str, default=None, help="Optional Ling-3.0-tiny local path for exact token counting")
    ap.add_argument("--max-user-tokens", type=int, default=1450, help="Max user-prompt tokens (leaves room for system + output in 2048/4096)")
    ap.add_argument("--group-size", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    count_tokens_fn, _ = make_token_counter(args.model_dir)

    bundle = load_and_split_mltables(args.raw_dir)
    splits = bundle["splits"]

    coverage_report = {
        "dataset_version": bundle["dataset_version"],
        "raw_sha256": bundle["raw_sha256"],
        "split_papers": bundle["split_papers"],
        "hash_overlaps": bundle["hash_overlaps"],
        "max_user_tokens": args.max_user_tokens,
        "group_size": args.group_size,
        "splits": {},
    }

    # Build fixed and auto_scan requests for every split
    all_requests = {}
    for split_name in ("train", "val", "test"):
        tables = splits[split_name]
        gold_idx = build_table_gold_index(tables)
        (args.out_dir / f"{split_name}_gold.json").write_text(
            json.dumps(gold_idx, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Save raw table codes per split for deterministic backfill during eval (no labels exposed)
        raw_tables_eval = {
            tid: {"table_code": t["table_code"], "text_chunk_selected": t.get("text_chunk_selected") or ""}
            for tid, t in sorted(tables.items())
        }
        (args.out_dir / f"{split_name}_tables.json").write_text(
            json.dumps(raw_tables_eval, ensure_ascii=False), encoding="utf-8"
        )

        coverage_report["splits"][split_name] = {}
        for mode in ("fixed", "auto_scan"):
            reqs, stats = build_split_requests(
                tables=tables,
                mode=mode,
                count_tokens_fn=count_tokens_fn,
                max_user_tokens=args.max_user_tokens,
                group_size=args.group_size,
            )
            all_requests[(split_name, mode)] = reqs
            coverage_report["splits"][split_name][mode] = stats
            write_jsonl(args.out_dir / f"{split_name}_{mode}_requests.jsonl", reqs)

    # Build canonical SFT files for train/val (fixed candidates per v0.2 Section 3.2 & 4.1)
    for split_name in ("train", "val"):
        sft_rows = [
            {
                "request_id": r["request_id"],
                "paper_id": r["paper_id"],
                "table_id": r["table_id"],
                "is_negative_group": r["is_negative_group"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": r["user_prompt"]},
                    {"role": "assistant", "content": r["assistant_target"]},
                ],
            }
            for r in all_requests[(split_name, "fixed")]
        ]
        write_jsonl(args.out_dir / f"sft_{split_name}_fixed.jsonl", sft_rows)

    # Select and freeze Arm B few-shot examples strictly from training split
    few_shot = select_fixed_few_shot_examples(all_requests[("train", "fixed")])
    (args.out_dir / "few_shot_examples.json").write_text(
        json.dumps(few_shot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    coverage_report["few_shot_example_ids"] = [ex["example_id"] for ex in few_shot]

    # Record artifact SHA-256 checksums
    artifact_hashes = {}
    for p in sorted(args.out_dir.glob("*.json*")):
        if p.name == "data_manifest.json":
            continue
        artifact_hashes[p.name] = file_sha256(p)
    coverage_report["artifact_sha256"] = artifact_hashes

    manifest_path = args.out_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(coverage_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Paper2Data Frozen Split & Coverage Summary ===")
    print(f"Papers: train={len(bundle['split_papers']['train'])}, val={len(bundle['split_papers']['val'])}, test={len(bundle['split_papers']['test'])}")
    print(f"Hash overlaps across splits: {bundle['hash_overlaps']}")
    print(f"Few-shot example IDs (Arm B, from train only): {coverage_report['few_shot_example_ids']}")
    for split_name in ("train", "val", "test"):
        for mode in ("fixed", "auto_scan"):
            st = coverage_report["splits"][split_name][mode]
            print(
                f"  {split_name:5s} [{mode:9s}]: tables={st['tables']:2d} cands={st['total_candidates']:4d} "
                f"reqs={st['total_requests']:3d} neg={st['negative_groups']:3d} "
                f"gold_hit={st['gold_result_hits']}/{st['total_gold_results']} ({st['gold_result_recall']*100:.2f}%) "
                f"chunked={st['chunked_requests']} fail={st['overflow_failed_requests']}"
            )
    print(f"Saved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
