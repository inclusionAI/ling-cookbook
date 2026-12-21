#!/usr/bin/env python3
"""Prepare v2 Paper2Data dataset with:
1. Prompt-only whitespace compaction (exact unmodified table_code & char_span preserved).
2. Table-anchored context sentence selection (even for chunked tables).
3. Multi-entry SFT training set: train_fixed + unique train_auto_scan + training-only
   synchronized entity-renamed augmentation (strictly 8 train papers, 0 val/test leakage).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.data_prep import (
    build_augmented_train_tables,
    build_split_requests,
    build_table_gold_index,
    file_sha256,
    load_and_split_mltables,
    select_fixed_few_shot_examples,
)
from paper2data.prompts import SYSTEM_PROMPT


def make_token_counter(model_dir: str | None, allow_approx: bool = False):
    if model_dir and Path(model_dir).exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        print(f"[prepare_data_v2] Using official tokenizer from {model_dir}")

        def _count(text: str) -> int:
            return len(tok.encode(text, add_special_tokens=False))

        return _count
    if not allow_approx:
        raise ValueError(
            "--model-dir pointing to an official Ling-3.0-tiny tokenizer is required for reproducible runs. "
            "Pass --allow-approx-tokenizer only for non-benchmark dry runs."
        )
    print("[prepare_data_v2] WARNING: Using approximate char/3.0 token counter (--allow-approx-tokenizer).")
    return lambda text: int(len(text) / 3.0) + 1


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def req_to_sft(r: dict, source_tag: str) -> dict:
    return {
        "request_id": f"{source_tag}__{r['request_id']}",
        "paper_id": r["paper_id"],
        "table_id": r["table_id"],
        "source_tag": source_tag,
        "is_negative_group": r["is_negative_group"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["user_prompt"]},
            {"role": "assistant", "content": r["assistant_target"]},
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=str, default=None, help="Path to official Ling-3.0-tiny tokenizer (required unless --allow-approx-tokenizer)")
    ap.add_argument("--allow-approx-tokenizer", action="store_true", help="Allow char/3 heuristic for dry runs only")
    ap.add_argument("--max-user-tokens", type=int, default=1500)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    count_tokens_fn = make_token_counter(args.model_dir, allow_approx=args.allow_approx_tokenizer)

    bundle = load_and_split_mltables(args.raw_dir)
    splits = bundle["splits"]

    report = {
        "version": "v2_anchored_compact_multientry_aug",
        "dataset_version": bundle["dataset_version"],
        "raw_sha256": bundle["raw_sha256"],
        "split_papers": bundle["split_papers"],
        "hash_overlaps": bundle["hash_overlaps"],
        "max_user_tokens": args.max_user_tokens,
        "group_size": args.group_size,
        "splits": {},
    }

    all_requests = {}
    for split_name in ("train", "val", "test"):
        tables = splits[split_name]
        gold_idx = build_table_gold_index(tables)
        (args.out_dir / f"{split_name}_gold.json").write_text(
            json.dumps(gold_idx, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raw_tables_eval = {
            tid: {"table_code": t["table_code"], "text_chunk_selected": t.get("text_chunk_selected") or ""}
            for tid, t in sorted(tables.items())
        }
        (args.out_dir / f"{split_name}_tables.json").write_text(
            json.dumps(raw_tables_eval, ensure_ascii=False), encoding="utf-8"
        )

        report["splits"][split_name] = {}
        for mode in ("fixed", "auto_scan"):
            reqs, stats = build_split_requests(
                tables=tables,
                mode=mode,
                count_tokens_fn=count_tokens_fn,
                max_user_tokens=args.max_user_tokens,
                group_size=args.group_size,
            )
            all_requests[(split_name, mode)] = reqs
            report["splits"][split_name][mode] = stats
            # Physically separate evaluation inputs from gold targets for val/test request files!
            if split_name in ("val", "test"):
                eval_only_reqs = [
                    {k: v for k, v in r.items() if k != "assistant_target"} for r in reqs
                ]
                write_jsonl(args.out_dir / f"{split_name}_{mode}_requests.jsonl", eval_only_reqs)
            else:
                write_jsonl(args.out_dir / f"{split_name}_{mode}_requests.jsonl", reqs)

    # Build v2 training SFT set (STRICTLY from the 8 training papers!):
    # 1) All train_fixed groups (315)
    train_fixed = all_requests[("train", "fixed")]
    seen_span_sigs = {
        (r["table_id"], tuple(tuple(c["char_span"]) for c in r["target_candidates"]))
        for r in train_fixed
    }
    sft_train = [req_to_sft(r, "train_fixed") for r in train_fixed]

    # 2) Unique train_auto_scan groups (different candidate grouping / scanner negatives / 8 recovered Results)
    train_auto_unique = []
    for r in all_requests[("train", "auto_scan")]:
        sig = (r["table_id"], tuple(tuple(c["char_span"]) for c in r["target_candidates"]))
        if sig not in seen_span_sigs:
            seen_span_sigs.add(sig)
            train_auto_unique.append(r)
            sft_train.append(req_to_sft(r, "train_auto_scan"))

    # 3) Synchronized entity-renamed augmented tables (strictly from the 8 train papers)
    aug_tables = build_augmented_train_tables(splits["train"], seed=args.seed)
    aug_reqs, aug_stats = build_split_requests(
        tables=aug_tables,
        mode="auto_scan",
        count_tokens_fn=count_tokens_fn,
        max_user_tokens=args.max_user_tokens,
        group_size=args.group_size,
    )
    for r in aug_reqs:
        sft_train.append(req_to_sft(r, "train_aug_autoscan"))

    write_jsonl(args.out_dir / "sft_train_v2.jsonl", sft_train)
    sft_val = [req_to_sft(r, "val_fixed") for r in all_requests[("val", "fixed")]]
    write_jsonl(args.out_dir / "sft_val_fixed.jsonl", sft_val)

    # Freeze Arm B few-shot examples strictly from train_fixed
    few_shot = select_fixed_few_shot_examples(train_fixed)
    (args.out_dir / "few_shot_examples.json").write_text(
        json.dumps(few_shot, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report["v2_sft_composition"] = {
        "train_fixed_groups": len(train_fixed),
        "train_auto_scan_unique_groups": len(train_auto_unique),
        "train_augmented_tables": len(aug_tables),
        "train_augmented_groups": len(aug_reqs),
        "train_augmented_stats": aug_stats,
        "total_sft_train_groups": len(sft_train),
        "total_sft_train_neg_groups": sum(1 for x in sft_train if x["is_negative_group"]),
        "independent_train_papers": len(bundle["split_papers"]["train"]),
    }
    report["few_shot_example_ids"] = [ex["example_id"] for ex in few_shot]

    artifact_hashes = {}
    for p in sorted(args.out_dir.glob("*.json*")):
        if p.name == "data_manifest.json":
            continue
        artifact_hashes[p.name] = file_sha256(p)
    report["artifact_sha256"] = artifact_hashes

    manifest_path = args.out_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Paper2Data v2 Frozen Split & Augmentation Summary ===")
    for split_name in ("train", "val", "test"):
        for mode in ("fixed", "auto_scan"):
            st = report["splits"][split_name][mode]
            print(
                f"  {split_name:5s} [{mode:9s}]: tables={st['tables']:2d} cands={st['total_candidates']:4d} "
                f"reqs={st['total_requests']:3d} neg={st['negative_groups']:3d} "
                f"gold_hit={st['gold_result_hits']}/{st['total_gold_results']} ({st['gold_result_recall']*100:.2f}%) "
                f"chunked={st['chunked_requests']} fail={st['overflow_failed_requests']}"
            )
    comp = report["v2_sft_composition"]
    print(
        f"  SFT v2 train total: {comp['total_sft_train_groups']} groups "
        f"(fixed={comp['train_fixed_groups']}, auto_unique={comp['train_auto_scan_unique_groups']}, "
        f"aug={comp['train_augmented_groups']} from {comp['train_augmented_tables']} tables, "
        f"neg={comp['total_sft_train_neg_groups']}, still {comp['independent_train_papers']} independent train papers)"
    )


if __name__ == "__main__":
    main()
