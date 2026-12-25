"""Merge, validate, deduplicate, and create group-isolated stratified curriculum splits.

Guarantees:
1. Missing `--exclude-jsonl` files fail loudly (FileNotFoundError) instead of silently skipping.
2. All records sharing a `group_id` (or normalized query when `group_id` is absent) are assigned
   to the exact same split — preventing cross-split leakage of noise variants.
3. Stratifies groups across `(modality, gold_state, length_bucket)` and emits `splits_manifest.json`
   with frozen test IDs and SHA256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ling_compress.schema import parse_compressor_output


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_excluded_queries(paths: list[Path]) -> set[str]:
    excluded: set[str] = set()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Required --exclude-jsonl file not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                q = rec.get("query") or rec.get("input") or ""
                if q:
                    excluded.add(_norm_q(str(q)))
    return excluded


def _dedup_key(rec: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(rec["query"].encode("utf-8"))
    h.update(b"\x00")
    h.update(rec["raw_text"].encode("utf-8"))
    return h.hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _record_state(rec: dict[str, Any]) -> str:
    return str(rec.get("gold_state") or ("none" if rec.get("is_negative") else "high"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create group-isolated stratified curriculum splits.")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/splits_v2"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--t4-max-tokens", type=int, default=4096)
    parser.add_argument("--grpo-max-tokens", type=int, default=16384)
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="*",
        default=[],
        help="Held-out benchmark files whose queries must be dropped (fails if any path is missing).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    excluded_queries = _load_excluded_queries(args.exclude_jsonl)
    seen: set[str] = set()
    valid_records: list[dict[str, Any]] = []
    rejected = 0
    leaked_dropped = 0

    for in_file in args.inputs:
        with in_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if _norm_q(rec["query"]) in excluded_queries:
                    leaked_dropped += 1
                    continue
                key = _dedup_key(rec)
                if key in seen:
                    continue

                assistant_reply = rec["messages"][-1]["content"]
                parsed = parse_compressor_output(assistant_reply, valid_block_ids=rec["valid_block_ids"])
                if not parsed.is_fully_compliant:
                    rejected += 1
                    continue

                seen.add(key)
                valid_records.append(rec)

    # Group strictly by group_id (fallback: normalized query) BEFORE splitting
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in valid_records:
        gid = str(rec.get("group_id") or _norm_q(rec["query"]))
        by_group[gid].append(rec)

    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for gid, recs in by_group.items():
        head = recs[0]
        key = (head["modality"], _record_state(head), head["length_bucket"])
        strata[key].append(gid)

    train_all: list[dict[str, Any]] = []
    val_all: list[dict[str, Any]] = []
    test_all: list[dict[str, Any]] = []

    for gids in strata.values():
        rng.shuffle(gids)
        n = len(gids)
        n_test = max(1, round(n * args.test_ratio)) if n >= 4 else 0
        n_val = max(1, round(n * args.val_ratio)) if n >= 6 else 0
        for gid in gids[:n_test]:
            test_all.extend(by_group[gid])
        for gid in gids[n_test : n_test + n_val]:
            val_all.extend(by_group[gid])
        for gid in gids[n_test + n_val :]:
            train_all.extend(by_group[gid])

    # Curriculum ordering for 2x5090 SFT: shorter contexts first
    train_5090 = sorted(train_all, key=lambda r: r["approx_input_tokens"])
    train_t4 = [r for r in train_all if r["approx_input_tokens"] <= args.t4_max_tokens]
    rng.shuffle(train_t4)
    train_grpo = [r for r in train_all if r["approx_input_tokens"] <= args.grpo_max_tokens]
    rng.shuffle(train_grpo)

    split_files = {
        "train_t4.jsonl": train_t4,
        "train_5090.jsonl": train_5090,
        "train_grpo.jsonl": train_grpo,
        "val.jsonl": val_all,
        "test.jsonl": test_all,
    }
    for fname, recs in split_files.items():
        _write_jsonl(args.out_dir / fname, recs)

    manifest = {
        "seed": args.seed,
        "total_valid": len(valid_records),
        "total_groups": len(by_group),
        "rejected_contract": rejected,
        "leaked_dropped": leaked_dropped,
        "splits": {k.replace(".jsonl", ""): len(v) for k, v in split_files.items()},
        "modality_distribution": dict(Counter(r["modality"] for r in valid_records)),
        "state_distribution": dict(Counter(_record_state(r) for r in valid_records)),
        "bucket_distribution": dict(Counter(r["length_bucket"] for r in valid_records)),
        "sha256": {fname: _file_sha256(args.out_dir / fname) for fname in split_files},
        "frozen_test_ids": sorted(r["id"] for r in test_all),
        "test_state_distribution": dict(Counter(_record_state(r) for r in test_all)),
    }
    (args.out_dir / "splits_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "frozen_test_ids"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
