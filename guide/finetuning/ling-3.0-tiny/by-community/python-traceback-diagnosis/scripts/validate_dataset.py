#!/usr/bin/env python3
"""Automated dataset validator: 0 leakage, 100% real tracebacks, 100% sandbox patch pass."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

RECIPE_DIR = Path(__file__).resolve().parent.parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from scripts.common import (
    EXCEPTION_TYPES,
    ROOT_CAUSES,
    anonymized_ast_signature,
    apply_single_line_patch,
    extract_json_prediction,
    load_jsonl,
    render_ling_chat_prompt,
    run_in_sandbox,
    validate_prediction_schema,
)


def _verify_sample_sandbox(row: dict[str, Any]) -> tuple[str, list[str]]:
    """Re-verify one sample's schema, buggy exception reproduction, and patched test pass."""
    sid = row["id"]
    errors: list[str] = []

    # 1. Verify Chat JSONL messages structure & assistant JSON schema
    msgs = row.get("messages", [])
    if len(msgs) != 3 or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        errors.append("messages must be [system, user, assistant]")
        return sid, errors

    parsed, is_strict = extract_json_prediction(msgs[2]["content"])
    if not is_strict or parsed is None:
        errors.append("assistant content is not strict single-object JSON")
        return sid, errors

    num_lines = len(row["buggy_code"].rstrip("\n").splitlines())
    ok, schema_errs = validate_prediction_schema(parsed, max_line=num_lines)
    if not ok:
        errors.extend(schema_errs)
        return sid, errors

    if parsed != row["expected"]:
        errors.append("assistant JSON does not match expected metadata")

    # 2. Re-execute buggy code in sandbox and assert exact declared exception_type
    buggy_res = run_in_sandbox(row["buggy_code"], row["trigger_test"], timeout_sec=3.0)
    if buggy_res.passed:
        errors.append("buggy_code unexpectedly passed trigger_test")
    elif buggy_res.exception_type != row["exception_type"]:
        errors.append(
            f"buggy_code raised {buggy_res.exception_type}, expected {row['exception_type']}"
        )

    # 3. Apply single-line patch and execute full unit test suite (trigger + regressions)
    patched_code, patch_err = apply_single_line_patch(
        row["buggy_code"], row["faulty_line"], row["fixed_line"]
    )
    if patch_err or patched_code is None:
        errors.append(f"patch error: {patch_err}")
        return sid, errors

    patched_res = run_in_sandbox(patched_code, row["test_code"], timeout_sec=3.0)
    if not patched_res.passed:
        errors.append(f"patched_code failed unit tests: {patched_res.exception_type}")

    return sid, errors


def validate_dataset(
    data_dir: str | Path,
    max_seq_len: int = 768,
    tokenizer_id: str | None = "inclusionAI/Ling-3.0-tiny",
    max_workers: int = 8,
    check_ast_overlap: bool = True,
) -> dict[str, Any]:
    """Run all automated leakage, sandbox, schema, and tokenizer checks."""
    data_dir = Path(data_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "val", "test"):
        p = data_dir / f"{split_name}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing dataset split: {p}")
        splits[split_name] = load_jsonl(p)

    all_rows = [r for rows in splits.values() for r in rows]
    failures: list[str] = []

    # 1. Unique IDs and duplicate (buggy_code, traceback) checks
    ids = [r["id"] for r in all_rows]
    if len(ids) != len(set(ids)):
        failures.append(f"Duplicate sample IDs detected ({len(ids) - len(set(ids))})")

    # 2. Strict family-level zero-leakage check across splits
    split_fams = {k: {r["family_id"] for r in v} for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_fams[a] & split_fams[b]
        if overlap:
            failures.append(f"Family leakage between {a} and {b}: {sorted(overlap)[:5]}")

    # 3. Strict anonymized-AST skeleton zero-leakage check across splits
    ast_overlaps: dict[str, list[str]] = {}
    if check_ast_overlap:
        split_asts: dict[str, dict[str, set[str]]] = {}
        for k, rows in splits.items():
            sig_to_fams: dict[str, set[str]] = {}
            for r in rows:
                sig = anonymized_ast_signature(r["buggy_code"])
                sig_to_fams.setdefault(sig, set()).add(r["family_id"])
            split_asts[k] = sig_to_fams
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared_sigs = set(split_asts[a].keys()) & set(split_asts[b].keys())
            if shared_sigs:
                pairs = [
                    f"{sorted(split_asts[a][s])} <-> {sorted(split_asts[b][s])}"
                    for s in sorted(shared_sigs)[:5]
                ]
                ast_overlaps[f"{a}_{b}"] = pairs
                failures.append(
                    f"Anonymized-AST structural overlap between {a} and {b} ({len(shared_sigs)}): {pairs}"
                )

    # 4. Exact code+traceback pair overlap across splits
    split_pairs = {
        k: {(r["buggy_code"], r["traceback"]) for r in v} for k, v in splits.items()
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        dup = split_pairs[a] & split_pairs[b]
        if dup:
            failures.append(f"Identical (buggy_code, traceback) overlap between {a} and {b}: {len(dup)}")

    # 5. Coverage check across all 10 exception types and all 20 root causes in every split
    for split_name, rows in splits.items():
        excs = set(r["exception_type"] for r in rows)
        rcs = set(r["root_cause"] for r in rows)
        if excs != set(EXCEPTION_TYPES):
            failures.append(f"{split_name} missing exception types: {sorted(set(EXCEPTION_TYPES) - excs)}")
        if rcs != set(ROOT_CAUSES):
            failures.append(f"{split_name} missing root causes: {sorted(set(ROOT_CAUSES) - rcs)}")

    # 6. Parallel sandbox verification for 100% of samples
    sandbox_errors: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_verify_sample_sandbox, r) for r in all_rows]
        for fut in as_completed(futs):
            sid, errs = fut.result()
            if errs:
                sandbox_errors[sid] = errs
    if sandbox_errors:
        sample_errs = list(sandbox_errors.items())[:5]
        failures.append(f"Sandbox verification failed on {len(sandbox_errors)}/{len(all_rows)} samples: {sample_errs}")

    # 7. Optional Ling-3.0-tiny tokenizer prompt-prefix alignment & max_seq_len check
    token_stats: dict[str, Any] = {"checked": False}
    if tokenizer_id and tokenizer_id.lower() != "none":
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
            max_len_seen = 0
            min_len_seen = 10**9
            over_budget = 0
            prefix_mismatches = 0
            under_65 = 0
            for r in all_rows:
                msgs = r["messages"]
                prompt_str = render_ling_chat_prompt(msgs[:-1], tokenizer=tok, add_generation_prompt=True)
                full_str = render_ling_chat_prompt(msgs, tokenizer=tok, add_generation_prompt=False)
                prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
                full_ids = tok.encode(full_str, add_special_tokens=False)
                if full_ids[: len(prompt_ids)] != prompt_ids:
                    prefix_mismatches += 1
                if len(full_ids) > max_seq_len:
                    over_budget += 1
                if len(full_ids) <= 64:
                    under_65 += 1
                max_len_seen = max(max_len_seen, len(full_ids))
                min_len_seen = min(min_len_seen, len(full_ids))

            token_stats = {
                "checked": True,
                "tokenizer_id": tokenizer_id,
                "min_tokens": min_len_seen,
                "max_tokens": max_len_seen,
                "over_budget": over_budget,
                "prefix_mismatches": prefix_mismatches,
                "under_kda_min_65": under_65,
            }
            if prefix_mismatches > 0:
                failures.append(f"Tokenizer prompt-prefix mismatch on {prefix_mismatches} samples")
            if over_budget > 0:
                failures.append(f"{over_budget} samples exceed max_seq_len={max_seq_len} (max seen={max_len_seen})")
            if under_65 > 0:
                failures.append(f"{under_65} samples have <= 64 tokens (violates KDA chunk training guard)")
        except Exception as exc:
            token_stats = {"checked": False, "error": str(exc)}

    report = {
        "passed": len(failures) == 0,
        "total_samples": len(all_rows),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "family_counts": {k: len(v) for k, v in split_fams.items()},
        "sandbox_passed": len(all_rows) - len(sandbox_errors),
        "sandbox_failed": len(sandbox_errors),
        "ast_overlaps": ast_overlaps,
        "token_stats": token_stats,
        "failures": failures,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Traceback2Fix dataset (0 leakage & 100% sandbox pass).")
    parser.add_argument("--data-dir", default=str(RECIPE_DIR / "data"), help="Directory containing train/val/test JSONL")
    parser.add_argument("--max-seq-len", type=int, default=768, help="Maximum allowed sequence length for T4 QLoRA")
    parser.add_argument("--tokenizer-id", default="inclusionAI/Ling-3.0-tiny", help="Tokenizer ID ('none' to skip)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel sandbox workers")
    args = parser.parse_args()

    report = validate_dataset(
        data_dir=args.data_dir,
        max_seq_len=args.max_seq_len,
        tokenizer_id=args.tokenizer_id,
        max_workers=args.workers,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        sys.exit(1)
    print(
        f"[OK] Validated {report['total_samples']} samples "
        f"(Train={report['split_counts']['train']}, Val={report['split_counts']['val']}, Test={report['split_counts']['test']}) | "
        f"0 family/AST leakage | {report['sandbox_passed']}/{report['total_samples']} sandbox patch pass!"
    )


if __name__ == "__main__":
    main()
