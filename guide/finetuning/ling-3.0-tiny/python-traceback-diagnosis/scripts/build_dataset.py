#!/usr/bin/env python3
"""Build ~950 leakage-free Chat JSONL samples with real subprocess sandbox tracebacks.

Programmatically mutates 160 distinct Python program families across 10 exception types
and 20 fine-grained root causes, applies AST-safe identifier renaming and line-offset
context perturbations, executes every mutated snippet in an isolated subprocess sandbox
to capture authentic Python tracebacks, and verifies 100% patch pass rate before saving
strictly family-disjoint Train (700) / Val (100) / Test (150) JSONL splits.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import tokenize
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure package-relative imports work whether invoked from recipe root or scripts/
RECIPE_DIR = Path(__file__).resolve().parent.parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from scripts.common import (
    EXCEPTION_TO_ROOT_CAUSES,
    EXCEPTION_TYPES,
    ROOT_CAUSES,
    anonymized_ast_signature,
    apply_single_line_patch,
    build_expected_json,
    build_messages,
    render_ling_chat_prompt,
    run_in_sandbox,
    save_jsonl,
)
from scripts.families_key_index import KEY_INDEX_FAMILIES
from scripts.families_rec_assert import REC_ASSERT_FAMILIES
from scripts.families_type_val_attr import TYPE_VAL_ATTR_FAMILIES
from scripts.families_zero_unbound_name import ZERO_UNBOUND_NAME_FAMILIES
from scripts.family_schema import FamilySpec

ALL_FAMILIES: list[FamilySpec] = (
    KEY_INDEX_FAMILIES
    + TYPE_VAL_ATTR_FAMILIES
    + ZERO_UNBOUND_NAME_FAMILIES
    + REC_ASSERT_FAMILIES
)

# Realistic non-functional header/context prefixes to vary 1-based faulty_line genuinely
HEADER_CONTEXTS: tuple[str, ...] = (
    "",
    "# Runtime service helper\n",
    "\"\"\"Domain helper module.\"\"\"\n\n",
    "# Auto-checked utility\nMODULE_VERSION = '1.0'\n\n",
    "\"\"\"Core business logic.\"\"\"\n\nDEFAULT_ENCODING = 'utf-8'\nSTRICT_MODE = True\n\n",
    "# Telemetry utility\n# Maintainer: platform-eng\nSERVICE_TAG = 'core'\n\n",
    "\"\"\"Data processing helpers.\"\"\"\n\nMAX_ITEMS = 1000\nENABLE_AUDIT = False\nTRACE_PREFIX = 'svc'\n\n",
)


def rename_python_identifiers(code: str, rename_map: dict[str, str]) -> str:
    """Safely rename Python identifiers using tokenize (never touches strings/comments/.attrs)."""
    if not rename_map:
        return code
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    out_tokens: list[tokenize.TokenInfo] = []
    prev_non_ws_str = ""
    for tok in tokens:
        if (
            tok.type == tokenize.NAME
            and tok.string in rename_map
            and prev_non_ws_str != "."
        ):
            tok = tokenize.TokenInfo(tok.type, rename_map[tok.string], tok.start, tok.end, tok.line)
        out_tokens.append(tok)
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT):
            prev_non_ws_str = tok.string
    # Reconstruct preserving exact whitespace/indentation using line+col offsets
    lines = code.splitlines(keepends=True)
    edits_by_line: dict[int, list[tuple[int, int, str]]] = {}
    for orig, new in zip(tokens, out_tokens):
        if orig.string != new.string:
            lineno = orig.start[0] - 1
            edits_by_line.setdefault(lineno, []).append((orig.start[1], orig.end[1], new.string))
    for lineno, edits in edits_by_line.items():
        line = lines[lineno]
        for start_col, end_col, repl in sorted(edits, reverse=True):
            line = line[:start_col] + repl + line[end_col:]
        lines[lineno] = line
    return "".join(lines)


def rewrite_explanation(explanation: str, rename_map: dict[str, str]) -> str:
    """Update code identifier mentions in explanation without corrupting English prose."""
    if not rename_map:
        return explanation

    ordered_keys = sorted(rename_map.keys(), key=len, reverse=True)

    def _replace_all(segment: str) -> str:
        res = segment
        for old_name in ordered_keys:
            res = re.sub(rf"\b{re.escape(old_name)}\b", rename_map[old_name], res)
        return res

    def _replace_code_context(segment: str) -> str:
        res = segment
        for old_name in ordered_keys:
            new_name = rename_map[old_name]
            if "_" in old_name:
                # Snake_case identifiers are unambiguously code symbols
                res = re.sub(rf"\b{re.escape(old_name)}\b", new_name, res)
            else:
                # Plain words: only rename when adjacent to code punctuation (calls, subscripts, attrs, ops)
                pat = rf"(?:(?<=[(\[.,=<>!+\-*/:])\b{re.escape(old_name)}\b|\b{re.escape(old_name)}\b(?=[(\[.)\]=<>!+\-*/:]))"
                res = re.sub(pat, new_name, res)
        return res

    # Always rename inside `...` backtick spans; only rename code-context tokens outside
    parts = re.split(r"(`[^`]+`)", explanation)
    rebuilt = [
        _replace_all(p) if (p.startswith("`") and p.endswith("`")) else _replace_code_context(p)
        for p in parts
    ]
    return "".join(rebuilt)


def variants_for_family(spec: FamilySpec) -> int:
    """Target variant count per family to achieve exact 700 Train / 100 Val / 150 Test = 950."""
    if spec.split == "train":
        return 7
    if spec.split == "val":
        return 5
    # Test split: 2 families per root cause -> 8 for 1st root cause, 7 for 2nd root cause
    # Every exception type has 8 + 7 = 15 test samples (10 * 15 = 150 total)
    pair = EXCEPTION_TO_ROOT_CAUSES[spec.exception_type]
    is_second_rc = spec.root_cause == pair[1]
    is_second_test_family = spec.family_id.endswith("_08")
    if is_second_rc and is_second_test_family:
        return 3
    return 4


def _build_single_sample(task: dict[str, Any]) -> dict[str, Any]:
    """Execute buggy & patched code in isolated subprocess sandbox and construct sample dict."""
    spec: FamilySpec = task["spec"]
    var_idx: int = task["var_idx"]
    rename_map: dict[str, str] = task["rename_map"]
    header: str = task["header"]
    trigger_test: str = task["trigger_test"]
    sample_id: str = task["sample_id"]

    # 1. Verify single-line mutation target exists uniquely in clean_code
    clean_lines_base = spec.clean_code.rstrip("\n").splitlines()
    matches = [i for i, ln in enumerate(clean_lines_base) if ln == spec.fixed_line]
    if len(matches) != 1:
        raise ValueError(
            f"[{spec.family_id}] fixed_line must match exactly 1 line in clean_code, found {len(matches)}: {spec.fixed_line!r}"
        )
    target_idx = matches[0]
    buggy_lines_base = list(clean_lines_base)
    buggy_lines_base[target_idx] = spec.buggy_line

    raw_clean = "\n".join(clean_lines_base) + "\n"
    raw_buggy = "\n".join(buggy_lines_base) + "\n"

    # 2. Apply identifier renaming & header offset consistently across clean, buggy, and tests
    clean_body = rename_python_identifiers(raw_clean, rename_map)
    buggy_body = rename_python_identifiers(raw_buggy, rename_map)
    trigger_renamed = rename_python_identifiers(trigger_test, rename_map)
    regression_renamed = rename_python_identifiers(spec.regression_tests, rename_map)
    explanation = rewrite_explanation(spec.explanation, rename_map)

    clean_code = header + clean_body
    buggy_code = header + buggy_body

    # Compute exact 1-based faulty_line and fixed_line after perturbations
    c_lines = clean_code.rstrip("\n").splitlines()
    b_lines = buggy_code.rstrip("\n").splitlines()
    diff_indices = [i for i, (cl, bl) in enumerate(zip(c_lines, b_lines), start=1) if cl != bl]
    if len(c_lines) != len(b_lines) or len(diff_indices) != 1:
        raise ValueError(
            f"[{sample_id}] Mutation must alter exactly 1 line, got diffs={diff_indices}"
        )
    faulty_line = diff_indices[0]
    fixed_line = c_lines[faulty_line - 1]

    full_test_code = trigger_renamed.rstrip("\n") + "\n" + regression_renamed.rstrip("\n") + "\n"

    # 3. Run buggy code in isolated subprocess sandbox to capture REAL Python traceback
    buggy_res = run_in_sandbox(buggy_code, trigger_renamed, timeout_sec=3.0)
    if buggy_res.passed:
        raise RuntimeError(
            f"[{sample_id}] Buggy code unexpectedly passed trigger test!\nCode:\n{buggy_code}\nTest:\n{trigger_renamed}"
        )
    if buggy_res.exception_type != spec.exception_type:
        raise RuntimeError(
            f"[{sample_id}] Expected {spec.exception_type}, got {buggy_res.exception_type}\nTraceback:\n{buggy_res.traceback_text}"
        )

    # Keep traceback concise if excessively long (while preserving real frames & final error line)
    tb_lines = buggy_res.traceback_text.splitlines()
    if len(tb_lines) > 20:
        tb_lines = tb_lines[:8] + ["  ..."] + tb_lines[-10:]
    traceback_text = "\n".join(tb_lines)

    # 4. Patch buggy code with (faulty_line, fixed_line) and verify 100% sandbox unit test pass
    patched_code, patch_err = apply_single_line_patch(buggy_code, faulty_line, fixed_line)
    if patch_err or patched_code is None:
        raise RuntimeError(f"[{sample_id}] Patch failed syntax check: {patch_err}")
    patched_res = run_in_sandbox(patched_code, full_test_code, timeout_sec=3.0)
    if not patched_res.passed:
        raise RuntimeError(
            f"[{sample_id}] Patched code failed unit tests!\nTraceback:\n{patched_res.traceback_text}\nCode:\n{patched_code}\nTest:\n{full_test_code}"
        )

    expected = build_expected_json(
        exception_type=spec.exception_type,
        root_cause=spec.root_cause,
        faulty_line=faulty_line,
        fixed_line=fixed_line,
        explanation=explanation,
    )
    messages = build_messages(buggy_code, traceback_text, expected)

    return {
        "id": sample_id,
        "family_id": spec.family_id,
        "variant_index": var_idx,
        "split": spec.split,
        "exception_type": spec.exception_type,
        "root_cause": spec.root_cause,
        "faulty_line": faulty_line,
        "fixed_line": fixed_line,
        "buggy_code": buggy_code,
        "traceback": traceback_text,
        "trigger_test": trigger_renamed,
        "test_code": full_test_code,
        "expected": expected,
        "messages": messages,
    }


def build_all_samples(seed: int = 42, max_workers: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Generate and sandbox-verify all Train / Val / Test samples deterministically."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    for spec in ALL_FAMILIES:
        n_vars = variants_for_family(spec)
        rename_pool: list[dict[str, str]] = [{}] + list(spec.renames)
        # Build deterministic distinct combinations of (rename_map, header, trigger_test)
        for v in range(n_vars):
            rename_map = rename_pool[v % len(rename_pool)]
            # Vary header context so every variant has distinct line numbering & code hash
            header = HEADER_CONTEXTS[(v + (hash(spec.family_id) & 0xFF)) % len(HEADER_CONTEXTS)]
            # Ensure even when header wraps, distinct (rename_map, header, trigger) combo
            header = HEADER_CONTEXTS[v % len(HEADER_CONTEXTS)]
            trigger_test = spec.trigger_tests[v % len(spec.trigger_tests)]
            sample_id = f"{spec.split}_{spec.family_id}_v{v + 1:02d}"
            tasks.append(
                {
                    "spec": spec,
                    "var_idx": v,
                    "rename_map": rename_map,
                    "header": header,
                    "trigger_test": trigger_test,
                    "sample_id": sample_id,
                }
            )

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_build_single_sample, t): t["sample_id"] for t in tasks}
        for fut in as_completed(future_map):
            results.append(fut.result())

    # Sort deterministically by id, then shuffle each split deterministically
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in sorted(results, key=lambda r: r["id"]):
        by_split[row["split"]].append(row)

    for split_name in ("train", "val", "test"):
        rng.shuffle(by_split[split_name])

    return by_split


def compute_stats(
    by_split: dict[str, list[dict[str, Any]]],
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Compute comprehensive dataset distribution, leakage, and token-length statistics."""
    stats: dict[str, Any] = {
        "total_samples": sum(len(v) for v in by_split.values()),
        "total_families": len(ALL_FAMILIES),
        "splits": {},
        "leakage_check": {},
    }
    split_families: dict[str, set[str]] = {}
    split_asts: dict[str, set[str]] = {}

    for split_name, rows in by_split.items():
        fams = {r["family_id"] for r in rows}
        asts = {anonymized_ast_signature(r["buggy_code"]) for r in rows}
        split_families[split_name] = fams
        split_asts[split_name] = asts
        exc_counts = dict(sorted(Counter(r["exception_type"] for r in rows).items()))
        rc_counts = dict(sorted(Counter(r["root_cause"] for r in rows).items()))
        line_min = min(r["faulty_line"] for r in rows)
        line_max = max(r["faulty_line"] for r in rows)

        tok_info: dict[str, Any] = {}
        if tokenizer is not None:
            lengths = []
            for r in rows:
                full_str = render_ling_chat_prompt(r["messages"], tokenizer=tokenizer, add_generation_prompt=False)
                lengths.append(len(tokenizer.encode(full_str, add_special_tokens=False)))
            lengths.sort()
            tok_info = {
                "min_tokens": lengths[0],
                "median_tokens": lengths[len(lengths) // 2],
                "p95_tokens": lengths[int(len(lengths) * 0.95)],
                "max_tokens": lengths[-1],
            }

        stats["splits"][split_name] = {
            "num_samples": len(rows),
            "num_families": len(fams),
            "faulty_line_range": [line_min, line_max],
            "exception_counts": exc_counts,
            "root_cause_counts": rc_counts,
            "token_lengths": tok_info,
        }

    stats["leakage_check"] = {
        "train_val_family_overlap": len(split_families["train"] & split_families["val"]),
        "train_test_family_overlap": len(split_families["train"] & split_families["test"]),
        "val_test_family_overlap": len(split_families["val"] & split_families["test"]),
        "train_val_ast_overlap": len(split_asts["train"] & split_asts["val"]),
        "train_test_ast_overlap": len(split_asts["train"] & split_asts["test"]),
        "val_test_ast_overlap": len(split_asts["val"] & split_asts["test"]),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Traceback2Fix Chat JSONL dataset with real sandbox tracebacks.")
    parser.add_argument("--out-dir", default=str(RECIPE_DIR / "data"), help="Output directory for JSONL splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split shuffling")
    parser.add_argument("--workers", type=int, default=8, help="Parallel sandbox workers")
    parser.add_argument(
        "--tokenizer-id",
        default="inclusionAI/Ling-3.0-tiny",
        help="Optional HF tokenizer ID for token length stats (pass 'none' to skip)",
    )
    args = parser.parse_args()

    print(f"[Build] Loaded {len(ALL_FAMILIES)} distinct families across {len(EXCEPTION_TYPES)} exceptions / {len(ROOT_CAUSES)} root causes.")
    by_split = build_all_samples(seed=args.seed, max_workers=args.workers)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        save_jsonl(out_dir / f"{split_name}.jsonl", by_split[split_name])
        print(f"[Build] Saved {split_name}.jsonl: {len(by_split[split_name])} samples")

    tokenizer = None
    if args.tokenizer_id and args.tokenizer_id.lower() != "none":
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id, trust_remote_code=True)
            print(f"[Build] Loaded tokenizer {args.tokenizer_id} for token budget audit.")
        except Exception as exc:
            print(f"[Build] Skipping HF tokenizer stats ({exc})")

    stats = compute_stats(by_split, tokenizer=tokenizer)
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Build] Saved stats to {stats_path}")
    print(f"[Build] Leakage summary: {json.dumps(stats['leakage_check'])}")


if __name__ == "__main__":
    main()
