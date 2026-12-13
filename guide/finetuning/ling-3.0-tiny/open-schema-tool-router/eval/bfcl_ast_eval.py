#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bfcl_ast_eval.py - Official BFCL v3 Dataset Loader & Deterministic Local AST Evaluator.

Downloads & caches the 5 official UC Berkeley BFCL v3 single-turn AST categories
(Apache 2.0) from Hugging Face (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`),
standardizes schemas via `schema_utils`, evaluates predictions with BFCL-aligned AST
rules, and produces an Error-Driven diagnostic report.
"""

from __future__ import annotations

import collections
import json
import math
import os
import random
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from schema_utils import normalize_tool_to_openai, parse_ling3_tool_calls

BFCL_REPO_PATH = "datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
BFCL_HF_ENDPOINTS = [
    os.environ.get("HF_ENDPOINT", "").rstrip("/"),
    "https://huggingface.co",
    "https://hf-mirror.com",
]

BFCL_CATEGORIES = [
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
]

# Matches BFCL official string standardization (lowercase, strip punctuation/whitespace)
_PUNCT_RE = re.compile(r"[\s,\.\-_/\'\"`]+")


def _standardize_str(s: str) -> str:
    return _PUNCT_RE.sub("", s.strip().lower())


def _download_with_mirror_fallback(rel_path: str, timeout: int = 20) -> bytes:
    last_err: Optional[Exception] = None
    seen = set()
    for base in BFCL_HF_ENDPOINTS:
        if not base or base in seen:
            continue
        seen.add(base)
        url = f"{base}/{BFCL_REPO_PATH}/{rel_path}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to download {rel_path} from all HF endpoints: {last_err}")


def download_bfcl_v3(cache_dir: str | Path) -> Path:
    """Download and cache the 5 official BFCL v3 single-turn AST files + possible_answer."""
    cache_path = Path(cache_dir)
    ans_dir = cache_path / "possible_answer"
    ans_dir.mkdir(parents=True, exist_ok=True)

    for cat in BFCL_CATEGORIES:
        q_rel = f"BFCL_v3_{cat}.json"
        q_local = cache_path / q_rel
        if not q_local.exists():
            q_local.write_bytes(_download_with_mirror_fallback(q_rel))

        if cat != "irrelevance":
            a_rel = f"possible_answer/BFCL_v3_{cat}.json"
            a_local = cache_path / a_rel
            if not a_local.exists():
                a_local.write_bytes(_download_with_mirror_fallback(a_rel))

    return cache_path


def load_bfcl_v3_cases(
    cache_dir: str | Path,
    categories: Optional[List[str]] = None,
    per_category: int = 0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Load BFCL v3 test cases paired with ground_truth possible_answer and normalized OpenAI schemas.
    per_category=0 loads the full suite (1,240 cases across 5 categories).
    """
    cache_path = download_bfcl_v3(cache_dir)
    cats = categories or BFCL_CATEGORIES
    rng = random.Random(seed)
    all_cases: List[Dict[str, Any]] = []

    for cat in cats:
        q_path = cache_path / f"BFCL_v3_{cat}.json"
        q_rows = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        ans_by_id: Dict[str, Any] = {}
        if cat != "irrelevance":
            a_path = cache_path / "possible_answer" / f"BFCL_v3_{cat}.json"
            for l in a_path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    row = json.loads(l)
                    ans_by_id[row["id"]] = row["ground_truth"]

        cat_cases = []
        for row in q_rows:
            cid = row["id"]
            # BFCL question format is [[{"role": "user", "content": "..."}]]
            q_turns = row["question"][0] if isinstance(row["question"][0], list) else row["question"]
            raw_funcs = row.get("function", [])
            norm_tools = [normalize_tool_to_openai(f) for f in raw_funcs]
            cat_cases.append(
                {
                    "id": cid,
                    "category": cat,
                    "messages": q_turns,
                    "tools": norm_tools,
                    "raw_functions": raw_funcs,
                    "ground_truth": ans_by_id.get(cid, []),
                }
            )

        if per_category > 0 and per_category < len(cat_cases):
            cat_cases = rng.sample(cat_cases, per_category)
            cat_cases.sort(key=lambda x: x["id"])

        all_cases.extend(cat_cases)

    return all_cases


def _type_matches(val: Any, expected_type: Optional[str]) -> bool:
    if not expected_type or expected_type == "any":
        return True
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def _value_matches_single_gold(pred_val: Any, gold_val: Any) -> bool:
    """Compare one predicted argument value against one allowed gold value (BFCL AST semantics)."""
    if isinstance(gold_val, bool) or isinstance(pred_val, bool):
        return isinstance(pred_val, bool) and isinstance(gold_val, bool) and (pred_val is gold_val)
    if isinstance(gold_val, (int, float)) and isinstance(pred_val, (int, float)):
        if not (math.isfinite(pred_val) and math.isfinite(gold_val)):
            return False
        if isinstance(gold_val, int) and isinstance(pred_val, int):
            return pred_val == gold_val
        return math.isclose(float(pred_val), float(gold_val), rel_tol=1e-4, abs_tol=1e-4)
    if isinstance(gold_val, str) and isinstance(pred_val, str):
        return _standardize_str(pred_val) == _standardize_str(gold_val)
    if isinstance(gold_val, list) and isinstance(pred_val, list):
        if len(pred_val) != len(gold_val):
            return False
        return all(_value_matches_single_gold(p, g) for p, g in zip(pred_val, gold_val))
    if isinstance(gold_val, dict) and isinstance(pred_val, dict):
        # Official BFCL nested-dict semantics: each gold_val[k] is a list of allowed values
        # (with "" indicating optional key), while also supporting plain exact dicts.
        for k, g_allowed in gold_val.items():
            if isinstance(g_allowed, list):
                opt = "" in g_allowed
                if k not in pred_val:
                    if opt:
                        continue
                    return False
                pv = pred_val[k]
                if pv is None and (None in g_allowed or opt):
                    continue
                if opt and pv == "":
                    continue
                # Support both BFCL allowed-list semantics and direct list equality
                if isinstance(pv, list) and len(pv) == len(g_allowed) and all(
                    _value_matches_single_gold(p_i, g_i) for p_i, g_i in zip(pv, g_allowed)
                ):
                    continue
                if not any(_value_matches_single_gold(pv, av) for av in g_allowed if av != ""):
                    return False
            else:
                if k not in pred_val:
                    return False
                if not _value_matches_single_gold(pred_val[k], g_allowed):
                    return False
        for k in pred_val:
            if k not in gold_val:
                return False
        return True
    return False


def _check_single_call_against_gold(
    pred_call: Dict[str, Any],
    gold_entry: Dict[str, Dict[str, List[Any]]],
    tool_schema_by_name: Dict[str, Dict[str, Any]],
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Check one predicted call `{"name": fn, "arguments": {...}}` against one BFCL gold entry
    `{fn_name: {param_name: [allowed_val_1, allowed_val_2, ...]}}`.
    Returns (passed, error_code, detail).
    """
    gold_fn_name, gold_params = next(iter(gold_entry.items()))
    pred_fn_name = str(pred_call.get("name", "")).strip()

    if pred_fn_name != gold_fn_name:
        return False, "WRONG_TOOL_NAME", f"expected={gold_fn_name}, got={pred_fn_name}"

    pred_args = pred_call.get("arguments")
    if not isinstance(pred_args, dict):
        return False, "FORMAT_PARSE_ERROR", "arguments is not a dict"

    schema_fn = (tool_schema_by_name.get(gold_fn_name) or {}).get("function", {})
    schema_params = (schema_fn.get("parameters") or {}).get("properties") or {}
    schema_required = set((schema_fn.get("parameters") or {}).get("required") or [])

    # 1. Undeclared or extra unrequested parameters check
    for k, v in pred_args.items():
        if k not in schema_params and k not in gold_params:
            return False, "UNDECLARED_PARAM", f"unexpected param '{k}' for {gold_fn_name}"
        if k not in gold_params:
            # Allow extra schema-declared optional param ONLY if explicitly matching its schema default
            s_def = schema_params.get(k, {})
            if "default" in s_def and _value_matches_single_gold(v, s_def["default"]):
                continue
            return False, "UNDECLARED_PARAM", f"extra unrequested param '{k}={v!r}' for {gold_fn_name}"

    # 2. Check every gold parameter
    for param_name, allowed_values in gold_params.items():
        if not isinstance(allowed_values, list):
            allowed_values = [allowed_values]
        optional_allowed = "" in allowed_values

        if param_name not in pred_args:
            if optional_allowed:
                continue
            return False, "MISSING_REQUIRED_PARAM", f"missing '{param_name}' in {gold_fn_name}"

        pval = pred_args[param_name]
        non_empty_allowed = [av for av in allowed_values if av != ""]

        # 1. Explicit null/empty allowed by BFCL gold (e.g. default=None -> ["", None])
        if pval is None and (None in allowed_values or optional_allowed):
            continue
        if optional_allowed and pval == "":
            continue

        # 2. Direct match against BFCL gold allowed values (handles BFCL annotations where
        #    gold explicitly allows a symbolic string like "data['sales']" for an array param)
        if any(_value_matches_single_gold(pval, av) for av in non_empty_allowed):
            continue

        # 3. Schema type check (strictly enforce integer/boolean/array/object/etc.)
        expected_type = (schema_params.get(param_name) or {}).get("type")
        # Handle BFCL's own schema-vs-gold discrepancy (e.g. schema=string, gold=[True])
        if (
            expected_type == "string"
            and isinstance(pval, str)
            and pval.strip().lower() in ("true", "false")
            and any(isinstance(av, bool) and (pval.strip().lower() == str(av).lower()) for av in non_empty_allowed)
        ):
            continue
        if expected_type and not _type_matches(pval, expected_type):
            return (
                False,
                "PARAM_TYPE_MISMATCH",
                f"param '{param_name}' expected {expected_type}, got {type(pval).__name__} ({pval!r})",
            )

        return (
            False,
            "PARAM_VALUE_MISMATCH",
            f"param '{param_name}' got {pval!r}, allowed={allowed_values!r}",
        )

    # 3. Also guard against any missing schema-required key not already caught
    for req_k in schema_required:
        if req_k not in pred_args and req_k not in gold_params:
            return False, "MISSING_REQUIRED_PARAM", f"missing schema required '{req_k}'"

    return True, None, None


def evaluate_single_case(
    case: Dict[str, Any],
    raw_output: str,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """Evaluate a single BFCL case and return structured pass/fail + root-cause error code."""
    cat = case["category"]
    tools = case["tools"]
    parsed = parse_ling3_tool_calls(raw_output, tools=tools, enable_thinking=enable_thinking)

    if parsed["is_thought_truncated"]:
        return {
            "id": case["id"],
            "category": cat,
            "passed": False,
            "format_valid": False,
            "error_code": "THINK_TRUNCATED",
            "error_detail": "Unclosed <think> tag before generation finished",
            "parsed_calls": [],
            "think_chars": parsed["think_chars"],
        }

    # Irrelevance category: must emit 0 tool calls and have no malformed tool_call tag
    if cat == "irrelevance":
        if parsed["has_tool_call_tag"] or len(parsed["calls"]) > 0:
            return {
                "id": case["id"],
                "category": cat,
                "passed": False,
                "format_valid": parsed["format_valid"],
                "error_code": "IRRELEVANCE_FALSE_POSITIVE",
                "error_detail": f"Emitted {len(parsed['calls'])} tool call(s) on irrelevance query",
                "parsed_calls": parsed["calls"],
                "think_chars": parsed["think_chars"],
            }
        if not parsed["post_think_text"].strip():
            return {
                "id": case["id"],
                "category": cat,
                "passed": False,
                "format_valid": False,
                "error_code": "EMPTY_RESPONSE",
                "error_detail": "Empty response on irrelevance query",
                "parsed_calls": [],
                "think_chars": parsed["think_chars"],
            }
        return {
            "id": case["id"],
            "category": cat,
            "passed": True,
            "format_valid": True,
            "error_code": None,
            "error_detail": None,
            "parsed_calls": [],
            "think_chars": parsed["think_chars"],
        }

    # Positive categories: simple / multiple / parallel / parallel_multiple
    if cat == "relevance":
        # BFCL live_relevance: success iff at least one well-formed function call is produced
        ok = bool(parsed["format_valid"] and parsed["calls"])
        return {
            "id": case["id"],
            "category": cat,
            "passed": ok,
            "format_valid": parsed["format_valid"],
            "error_code": None if ok else "MISSING_CALL_ON_POSITIVE",
            "error_detail": None if ok else "No function call on relevance query",
            "parsed_calls": parsed["calls"],
            "think_chars": parsed["think_chars"],
        }
    if not parsed["format_valid"]:
        return {
            "id": case["id"],
            "category": cat,
            "passed": False,
            "format_valid": False,
            "error_code": "FORMAT_PARSE_ERROR",
            "error_detail": parsed["parse_error"],
            "parsed_calls": [],
            "think_chars": parsed["think_chars"],
        }

    pred_calls = parsed["calls"]
    gold_entries = case["ground_truth"]
    if len(pred_calls) == 0:
        return {
            "id": case["id"],
            "category": cat,
            "passed": False,
            "format_valid": True,
            "error_code": "MISSING_CALL_ON_POSITIVE",
            "error_detail": "Model responded with plain text instead of calling required tool(s)",
            "parsed_calls": [],
            "think_chars": parsed["think_chars"],
        }

    if len(pred_calls) != len(gold_entries):
        return {
            "id": case["id"],
            "category": cat,
            "passed": False,
            "format_valid": True,
            "error_code": "WRONG_CALL_COUNT",
            "error_detail": f"expected {len(gold_entries)} call(s), got {len(pred_calls)}",
            "parsed_calls": pred_calls,
            "think_chars": parsed["think_chars"],
        }

    tool_schema_by_name = {t["function"]["name"]: t for t in tools}

    # Order-invariant multiset matching across parallel calls
    unmatched_gold = list(range(len(gold_entries)))
    unmatched_pred = list(range(len(pred_calls)))

    for p_idx in list(unmatched_pred):
        for g_idx in unmatched_gold:
            ok, _, _ = _check_single_call_against_gold(
                pred_calls[p_idx], gold_entries[g_idx], tool_schema_by_name
            )
            if ok:
                unmatched_pred.remove(p_idx)
                unmatched_gold.remove(g_idx)
                break

    if not unmatched_gold:
        return {
            "id": case["id"],
            "category": cat,
            "passed": True,
            "format_valid": True,
            "error_code": None,
            "error_detail": None,
            "parsed_calls": pred_calls,
            "think_chars": parsed["think_chars"],
        }

    # Diagnose root cause on first unmatched pair (prefer same function name pair if available)
    p0 = pred_calls[unmatched_pred[0]]
    chosen_g = gold_entries[unmatched_gold[0]]
    for g_idx in unmatched_gold:
        g_fn = next(iter(gold_entries[g_idx].keys()))
        if g_fn == p0["name"]:
            chosen_g = gold_entries[g_idx]
            break
    _, err_code, err_detail = _check_single_call_against_gold(p0, chosen_g, tool_schema_by_name)

    return {
        "id": case["id"],
        "category": cat,
        "passed": False,
        "format_valid": True,
        "error_code": err_code or "AST_MISMATCH",
        "error_detail": err_detail,
        "parsed_calls": pred_calls,
        "think_chars": parsed["think_chars"],
    }


def aggregate_diagnostic_report(
    cases: List[Dict[str, Any]],
    pred_records: List[Dict[str, Any]],
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate all predictions against BFCL cases and produce an Error-Driven diagnostic summary.
    pred_records: list of {"id": ..., "raw_output": ..., "latency_ms": ..., "gen_tokens": ...}
    """
    pred_by_id = {rec["id"]: rec for rec in pred_records}
    results = []
    by_cat: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    error_counts = collections.Counter()
    error_by_cat: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    sample_failures: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    latencies = []
    gen_tokens_list = []
    n_missing = 0

    # Denominator is every case, never just the predictions we happen to have: a case we never answered
    # (crash, over-long prompt, interrupted run) is a failure, not a free pass.
    for case in cases:
        cid = case["id"]
        rec = pred_by_id.get(cid)
        if rec is None:
            n_missing += 1
            res = {
                "id": cid,
                "category": case["category"],
                "passed": False,
                "format_valid": False,
                "error_code": "MISSING_PREDICTION",
                "error_detail": "no prediction record was produced for this case",
                "parsed_calls": [],
                "think_chars": 0,
            }
            res["latency_ms"] = None
            res["gen_tokens"] = None
            raw_preview = ""
        else:
            res = evaluate_single_case(case, rec.get("raw_output", ""), enable_thinking=enable_thinking)
            res["latency_ms"] = rec.get("latency_ms")
            res["gen_tokens"] = rec.get("gen_tokens")
            raw_preview = (rec.get("raw_output") or "")[:240]
        results.append(res)
        by_cat[case["category"]].append(res)
        if isinstance(res.get("latency_ms"), (int, float)) and res["latency_ms"] > 0:
            latencies.append(float(res["latency_ms"]))
        if isinstance(res.get("gen_tokens"), (int, float)):
            gen_tokens_list.append(int(res["gen_tokens"]))
        if not res["passed"]:
            ec = res["error_code"] or "UNKNOWN"
            error_counts[ec] += 1
            error_by_cat[case["category"]][ec] += 1
            if len(sample_failures[ec]) < 3:
                sample_failures[ec].append(
                    {
                        "id": cid,
                        "category": case["category"],
                        "query": case["messages"][-1]["content"][:180],
                        "error_detail": res["error_detail"],
                        "raw_output_preview": raw_preview,
                    }
                )

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 2) if den else 0.0

    cat_summary = {}
    pos_passed = 0
    pos_total = 0
    irrel_passed = 0
    irrel_total = 0

    for cat in BFCL_CATEGORIES + ["relevance"]:
        rows = by_cat.get(cat, [])
        if not rows:
            continue
        passed = sum(1 for r in rows if r["passed"])
        fmt_ok = sum(1 for r in rows if r["format_valid"])
        cat_summary[cat] = {
            "total": len(rows),
            "passed": passed,
            "accuracy_pct": _pct(passed, len(rows)),
            "format_valid_pct": _pct(fmt_ok, len(rows)),
            "top_errors": dict(error_by_cat[cat].most_common(5)),
        }
        if cat == "irrelevance":
            irrel_passed += passed
            irrel_total += len(rows)
        else:
            pos_passed += passed
            pos_total += len(rows)

    total = len(results)
    overall_passed = sum(1 for r in results if r["passed"])
    overall_fmt = sum(1 for r in results if r["format_valid"])

    lat_summary = {}
    if latencies:
        s_lat = sorted(latencies)
        n = len(s_lat)
        lat_summary = {
            "mean_ms": round(sum(s_lat) / n, 1),
            "p50_ms": round(s_lat[n // 2], 1),
            "p95_ms": round(s_lat[min(int(n * 0.95), n - 1)], 1),
            "mean_gen_tokens": round(sum(gen_tokens_list) / len(gen_tokens_list), 1)
            if gen_tokens_list
            else 0.0,
        }

    return {
        "enable_thinking": enable_thinking,
        "total_evaluated": total,
        "n_missing_predictions": n_missing,
        "overall_accuracy_pct": _pct(overall_passed, total),
        "overall_format_valid_pct": _pct(overall_fmt, total),
        "positive_ast_accuracy_pct": _pct(pos_passed, pos_total),
        "irrelevance_accuracy_pct": _pct(irrel_passed, irrel_total),
        "irrelevance_fpr_pct": _pct(irrel_total - irrel_passed, irrel_total),
        "by_category": cat_summary,
        "error_breakdown": dict(error_counts.most_common()),
        "sample_failures_by_error": dict(sample_failures),
        "latency_bs1": lat_summary,
    }


def print_diagnostic_report(report: Dict[str, Any]) -> None:
    mode_label = "Native-Think (ON)" if report["enable_thinking"] else "No-Think Direct (OFF)"
    print("\n" + "=" * 76)
    print(f" BFCL v3 Local AST Baseline Report | Mode: {mode_label}")
    print("=" * 76)
    print(
        f" Total: {report['total_evaluated']} (missing predictions: {report.get('n_missing_predictions', 0)}) | "
        f"Overall Acc: {report['overall_accuracy_pct']:.2f}% | "
        f"Format Valid: {report['overall_format_valid_pct']:.2f}%"
    )
    print(
        f" Positive AST Acc: {report['positive_ast_accuracy_pct']:.2f}% | "
        f"Irrelevance Acc: {report['irrelevance_accuracy_pct']:.2f}% "
        f"(FPR: {report['irrelevance_fpr_pct']:.2f}%)"
    )
    if report.get("latency_bs1"):
        lat = report["latency_bs1"]
        print(
            f" Single-Request Latency: mean={lat['mean_ms']}ms, "
            f"p50={lat['p50_ms']}ms, p95={lat['p95_ms']}ms, "
            f"avg_tokens={lat['mean_gen_tokens']}"
        )

    print("\n[By BFCL Category]")
    print(f"  {'Category':<20} {'Passed/Total':<14} {'Acc %':>8} {'Fmt %':>8}  Top Errors")
    print("  " + "-" * 70)
    for cat, m in report["by_category"].items():
        errs = ", ".join(f"{k}:{v}" for k, v in list(m["top_errors"].items())[:3]) or "-"
        print(
            f"  {cat:<20} {m['passed']:>4}/{m['total']:<9} "
            f"{m['accuracy_pct']:>7.2f}% {m['format_valid_pct']:>7.2f}%  {errs}"
        )

    if report["error_breakdown"]:
        print("\n[Error-Driven Root-Cause Distribution]")
        for code, cnt in report["error_breakdown"].items():
            print(f"  - {code:<28}: {cnt}")
    print("=" * 76)
