"""Pure-Python evaluation metrics for Ling-Compress (zero GPU/torch/API dependency).

Fixes every verified statistical and logic defect:
- `strip_trailing_assistant`: never chops off the `user` message on public benchmarks.
- `micro_token_savings`: global `1 - sum(comp)/sum(orig)` (eliminates Jensen ratio inflation).
- `safe_answer_survival`: word-boundary matching; excludes short/boolean answers (`yes`/`no`).
- `compute_3state_metrics`: 3x3 confusion matrix, overclaim rate, All-Hop EM, verbatim check,
  and strict raw-model vs system-fallback reporting (parse/timeout failures never count as refusal TP).
- `paired_bootstrap_ci`: deterministic paired bootstrap 95% CI for non-inferiority checks (-2%).
"""

from __future__ import annotations

import random
import re
import statistics
from typing import Any

from ling_compress.chunkers.base import Block

_STATES = ("high", "partial", "none")
_PRED_BUCKETS = ("high", "partial", "none", "invalid")
_EXCLUDED_SHORT_ANSWERS = {"yes", "no", "true", "false", "n/a", "none"}


def strip_trailing_assistant(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Strip ONLY a trailing `assistant` message; assert the prompt ends with a `user` turn."""
    if not messages:
        raise ValueError("messages list is empty")
    trimmed = list(messages[:-1]) if messages[-1].get("role") == "assistant" else list(messages)
    if not trimmed or trimmed[-1].get("role") != "user":
        last_role = trimmed[-1].get("role") if trimmed else None
        raise ValueError(
            f"Prompt must end with role='user' after stripping trailing assistant; got role={last_role!r}"
        )
    return trimmed


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((p / 100.0) * (len(ordered) - 1)))
    return float(ordered[idx])


def micro_token_savings(
    orig_tokens: list[int | float],
    comp_tokens: list[int | float],
) -> dict[str, float]:
    """Compute true aggregate (micro) token savings: `1 - sum(comp) / sum(orig)`."""
    tot_orig = float(sum(orig_tokens))
    tot_comp = float(sum(comp_tokens))
    if tot_orig <= 0:
        return {
            "total_orig_tokens": 0.0,
            "total_comp_tokens": round(tot_comp, 1),
            "effective_compression_ratio": 1.0,
            "token_saved_pct": 0.0,
        }
    saved_pct = 100.0 * (1.0 - tot_comp / tot_orig)
    ratio = tot_orig / max(1.0, tot_comp)
    return {
        "total_orig_tokens": round(tot_orig, 1),
        "total_comp_tokens": round(tot_comp, 1),
        "effective_compression_ratio": round(ratio, 2),
        "token_saved_pct": round(saved_pct, 2),
    }


def all_hop_exact_recall(
    pred_blocks: list[str] | set[str],
    gold_blocks: list[str] | set[str],
    gold_state: str,
) -> float:
    """1.0 iff EVERY required gold block is recovered (or empty on `none`), else 0.0."""
    pred_set = set(pred_blocks)
    gold_set = set(gold_blocks)
    if gold_state == "none":
        return 1.0 if not pred_set else 0.0
    if not gold_set:
        return 0.0
    return 1.0 if gold_set.issubset(pred_set) else 0.0


def position_bucket(gold_blocks: list[str], valid_block_ids: list[str]) -> str:
    """Classify where gold evidence sits inside the context (`head`/`middle`/`tail`/`scattered`/`none`)."""
    if not gold_blocks or not valid_block_ids:
        return "none"
    pos_map = {bid: idx for idx, bid in enumerate(valid_block_ids)}
    indices = [pos_map[b] for b in gold_blocks if b in pos_map]
    if not indices:
        return "none"
    n = max(1, len(valid_block_ids))
    thirds = set()
    for i in indices:
        frac = i / n
        if frac < 1.0 / 3.0:
            thirds.add("head")
        elif frac < 2.0 / 3.0:
            thirds.add("middle")
        else:
            thirds.add("tail")
    if len(thirds) == 1:
        return next(iter(thirds))
    return "scattered"


def verify_verbatim_excerpts(
    raw_text: str,
    blocks: list[Block],
    kept_blocks: list[str] | set[str],
) -> bool:
    """Verify every kept block matches `raw_text[char_start:char_end]` byte-for-byte."""
    keep_set = set(kept_blocks)
    selected = [b for b in blocks if b.block_id in keep_set]
    if keep_set and not selected:
        return False
    return all(raw_text[b.char_start : b.char_end] == b.text for b in selected)


def _word_boundary_contains(haystack: str, needle: str) -> bool:
    """Check case-insensitive word-boundary match so `'no'` never matches `'node'`."""
    esc = re.escape(needle)
    prefix = r"(?<!\w)" if needle and (needle[0].isalnum() or needle[0] == "_") else ""
    suffix = r"(?!\w)" if needle and (needle[-1].isalnum() or needle[-1] == "_") else ""
    return bool(re.search(f"{prefix}{esc}{suffix}", haystack, flags=re.IGNORECASE))


def safe_answer_survival(
    compressed_text: str,
    gold_answers: list[str],
    benchmark: str,
) -> float | None:
    """Word-boundary answer survival check; returns None for ambiguous short/boolean answers."""
    if not gold_answers:
        return None
    eligible = [
        ans.strip()
        for ans in gold_answers
        if len(ans.strip()) >= 4 and ans.strip().lower() not in _EXCLUDED_SHORT_ANSWERS
    ]
    if not eligible:
        return None

    if benchmark == "ruler":
        hits = sum(1 for ans in eligible if _word_boundary_contains(compressed_text, ans))
        return hits / len(eligible)
    return 1.0 if any(_word_boundary_contains(compressed_text, ans) for ans in eligible) else 0.0


def compute_3state_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 3-state compression metrics separating raw model quality from system fallbacks."""
    n = max(1, len(rows))
    confusion: dict[str, dict[str, int]] = {
        g: dict.fromkeys(_PRED_BUCKETS, 0) for g in _STATES
    }

    for r in rows:
        g = str(r.get("gold_state") or ("none" if r.get("is_negative") else "high"))
        if g not in confusion:
            g = "high"
        p = r.get("pred_state")
        if p not in _STATES:
            p = "invalid"
        confusion[g][p] += 1

    # Macro F1 across the 3 true states (invalid predictions count as FN for their gold state!)
    per_state_f1: dict[str, float] = {}
    for st in _STATES:
        tp = confusion[st][st]
        fp = sum(confusion[g][st] for g in _STATES if g != st)
        fn = sum(confusion[st][p] for p in _PRED_BUCKETS if p != st)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_state_f1[st] = round(100.0 * f1, 2)

    present_states = [st for st in _STATES if sum(confusion[st].values()) > 0]
    state_macro_f1 = (
        round(statistics.mean(per_state_f1[st] for st in present_states), 2) if present_states else 0.0
    )

    # Overclaim rate: non-high samples wrongly claimed as 'high'
    non_high_total = sum(sum(confusion[g].values()) for g in ("partial", "none"))
    overclaimed = confusion["partial"]["high"] + confusion["none"]["high"]
    overclaim_rate = round(100.0 * overclaimed / max(1, non_high_total), 2) if non_high_total else 0.0

    # Strict refusal F1 (parse/timeout/OOB -> pred_state=None -> 'invalid', NEVER TP!)
    pos_rows = [r for r in rows if r.get("gold_state", "high") != "none" and not r.get("is_negative")]
    neg_rows = [r for r in rows if r.get("gold_state") == "none" or r.get("is_negative")]
    tp_ref = confusion["none"]["none"]
    fp_ref = confusion["high"]["none"] + confusion["partial"]["none"]
    fn_ref = sum(confusion["none"][p] for p in _PRED_BUCKETS if p != "none")
    ref_prec = tp_ref / max(1, tp_ref + fp_ref)
    ref_rec = tp_ref / max(1, tp_ref + fn_ref)
    ref_f1 = (2 * ref_prec * ref_rec / (ref_prec + ref_rec)) if (ref_prec + ref_rec) else 0.0

    recalls = [float(r["block_recall"]) for r in pos_rows]
    precs = [float(r["block_precision"]) for r in pos_rows]
    mean_rec = statistics.mean(recalls) if recalls else 0.0
    mean_prec = statistics.mean(precs) if precs else 0.0
    mean_f1 = (2 * mean_prec * mean_rec / (mean_prec + mean_rec)) if (mean_prec + mean_rec) else 0.0

    orig_list = [float(r.get("orig_tokens", 0)) for r in rows]
    raw_comp_list = [float(r.get("raw_comp_tokens", r.get("orig_tokens", 0))) for r in rows]
    sys_comp_list = [float(r.get("sys_comp_tokens", r.get("orig_tokens", 0))) for r in rows]
    raw_savings = micro_token_savings(orig_list, raw_comp_list)
    sys_savings = micro_token_savings(orig_list, sys_comp_list)

    latencies = [float(r.get("latency_ms", 0.0)) for r in rows]

    return {
        "count": float(len(rows)),
        "neg_count": float(len(neg_rows)),
        "strict_json_rate": round(100.0 * sum(bool(r.get("strict_json_only")) for r in rows) / n, 2),
        "schema_valid_rate": round(100.0 * sum(bool(r.get("schema_valid")) for r in rows) / n, 2),
        "oob_pointer_rate": round(100.0 * sum(bool(r.get("has_oob")) for r in rows) / n, 2),
        "all_oob_rate": round(100.0 * sum(bool(r.get("all_blocks_oob")) for r in rows) / n, 2),
        "timeout_rate": round(100.0 * sum(bool(r.get("api_error")) for r in rows) / n, 2),
        "fallback_rate": round(100.0 * sum(bool(r.get("fallback_to_raw")) for r in rows) / n, 2),
        "verbatim_rate": round(100.0 * sum(bool(r.get("verbatim_ok")) for r in rows) / n, 2),
        "block_recall": round(100.0 * mean_rec, 2),
        "block_precision": round(100.0 * mean_prec, 2),
        "block_f1": round(100.0 * mean_f1, 2),
        "all_hop_em": round(100.0 * sum(float(r.get("all_hop_em", 0.0)) for r in rows) / n, 2),
        "refusal_f1": round(100.0 * ref_f1, 2),
        "state_macro_f1": state_macro_f1,
        "per_state_f1": per_state_f1,
        "overclaim_rate": overclaim_rate,
        "confusion": confusion,
        "raw_model": {
            "token_saved_pct": raw_savings["token_saved_pct"],
            "effective_compression_ratio": raw_savings["effective_compression_ratio"],
            "total_comp_tokens": raw_savings["total_comp_tokens"],
        },
        "system": {
            "token_saved_pct": sys_savings["token_saved_pct"],
            "effective_compression_ratio": sys_savings["effective_compression_ratio"],
            "total_comp_tokens": sys_savings["total_comp_tokens"],
        },
        "total_orig_tokens": raw_savings["total_orig_tokens"],
        "mean_reward": round(statistics.mean(float(r.get("reward_total", 0.0)) for r in rows), 4) if rows else 0.0,
        "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_latency_ms": round(percentile(latencies, 50.0), 1),
        "p95_latency_ms": round(percentile(latencies, 95.0), 1),
    }


def paired_bootstrap_ci(
    scores_baseline: list[float],
    scores_candidate: list[float],
    n_boot: int = 2000,
    seed: int = 42,
    margin: float = -0.02,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for `mean(candidate - baseline)` and non-inferiority check."""
    if len(scores_baseline) != len(scores_candidate):
        raise ValueError("Paired lists must have equal length")
    n = len(scores_baseline)
    if n == 0:
        return {
            "n": 0,
            "mean_delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "margin": margin,
            "non_inferiority": "inconclusive",
        }

    diffs = [c - b for b, c in zip(scores_baseline, scores_candidate)]
    observed = statistics.mean(diffs)
    rng = random.Random(seed)
    boot_means = [
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    ]
    boot_means.sort()
    lo = boot_means[int(0.025 * (n_boot - 1))]
    hi = boot_means[int(0.975 * (n_boot - 1))]

    if lo >= margin:
        verdict = "pass"
    elif hi < margin:
        verdict = "fail"
    else:
        verdict = "inconclusive"

    return {
        "n": n,
        "mean_delta": round(observed, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "margin": margin,
        "non_inferiority": verdict,
    }
