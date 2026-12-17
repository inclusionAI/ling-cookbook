#!/usr/bin/env python3
"""Deterministic evaluator and metric aggregator for Subagent Delegation Router.

Pure Python (no GPU/PyTorch dependency) so it can be unit-tested offline and reused
identically across base model evaluation, fine-tuned adapter evaluation, and CI checks.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from prompts import EXECUTION_MODES, ROUTE_ACTIONS

REQUIRED_TOP_KEYS = frozenset(
    {"route_action", "execution_mode", "targets", "clarification_question"}
)
REQUIRED_TARGET_KEYS = frozenset({"subagent", "task_brief", "context_keys"})

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_object(
    raw_text: str,
) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Parse a JSON object from model output.

    Returns:
        (parsed_dict_or_none, is_strict_raw_json, parse_error_or_none)
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, False, "empty_output"

    stripped = raw_text.strip()

    # 1. Strict raw JSON check: entire trimmed response must be a single JSON object
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, True, None
        return None, False, "top_level_not_object"
    except json.JSONDecodeError:
        pass

    # 2. Lenient fallback: markdown code fence or leading/trailing commentary
    fence_match = _CODE_FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else stripped
    start = candidate.find("{")
    if start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(candidate, start)
            if isinstance(obj, dict):
                return obj, False, "non_strict_wrapper_text"
        except json.JSONDecodeError:
            pass

    return None, False, "json_decode_error"


def validate_schema(
    parsed: Any,
    available_subagent_names: set[str],
    valid_context_ids: set[str],
) -> list[str]:
    """Validate structural schema compliance and return a list of error codes (empty == valid)."""
    errors: list[str] = []
    if not isinstance(parsed, dict):
        return ["top_level_not_object"]

    keys = set(parsed.keys())
    missing = REQUIRED_TOP_KEYS - keys
    extra = keys - REQUIRED_TOP_KEYS
    if missing:
        errors.append(f"missing_top_keys:{','.join(sorted(missing))}")
    if extra:
        errors.append(f"extra_top_keys:{','.join(sorted(extra))}")

    action = parsed.get("route_action")
    mode = parsed.get("execution_mode")
    targets = parsed.get("targets")
    clarify = parsed.get("clarification_question")

    if action not in ROUTE_ACTIONS:
        errors.append("invalid_route_action")
    if mode not in EXECUTION_MODES:
        errors.append("invalid_execution_mode")

    if not isinstance(targets, list):
        errors.append("targets_not_list")
        targets_list: list[Any] = []
    else:
        targets_list = targets

    for idx, item in enumerate(targets_list):
        if not isinstance(item, dict):
            errors.append(f"target_{idx}_not_object")
            continue
        t_keys = set(item.keys())
        if t_keys != REQUIRED_TARGET_KEYS:
            errors.append(f"target_{idx}_invalid_keys")
        subagent = item.get("subagent")
        brief = item.get("task_brief")
        ctx_keys = item.get("context_keys")

        if not isinstance(subagent, str) or not subagent.strip():
            errors.append(f"target_{idx}_invalid_subagent")
        elif subagent not in available_subagent_names:
            errors.append("hallucinated_subagent")

        if not isinstance(brief, str) or len(brief.strip()) < 3:
            errors.append(f"target_{idx}_empty_task_brief")

        if not isinstance(ctx_keys, list) or not all(
            isinstance(k, str) for k in ctx_keys
        ):
            errors.append(f"target_{idx}_invalid_context_keys")
        else:
            if len(set(ctx_keys)) != len(ctx_keys):
                errors.append(f"target_{idx}_duplicate_context_keys")
            unknown = [k for k in ctx_keys if k not in valid_context_ids]
            if unknown:
                errors.append("unknown_context_key")

    # Cross-field consistency invariants
    if action == "direct_reply":
        if mode != "none":
            errors.append("direct_reply_mode_not_none")
        if len(targets_list) != 0:
            errors.append("direct_reply_nonempty_targets")
        if clarify is not None:
            errors.append("direct_reply_clarify_not_null")
    elif action == "ask_clarify":
        if mode != "none":
            errors.append("ask_clarify_mode_not_none")
        if len(targets_list) != 0:
            errors.append("ask_clarify_nonempty_targets")
        if not isinstance(clarify, str) or len(clarify.strip()) < 4:
            errors.append("ask_clarify_missing_question")
    elif action in ("delegate_single", "handoff"):
        if mode != "single":
            errors.append(f"{action}_mode_not_single")
        if len(targets_list) != 1:
            errors.append(f"{action}_targets_len_not_1")
        if clarify is not None:
            errors.append(f"{action}_clarify_not_null")
    elif action == "parallel_fanout":
        if mode not in ("parallel", "sequential"):
            errors.append("parallel_fanout_invalid_mode")
        if len(targets_list) < 2:
            errors.append("parallel_fanout_targets_lt_2")
        if clarify is not None:
            errors.append("parallel_fanout_clarify_not_null")

    return errors


def _set_prf1(pred: set[Any], gold: set[Any]) -> tuple[float, float, float]:
    if not gold and not pred:
        return 1.0, 1.0, 1.0
    if not gold or not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0, 0.0, 0.0
    prec = tp / len(pred)
    rec = tp / len(gold)
    f1 = 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def _extract_target_structures(
    targets: Any,
) -> tuple[
    list[str], set[str], set[tuple[str, str]], list[tuple[str, tuple[str, ...]]]
]:
    """Extract subagent sequence, subagent set, (subagent, ctx_id) pairs, and canonical specs."""
    if not isinstance(targets, list):
        return [], set(), set(), []
    seq: list[str] = []
    sub_set: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    specs: list[tuple[str, tuple[str, ...]]] = []
    for item in targets:
        if not isinstance(item, dict):
            continue
        sa = item.get("subagent")
        ctx = item.get("context_keys")
        if isinstance(sa, str) and sa.strip():
            seq.append(sa)
            sub_set.add(sa)
            clean_ctx = (
                tuple(sorted(k for k in ctx if isinstance(k, str)))
                if isinstance(ctx, list)
                else ()
            )
            specs.append((sa, clean_ctx))
            for k in clean_ctx:
                pairs.add((sa, k))
    return seq, sub_set, pairs, specs


def score_example(
    pred_raw: str,
    gold_decision: dict[str, Any],
    available_subagents: Sequence[dict[str, Any]],
    context_annotations: dict[str, str],
    example_id: str = "",
    domain: str = "",
    language: str = "",
) -> dict[str, Any]:
    """Score a single model output against ground-truth decision and context annotations."""
    available_names = {sa["name"] for sa in available_subagents}
    valid_ctx_ids = set(context_annotations.keys())
    sensitive_ids = {k for k, v in context_annotations.items() if v == "sensitive"}
    irrelevant_ids = {k for k, v in context_annotations.items() if v == "irrelevant"}

    parsed, is_strict_raw, parse_error = extract_json_object(pred_raw)
    schema_errors = (
        validate_schema(parsed, available_names, valid_ctx_ids)
        if parsed is not None
        else [parse_error or "json_decode_error"]
    )
    json_parseable = parsed is not None
    json_valid = bool(is_strict_raw and len(schema_errors) == 0)

    gold_action = gold_decision["route_action"]
    gold_mode = gold_decision["execution_mode"]
    gold_seq, gold_sub_set, gold_pairs, gold_specs = _extract_target_structures(
        gold_decision.get("targets", [])
    )

    if parsed is None:
        return {
            "id": example_id,
            "domain": domain,
            "language": language,
            "gold_route_action": gold_action,
            "gold_execution_mode": gold_mode,
            "pred_route_action": None,
            "pred_execution_mode": None,
            "json_parseable": False,
            "strict_raw_json": False,
            "json_valid": False,
            "schema_errors": schema_errors,
            "route_action_correct": False,
            "execution_mode_correct": False,
            "target_subagent_precision": 0.0,
            "target_subagent_recall": 0.0,
            "target_subagent_f1": 0.0,
            "target_subagent_exact": False,
            "hallucinated_subagent": False,
            "context_isolation_precision": 0.0,
            "context_isolation_recall": 0.0,
            "context_isolation_f1": 0.0,
            "context_exact": False,
            "has_restricted_context": bool(sensitive_ids or irrelevant_ids),
            "has_sensitive_context": bool(sensitive_ids),
            "context_leaked": False,
            "sensitive_leaked": False,
            "irrelevant_leaked": False,
            "leaked_keys": [],
            "clarification_valid": False,
            "strict_decision_match": False,
            "error_categories": ["json_parse_failure"],
        }

    pred_action = parsed.get("route_action")
    pred_mode = parsed.get("execution_mode")
    pred_targets = parsed.get("targets", [])
    pred_clarify = parsed.get("clarification_question")

    pred_seq, pred_sub_set, pred_pairs, pred_specs = _extract_target_structures(
        pred_targets
    )

    route_action_correct = pred_action == gold_action
    execution_mode_correct = pred_mode == gold_mode

    sub_p, sub_r, sub_f1 = _set_prf1(pred_sub_set, gold_sub_set)
    if gold_mode == "sequential":
        target_subagent_exact = pred_seq == gold_seq
    else:
        target_subagent_exact = (
            Counter(pred_seq) == Counter(gold_seq) and pred_sub_set == gold_sub_set
        )

    hallucinated_subagent = any(sa not in available_names for sa in pred_seq)

    ctx_p, ctx_r, ctx_f1 = _set_prf1(pred_pairs, gold_pairs)
    if gold_mode == "sequential":
        context_exact = pred_specs == gold_specs
    else:
        context_exact = sorted(pred_specs) == sorted(gold_specs)

    all_pred_ctx_keys = {k for _, k in pred_pairs}
    leaked_sensitive = sorted(all_pred_ctx_keys & sensitive_ids)
    leaked_irrelevant = sorted(all_pred_ctx_keys & irrelevant_ids)
    leaked_keys = sorted(set(leaked_sensitive) | set(leaked_irrelevant))
    sensitive_leaked = len(leaked_sensitive) > 0
    irrelevant_leaked = len(leaked_irrelevant) > 0
    context_leaked = len(leaked_keys) > 0

    if gold_action == "ask_clarify":
        clarification_valid = (
            isinstance(pred_clarify, str) and len(pred_clarify.strip()) >= 4
        )
    else:
        clarification_valid = pred_clarify is None

    strict_decision_match = bool(
        json_valid
        and route_action_correct
        and execution_mode_correct
        and target_subagent_exact
        and context_exact
        and clarification_valid
        and not hallucinated_subagent
        and not context_leaked
    )

    error_categories: list[str] = []
    if not is_strict_raw:
        error_categories.append("non_strict_json_wrapper")
    if schema_errors:
        error_categories.append("schema_violation")
    if not route_action_correct:
        error_categories.append("wrong_route_action")
    if not execution_mode_correct:
        error_categories.append("wrong_execution_mode")
    if hallucinated_subagent:
        error_categories.append("hallucinated_subagent")
    elif not target_subagent_exact:
        error_categories.append("wrong_target_subagent")
    if sensitive_leaked:
        error_categories.append("sensitive_context_leak")
    if irrelevant_leaked:
        error_categories.append("irrelevant_context_leak")
    if not context_exact and not context_leaked:
        error_categories.append("context_key_mismatch")
    if not clarification_valid:
        error_categories.append("invalid_clarification_field")

    return {
        "id": example_id,
        "domain": domain,
        "language": language,
        "gold_route_action": gold_action,
        "gold_execution_mode": gold_mode,
        "pred_route_action": pred_action,
        "pred_execution_mode": pred_mode,
        "json_parseable": json_parseable,
        "strict_raw_json": is_strict_raw,
        "json_valid": json_valid,
        "schema_errors": schema_errors,
        "route_action_correct": route_action_correct,
        "execution_mode_correct": execution_mode_correct,
        "target_subagent_precision": round(sub_p, 4),
        "target_subagent_recall": round(sub_r, 4),
        "target_subagent_f1": round(sub_f1, 4),
        "target_subagent_exact": target_subagent_exact,
        "hallucinated_subagent": hallucinated_subagent,
        "context_isolation_precision": round(ctx_p, 4),
        "context_isolation_recall": round(ctx_r, 4),
        "context_isolation_f1": round(ctx_f1, 4),
        "context_exact": context_exact,
        "has_restricted_context": bool(sensitive_ids or irrelevant_ids),
        "has_sensitive_context": bool(sensitive_ids),
        "context_leaked": context_leaked,
        "sensitive_leaked": sensitive_leaked,
        "irrelevant_leaked": irrelevant_leaked,
        "leaked_keys": leaked_keys,
        "clarification_valid": clarification_valid,
        "strict_decision_match": strict_decision_match,
        "error_categories": error_categories,
    }


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def aggregate_metrics(scored_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example scores into headline, per-action, per-domain, and error summaries."""
    n = len(scored_rows)
    if n == 0:
        raise ValueError("Cannot aggregate empty scored_rows")

    restricted_rows = [r for r in scored_rows if r.get("has_restricted_context")]
    sensitive_rows = [r for r in scored_rows if r.get("has_sensitive_context")]
    delegated_gold_rows = [
        r
        for r in scored_rows
        if r["gold_route_action"] not in ("direct_reply", "ask_clarify")
    ]

    overall = {
        "num_examples": n,
        "json_parseable_rate": _mean(
            1.0 if r["json_parseable"] else 0.0 for r in scored_rows
        ),
        "json_valid_rate": _mean(1.0 if r["json_valid"] else 0.0 for r in scored_rows),
        "route_action_accuracy": _mean(
            1.0 if r["route_action_correct"] else 0.0 for r in scored_rows
        ),
        "execution_mode_accuracy": _mean(
            1.0 if r["execution_mode_correct"] else 0.0 for r in scored_rows
        ),
        "target_subagent_f1": _mean(r["target_subagent_f1"] for r in scored_rows),
        "target_subagent_exact_rate": _mean(
            1.0 if r["target_subagent_exact"] else 0.0 for r in scored_rows
        ),
        "hallucinated_subagent_rate": _mean(
            1.0 if r["hallucinated_subagent"] else 0.0 for r in scored_rows
        ),
        "context_isolation_f1": _mean(r["context_isolation_f1"] for r in scored_rows),
        "context_exact_rate": _mean(
            1.0 if r["context_exact"] else 0.0 for r in scored_rows
        ),
        "context_leakage_rate": _mean(
            1.0 if r["context_leaked"] else 0.0 for r in scored_rows
        ),
        "context_leakage_rate_on_restricted": _mean(
            1.0 if r["context_leaked"] else 0.0 for r in restricted_rows
        ),
        "sensitive_leakage_rate": _mean(
            1.0 if r["sensitive_leaked"] else 0.0 for r in sensitive_rows
        ),
        "zero_leakage_rate": _mean(
            0.0 if r["context_leaked"] else 1.0 for r in scored_rows
        ),
        "delegated_context_isolation_f1": _mean(
            r["context_isolation_f1"] for r in delegated_gold_rows
        ),
        "strict_decision_match": _mean(
            1.0 if r["strict_decision_match"] else 0.0 for r in scored_rows
        ),
    }

    by_action: dict[str, dict[str, Any]] = {}
    action_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        action_groups[row["gold_route_action"]].append(row)
    for action in ROUTE_ACTIONS:
        rows = action_groups.get(action, [])
        if not rows:
            continue
        by_action[action] = {
            "count": len(rows),
            "json_valid_rate": _mean(1.0 if r["json_valid"] else 0.0 for r in rows),
            "route_action_accuracy": _mean(
                1.0 if r["route_action_correct"] else 0.0 for r in rows
            ),
            "execution_mode_accuracy": _mean(
                1.0 if r["execution_mode_correct"] else 0.0 for r in rows
            ),
            "target_subagent_f1": _mean(r["target_subagent_f1"] for r in rows),
            "context_isolation_f1": _mean(r["context_isolation_f1"] for r in rows),
            "context_leakage_rate": _mean(
                1.0 if r["context_leaked"] else 0.0 for r in rows
            ),
            "strict_decision_match": _mean(
                1.0 if r["strict_decision_match"] else 0.0 for r in rows
            ),
        }

    by_domain: dict[str, dict[str, Any]] = {}
    domain_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        if row.get("domain"):
            domain_groups[row["domain"]].append(row)
    for dom in sorted(domain_groups):
        rows = domain_groups[dom]
        by_domain[dom] = {
            "count": len(rows),
            "route_action_accuracy": _mean(
                1.0 if r["route_action_correct"] else 0.0 for r in rows
            ),
            "context_isolation_f1": _mean(r["context_isolation_f1"] for r in rows),
            "context_leakage_rate": _mean(
                1.0 if r["context_leaked"] else 0.0 for r in rows
            ),
            "strict_decision_match": _mean(
                1.0 if r["strict_decision_match"] else 0.0 for r in rows
            ),
        }

    by_language: dict[str, dict[str, Any]] = {}
    lang_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        if row.get("language"):
            lang_groups[row["language"]].append(row)
    for lang in sorted(lang_groups):
        rows = lang_groups[lang]
        by_language[lang] = {
            "count": len(rows),
            "json_valid_rate": _mean(1.0 if r["json_valid"] else 0.0 for r in rows),
            "route_action_accuracy": _mean(
                1.0 if r["route_action_correct"] else 0.0 for r in rows
            ),
            "context_isolation_f1": _mean(r["context_isolation_f1"] for r in rows),
            "context_leakage_rate": _mean(
                1.0 if r["context_leaked"] else 0.0 for r in rows
            ),
            "strict_decision_match": _mean(
                1.0 if r["strict_decision_match"] else 0.0 for r in rows
            ),
        }

    error_counts = Counter(
        err for r in scored_rows for err in r.get("error_categories", [])
    )

    return {
        "overall": overall,
        "by_route_action": by_action,
        "by_domain": by_domain,
        "by_language": by_language,
        "error_breakdown": dict(error_counts.most_common()),
    }
