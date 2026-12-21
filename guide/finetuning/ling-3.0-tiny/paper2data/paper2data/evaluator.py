"""Strict, relaxed, and evidence-grounded evaluation engine for Paper2Data.

Implements v0.2 Section 6.2:
- Maximum 1-to-1 bipartite matching per table (exact via SciPy linear_sum_assignment).
- Strict full-record micro-F1 on (model, test_dataset, metric, value_raw).
- Relaxed full-record micro-F1 with controlled hyphen/space normalization and a frozen
  training-phase synonym dictionary (strictly protecting numeric versions & qualifiers;
  NO naive substring matching).
- Evidence-grounded full-record micro-F1 (strict 4-tuple + exact char_span).
- Evidence localization F1 + duplicate-value subset localization recall.
- JSON validity rate, invalid evidence_id rate, unsupported value rate, negative-group FP rate.
- Per-paper F1 breakdown and macro mean across papers.
"""

from __future__ import annotations

import collections
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from scipy.optimize import linear_sum_assignment

from paper2data.postprocess import MISSING_PLACEHOLDERS

# Frozen training-phase synonym dictionary (derived ONLY from common ML metrics/abbreviations
# seen in training papers and standard ML conventions; NEVER tuned on test outputs).
FROZEN_METRIC_SYNONYMS: Dict[str, str] = {
    "acc": "accuracy",
    "accuracy": "accuracy",
    "top1": "top1 accuracy",
    "top1acc": "top1 accuracy",
    "top1accuracy": "top1 accuracy",
    "top5": "top5 accuracy",
    "top5acc": "top5 accuracy",
    "top5accuracy": "top5 accuracy",
    "f1score": "f1",
    "f1": "f1",
    "microf1": "micro f1",
    "macrof1": "macro f1",
    "wer": "word error rate",
    "worderrorrate": "word error rate",
    "cer": "character error rate",
    "charactererrorrate": "character error rate",
    "ppl": "perplexity",
    "perplexity": "perplexity",
    "em": "exact match",
    "exactmatch": "exact match",
    "miou": "mean iou",
    "meaniou": "mean iou",
    "iou": "iou",
    "ap": "average precision",
    "averageprecision": "average precision",
    "map": "mean average precision",
    "meanaverageprecision": "mean average precision",
    "bleu": "bleu",
    "rouge": "rouge",
    "eur": "effective update ratio",
    "effectiveupdateratio": "effective update ratio",
    "npmi": "npmi",
    "coherencenpmi": "npmi",
    "pq": "panoptic quality",
    "panopticquality": "panoptic quality",
    "mse": "mean squared error",
    "mae": "mean absolute error",
    "rmse": "root mean squared error",
    "auc": "auc",
    "auroc": "auroc",
}


def normalize_strict_str(val: Optional[str]) -> Optional[str]:
    """Strict normalization: lowercase + collapse whitespace; missing placeholders -> None."""
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if s.lower() in MISSING_PLACEHOLDERS:
        return None
    return s.lower()


def _extract_numeric_tokens(s: str) -> Tuple[str, ...]:
    """Extract ordered numeric version/qualifier tokens (e.g. '18', '50', '1', '5', '100')."""
    return tuple(re.findall(r"\d+(?:\.\d+)?", s))


def _canonical_relaxed_key(s: str, is_metric: bool = False) -> str:
    """Controlled normalization for relaxed matching:
    - Lowercase
    - Strip outer LaTeX math `$` and simple formatting wrappers like `\\textbf{...}`
    - Collapse hyphens, underscores, slashes, and spaces into a single compact alnum key
    - Optionally map via FROZEN_METRIC_SYNONYMS when is_metric=True
    """
    t = s.lower().strip()
    # Unwrap simple LaTeX formatting commands without changing identifiers
    t = re.sub(r"\\(?:textbf|textit|text|mathrm|mathbf|mathit)\s*\{([^{}]*)\}", r"\1", t)
    t = t.replace("$", "")
    # Remove punctuation variants (hyphens, underscores, spaces, parens) to unify ResNet-18 == ResNet18
    compact = re.sub(r"[\s\-_()/,:;'\"]+", "", t)
    if is_metric and compact in FROZEN_METRIC_SYNONYMS:
        return re.sub(r"\s+", "", FROZEN_METRIC_SYNONYMS[compact])
    return compact


def normalize_value_raw(val: Optional[str]) -> Optional[str]:
    """Exact raw numeric string after stripping surrounding whitespace.
    Preserves signs and units; never auto-converts decimals to percentages.
    """
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def extract_gold_aliases(raw_field: Any) -> Tuple[List[str], bool]:
    """Convert MLTables gold field (str or list[str]) into (non_empty_aliases, allows_null).

    - If field is 'xx' / None / empty -> ([], True) meaning gold is null.
    - If field is ['xx', 'authorship attribution data set'] -> both 'authorship...' and null?
      Per v0.2 Section 6.2: missing placeholders ('xx') map to null; if non-empty aliases also
      exist alongside 'xx', allow either a listed alias OR null. If only non-empty aliases exist,
      allows_null is False (predicting null for a non-null field is penalized as wrong).
    """
    if raw_field is None:
        return [], True
    items = raw_field if isinstance(raw_field, list) else [raw_field]
    aliases: List[str] = []
    allows_null = False
    for it in items:
        norm = normalize_strict_str(it)
        if norm is None:
            allows_null = True
        else:
            if norm not in aliases:
                aliases.append(norm)
    if not aliases:
        allows_null = True
    return aliases, allows_null


def field_matches_strict(pred: Optional[str], gold_aliases: Sequence[str], gold_allows_null: bool) -> bool:
    p = normalize_strict_str(pred)
    if p is None:
        return gold_allows_null
    return p in gold_aliases


def field_matches_relaxed(
    pred: Optional[str],
    gold_aliases: Sequence[str],
    gold_allows_null: bool,
    is_metric: bool = False,
) -> bool:
    """Controlled relaxed match:
    - Exact null semantics preserved (predicting null for non-null gold is still WRONG).
    - Protects numeric version/qualifier tokens (e.g. ResNet != ResNet-18; Top-1 != Top-5; CIFAR-10 != CIFAR-100).
    - Allows hyphen/space/punctuation variants (ResNet18 == ResNet-18) and frozen metric synonyms.
    - Strictly NO arbitrary substring matching.
    """
    p = normalize_strict_str(pred)
    if p is None:
        return gold_allows_null
    if p in gold_aliases:
        return True

    p_nums = _extract_numeric_tokens(p)
    p_key = _canonical_relaxed_key(p, is_metric=is_metric)
    for g in gold_aliases:
        g_nums = _extract_numeric_tokens(g)
        if p_nums != g_nums:
            # Numeric version / qualifier mismatch (e.g. ResNet vs ResNet-18, Top-1 vs Top-5)
            continue
        g_key = _canonical_relaxed_key(g, is_metric=is_metric)
        if p_key == g_key and p_key != "":
            return True
    return False


def record_matches(
    pred: Dict[str, Any],
    gold: Dict[str, Any],
    mode: str = "strict",
    require_span: bool = False,
) -> bool:
    """Check whether one predicted record matches one gold Result record."""
    if normalize_value_raw(pred.get("value_raw")) != normalize_value_raw(gold.get("value_raw")):
        return False

    if require_span:
        p_span = pred.get("char_span")
        g_span = gold.get("char_span")
        if not p_span or not g_span or tuple(p_span) != tuple(g_span):
            return False

    fn = field_matches_strict if mode == "strict" else field_matches_relaxed
    if not fn(pred.get("model"), gold["model_aliases"], gold["model_allows_null"]):
        return False
    if not fn(pred.get("test_dataset"), gold["test_dataset_aliases"], gold["test_dataset_allows_null"]):
        return False
    if mode == "relaxed":
        if not field_matches_relaxed(
            pred.get("metric"), gold["metric_aliases"], gold["metric_allows_null"], is_metric=True
        ):
            return False
    else:
        if not field_matches_strict(pred.get("metric"), gold["metric_aliases"], gold["metric_allows_null"]):
            return False
    return True


def max_bipartite_match_count(
    preds: Sequence[Dict[str, Any]],
    golds: Sequence[Dict[str, Any]],
    match_fn,
) -> int:
    """Exact maximum 1-to-1 matching count between preds and golds using Hungarian algorithm."""
    n_p, n_g = len(preds), len(golds)
    if n_p == 0 or n_g == 0:
        return 0
    # Cost matrix: 0 for valid match, 1 for non-match
    cost = [[0 if match_fn(p, g) else 1 for g in golds] for p in preds]
    row_ind, col_ind = linear_sum_assignment(cost)
    return sum(1 for r, c in zip(row_ind, col_ind) if cost[r][c] == 0)


def compute_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
    }


def normalize_gold_record(gold_raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw MLTables gold Result entry into normalized evaluator record."""
    m_a, m_null = extract_gold_aliases(gold_raw.get("model"))
    td_a, td_null = extract_gold_aliases(gold_raw.get("test data/set"))
    met_a, met_null = extract_gold_aliases(gold_raw.get("metric"))
    return {
        "value_raw": normalize_value_raw(gold_raw.get("value")),
        "char_span": [int(gold_raw["char_index"][0]), int(gold_raw["char_index"][1])],
        "model_aliases": m_a,
        "model_allows_null": m_null,
        "test_dataset_aliases": td_a,
        "test_dataset_allows_null": td_null,
        "metric_aliases": met_a,
        "metric_allows_null": met_null,
    }


def evaluate_predictions(
    table_golds: Dict[str, List[Dict[str, Any]]],
    table_preds: Dict[str, List[Dict[str, Any]]],
    table_paper_map: Dict[str, str],
    table_dup_gold_spans: Optional[Dict[str, Set[Tuple[int, int]]]] = None,
    request_stats: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run full Paper2Data v0.2 evaluation across all tables in a split.

    Args:
        table_golds: table_id -> list of normalized gold Result dicts (ALL gold Results,
            including any missed by fixed/auto candidate generation, so denominator stays exact).
        table_preds: table_id -> list of predicted backfilled records for that table.
        table_paper_map: table_id -> base paper_id.
        table_dup_gold_spans: table_id -> set of gold Result char_spans whose `value_raw`
            appears more than once among the table's candidates.
        request_stats: list of per-request diagnostics dicts with keys:
            json_valid (bool), total_emitted_ids (int), invalid_id_count (int),
            unsupported_value_count (int), is_negative_group (bool), pred_count (int).
    """
    all_tids = sorted(set(table_golds.keys()) | set(table_preds.keys()))

    strict_tp = strict_fp = strict_fn = 0
    relaxed_tp = relaxed_fp = relaxed_fn = 0
    ev_full_tp = ev_full_fp = ev_full_fn = 0
    loc_tp = loc_fp = loc_fn = 0
    dup_loc_hit = dup_loc_total = 0

    # 1-to-1 aligned field-level counters (strictly reusing localization 1-to-1 TP pairs)
    f_loc_tp = 0
    f_m_s = f_d_s = f_met_s = f_all3_s = 0
    f_m_r = f_d_r = f_met_r = f_all3_r = 0
    total_preds_all = 0
    total_preds_all3_non_null = 0
    zero_gold_tables_total = 0
    zero_gold_tables_with_fp = 0
    zero_gold_tables_pred_count = 0
    nonzero_gold_tables_total = 0
    nonzero_gold_tables_loc_fp = 0

    paper_counts: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: {"s_tp": 0, "s_fp": 0, "s_fn": 0, "r_tp": 0, "r_fp": 0, "r_fn": 0, "e_tp": 0, "e_fp": 0, "e_fn": 0, "tables": 0}
    )
    per_table: Dict[str, Dict[str, Any]] = {}

    for tid in all_tids:
        golds = table_golds.get(tid, [])
        preds = table_preds.get(tid, [])
        pid = table_paper_map.get(tid, tid.split("_table")[0])

        s_tp = max_bipartite_match_count(preds, golds, lambda p, g: record_matches(p, g, mode="strict", require_span=False))
        s_fp = len(preds) - s_tp
        s_fn = len(golds) - s_tp

        r_tp = max_bipartite_match_count(preds, golds, lambda p, g: record_matches(p, g, mode="relaxed", require_span=False))
        r_fp = len(preds) - r_tp
        r_fn = len(golds) - r_tp

        e_tp = max_bipartite_match_count(preds, golds, lambda p, g: record_matches(p, g, mode="strict", require_span=True))
        e_fp = len(preds) - e_tp
        e_fn = len(golds) - e_tp

        # Evidence localization F1: 1-to-1 span matching (duplicate predicted spans count as FP)
        # Also extract exact matched (pred, gold) pairs so field-level metrics share the exact same 1-to-1 alignment!
        if len(preds) > 0 and len(golds) > 0:
            loc_cost = [
                [0 if (bool(p.get("char_span")) and tuple(p["char_span"]) == tuple(g["char_span"])) else 1 for g in golds]
                for p in preds
            ]
            r_ind, c_ind = linear_sum_assignment(loc_cost)
            matched_loc_pairs = [(preds[r], golds[c]) for r, c in zip(r_ind, c_ind) if loc_cost[r][c] == 0]
        else:
            matched_loc_pairs = []
        l_tp = len(matched_loc_pairs)
        l_fp = len(preds) - l_tp
        l_fn = len(golds) - l_tp

        for p, g in matched_loc_pairs:
            f_loc_tp += 1
            ms = field_matches_strict(p.get("model"), g["model_aliases"], g["model_allows_null"])
            ds = field_matches_strict(p.get("test_dataset"), g["test_dataset_aliases"], g["test_dataset_allows_null"])
            ts = field_matches_strict(p.get("metric"), g["metric_aliases"], g["metric_allows_null"])
            mr = field_matches_relaxed(p.get("model"), g["model_aliases"], g["model_allows_null"])
            dr = field_matches_relaxed(p.get("test_dataset"), g["test_dataset_aliases"], g["test_dataset_allows_null"])
            tr = field_matches_relaxed(p.get("metric"), g["metric_aliases"], g["metric_allows_null"], is_metric=True)
            f_m_s += int(ms); f_d_s += int(ds); f_met_s += int(ts); f_all3_s += int(ms and ds and ts)
            f_m_r += int(mr); f_d_r += int(dr); f_met_r += int(tr); f_all3_r += int(mr and dr and tr)

        total_preds_all += len(preds)
        total_preds_all3_non_null += sum(
            1 for p in preds if p.get("model") is not None and p.get("test_dataset") is not None and p.get("metric") is not None
        )
        if len(golds) == 0:
            zero_gold_tables_total += 1
            zero_gold_tables_pred_count += len(preds)
            if len(preds) > 0:
                zero_gold_tables_with_fp += 1
        else:
            nonzero_gold_tables_total += 1
            nonzero_gold_tables_loc_fp += l_fp

        strict_tp += s_tp; strict_fp += s_fp; strict_fn += s_fn
        relaxed_tp += r_tp; relaxed_fp += r_fp; relaxed_fn += r_fn
        ev_full_tp += e_tp; ev_full_fp += e_fp; ev_full_fn += e_fn
        loc_tp += l_tp; loc_fp += l_fp; loc_fn += l_fn

        pc = paper_counts[pid]
        pc["s_tp"] += s_tp; pc["s_fp"] += s_fp; pc["s_fn"] += s_fn
        pc["r_tp"] += r_tp; pc["r_fp"] += r_fp; pc["r_fn"] += r_fn
        pc["e_tp"] += e_tp; pc["e_fp"] += e_fp; pc["e_fn"] += e_fn
        pc["tables"] += 1

        if table_dup_gold_spans is not None:
            dup_spans = table_dup_gold_spans.get(tid, set())
            pred_span_set = {tuple(p["char_span"]) for p in preds if p.get("char_span")}
            dup_loc_total += len(dup_spans)
            dup_loc_hit += sum(1 for sp in dup_spans if sp in pred_span_set)

        per_table[tid] = {
            "paper_id": pid,
            "n_gold": len(golds),
            "n_pred": len(preds),
            "strict": compute_prf(s_tp, s_fp, s_fn),
            "relaxed": compute_prf(r_tp, r_fp, r_fn),
            "evidence_grounded": compute_prf(e_tp, e_fp, e_fn),
            "localization": compute_prf(l_tp, l_fp, l_fn),
        }

    # Per-paper summary & macro mean
    per_paper: Dict[str, Dict[str, Any]] = {}
    strict_f1s = []
    relaxed_f1s = []
    for pid in sorted(paper_counts.keys()):
        pc = paper_counts[pid]
        s_m = compute_prf(pc["s_tp"], pc["s_fp"], pc["s_fn"])
        r_m = compute_prf(pc["r_tp"], pc["r_fp"], pc["r_fn"])
        e_m = compute_prf(pc["e_tp"], pc["e_fp"], pc["e_fn"])
        per_paper[pid] = {
            "tables": pc["tables"],
            "n_gold": pc["s_tp"] + pc["s_fn"],
            "n_pred": pc["s_tp"] + pc["s_fp"],
            "strict": s_m,
            "relaxed": r_m,
            "evidence_grounded": e_m,
        }
        strict_f1s.append(s_m["f1"])
        relaxed_f1s.append(r_m["f1"])

    macro_paper_strict = sum(strict_f1s) / len(strict_f1s) if strict_f1s else 0.0
    macro_paper_relaxed = sum(relaxed_f1s) / len(relaxed_f1s) if relaxed_f1s else 0.0

    # Request-level diagnostics
    req_diag: Dict[str, Any] = {}
    if request_stats is not None and len(request_stats) > 0:
        n_req = len(request_stats)
        n_valid_json = sum(1 for r in request_stats if r.get("json_valid"))
        tot_ids = sum(int(r.get("total_emitted_ids", 0)) for r in request_stats)
        inv_ids = sum(int(r.get("invalid_id_count", 0)) for r in request_stats)
        unsup_vals = sum(int(r.get("unsupported_value_count", 0)) for r in request_stats)
        neg_reqs = [r for r in request_stats if r.get("is_negative_group")]
        neg_fp_reqs = sum(1 for r in neg_reqs if int(r.get("pred_count", 0)) > 0)
        req_diag = {
            "total_requests": n_req,
            "json_valid_count": n_valid_json,
            "json_valid_rate": round(n_valid_json / n_req, 6),
            "total_emitted_ids": tot_ids,
            "invalid_id_count": inv_ids,
            "invalid_id_rate": round(inv_ids / tot_ids, 6) if tot_ids > 0 else 0.0,
            "unsupported_value_count": unsup_vals,
            "unsupported_value_rate": round(unsup_vals / tot_ids, 6) if tot_ids > 0 else 0.0,
            "negative_group_count": len(neg_reqs),
            "negative_group_fp_count": neg_fp_reqs,
            "negative_group_fp_rate": round(neg_fp_reqs / len(neg_reqs), 6) if neg_reqs else 0.0,
        }

    total_gold_all = loc_tp + loc_fn
    assert f_loc_tp == loc_tp, f"1-to-1 field alignment mismatch: {f_loc_tp} != {loc_tp}"
    field_1to1 = {
        "aligned_loc_tp": f_loc_tp,
        "total_gold": total_gold_all,
        "total_preds": total_preds_all,
        "all3_non_null_pred_rate": round(total_preds_all3_non_null / total_preds_all, 6) if total_preds_all else 0.0,
        "conditional_on_loc_tp": {
            "model_strict": round(f_m_s / f_loc_tp, 6) if f_loc_tp else 0.0,
            "model_relaxed": round(f_m_r / f_loc_tp, 6) if f_loc_tp else 0.0,
            "test_dataset_strict": round(f_d_s / f_loc_tp, 6) if f_loc_tp else 0.0,
            "test_dataset_relaxed": round(f_d_r / f_loc_tp, 6) if f_loc_tp else 0.0,
            "metric_strict": round(f_met_s / f_loc_tp, 6) if f_loc_tp else 0.0,
            "metric_relaxed": round(f_met_r / f_loc_tp, 6) if f_loc_tp else 0.0,
            "all3_strict": round(f_all3_s / f_loc_tp, 6) if f_loc_tp else 0.0,
            "all3_relaxed": round(f_all3_r / f_loc_tp, 6) if f_loc_tp else 0.0,
        },
        "end_to_end_recall_over_all_gold": {
            "model_strict": round(f_m_s / total_gold_all, 6) if total_gold_all else 0.0,
            "model_relaxed": round(f_m_r / total_gold_all, 6) if total_gold_all else 0.0,
            "test_dataset_strict": round(f_d_s / total_gold_all, 6) if total_gold_all else 0.0,
            "test_dataset_relaxed": round(f_d_r / total_gold_all, 6) if total_gold_all else 0.0,
            "metric_strict": round(f_met_s / total_gold_all, 6) if total_gold_all else 0.0,
            "metric_relaxed": round(f_met_r / total_gold_all, 6) if total_gold_all else 0.0,
            "all3_strict": round(f_all3_s / total_gold_all, 6) if total_gold_all else 0.0,
            "all3_relaxed": round(f_all3_r / total_gold_all, 6) if total_gold_all else 0.0,
        },
        "counts": {
            "model_strict": f_m_s, "model_relaxed": f_m_r,
            "test_dataset_strict": f_d_s, "test_dataset_relaxed": f_d_r,
            "metric_strict": f_met_s, "metric_relaxed": f_met_r,
            "all3_strict": f_all3_s, "all3_relaxed": f_all3_r,
        },
    }

    table_fp_breakdown = {
        "zero_gold_tables_total": zero_gold_tables_total,
        "zero_gold_tables_with_fp": zero_gold_tables_with_fp,
        "zero_gold_tables_pred_count": zero_gold_tables_pred_count,
        "nonzero_gold_tables_total": nonzero_gold_tables_total,
        "nonzero_gold_tables_loc_fp": nonzero_gold_tables_loc_fp,
    }

    return {
        "strict_full_record": compute_prf(strict_tp, strict_fp, strict_fn),
        "relaxed_full_record": compute_prf(relaxed_tp, relaxed_fp, relaxed_fn),
        "evidence_grounded_full_record": compute_prf(ev_full_tp, ev_full_fp, ev_full_fn),
        "evidence_localization": compute_prf(loc_tp, loc_fp, loc_fn),
        "field_1to1_alignment": field_1to1,
        "table_fp_breakdown": table_fp_breakdown,
        "duplicate_value_localization": {
            "hit": dup_loc_hit,
            "total": dup_loc_total,
            "recall": round(dup_loc_hit / dup_loc_total, 6) if dup_loc_total > 0 else 0.0,
        },
        "paper_macro": {
            "n_papers": len(per_paper),
            "strict_f1_mean": round(macro_paper_strict, 6),
            "relaxed_f1_mean": round(macro_paper_relaxed, 6),
        },
        "request_diagnostics": req_diag,
        "per_paper": per_paper,
        "per_table": per_table,
    }
