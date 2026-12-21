#!/usr/bin/env python3
"""Aggregate Paper2Data experiment results (A, B, C, A_autoscan, C_autoscan).

Produces TWO cleanly separated artifacts:
1. `public_eval_summary.json` (sanitized aggregate metrics only — ZERO upstream table/gold
   text snippets, safe for redistribution in ling-cookbook PRs).
2. `local_audit_report.json` (includes representative error cases for local author auditing;
   NOT redistributed in PR).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.evaluator import record_matches


def load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_arm(m: Dict[str, Any]) -> Dict[str, Any]:
    diag = m.get("request_diagnostics", {})
    rt = m.get("runtime", {})
    f11 = m.get("field_1to1_alignment", {})
    cond = f11.get("conditional_on_loc_tp", {})
    e2e = f11.get("end_to_end_recall_over_all_gold", {})
    tfp = m.get("table_fp_breakdown", {})
    return {
        "arm": m.get("arm"),
        "strict_tp": m["strict_full_record"]["tp"],
        "strict_fp": m["strict_full_record"]["fp"],
        "strict_fn": m["strict_full_record"]["fn"],
        "strict_f1": round(m["strict_full_record"]["f1"] * 100, 2),
        "strict_p": round(m["strict_full_record"]["precision"] * 100, 2),
        "strict_r": round(m["strict_full_record"]["recall"] * 100, 2),
        "relaxed_f1": round(m["relaxed_full_record"]["f1"] * 100, 2),
        "evidence_grounded_tp": m["evidence_grounded_full_record"]["tp"],
        "evidence_grounded_f1": round(m["evidence_grounded_full_record"]["f1"] * 100, 2),
        "localization_tp": m["evidence_localization"]["tp"],
        "localization_fp": m["evidence_localization"]["fp"],
        "localization_fn": m["evidence_localization"]["fn"],
        "localization_f1": round(m["evidence_localization"]["f1"] * 100, 2),
        "dup_val_loc_recall": round(m["duplicate_value_localization"]["recall"] * 100, 2),
        "dup_val_loc_hit": f"{m['duplicate_value_localization']['hit']}/{m['duplicate_value_localization']['total']}",
        "paper_macro_strict_f1": round(m["paper_macro"]["strict_f1_mean"] * 100, 2),
        "paper_macro_relaxed_f1": round(m["paper_macro"]["relaxed_f1_mean"] * 100, 2),
        "strict_json_and_id_pass_rate": round(diag.get("json_valid_rate", 0.0) * 100, 2),
        "all3_non_null_pred_rate": round(f11.get("all3_non_null_pred_rate", 0.0) * 100, 2),
        "invalid_id_rate": round(diag.get("invalid_id_rate", 0.0) * 100, 2),
        "unsupported_val_rate": round(diag.get("unsupported_value_rate", 0.0) * 100, 2),
        "neg_group_fp_rate": round(diag.get("negative_group_fp_rate", 0.0) * 100, 2),
        "neg_group_fp_ratio": f"{diag.get('negative_group_fp_count', 0)}/{diag.get('negative_group_count', 0)}",
        "zero_gold_tables_with_fp": f"{tfp.get('zero_gold_tables_with_fp', 0)}/{tfp.get('zero_gold_tables_total', 0)}",
        "zero_gold_tables_pred_count": tfp.get("zero_gold_tables_pred_count", 0),
        "nonzero_gold_tables_loc_fp": tfp.get("nonzero_gold_tables_loc_fp", 0),
        "field_1to1_cond_relaxed": {
            "aligned_loc_tp": f11.get("aligned_loc_tp", 0),
            "model": round(cond.get("model_relaxed", 0.0) * 100, 2),
            "test_dataset": round(cond.get("test_dataset_relaxed", 0.0) * 100, 2),
            "metric": round(cond.get("metric_relaxed", 0.0) * 100, 2),
            "all3": round(cond.get("all3_relaxed", 0.0) * 100, 2),
        },
        "field_1to1_e2e_recall_relaxed": {
            "total_gold": f11.get("total_gold", 0),
            "model": round(e2e.get("model_relaxed", 0.0) * 100, 2),
            "test_dataset": round(e2e.get("test_dataset_relaxed", 0.0) * 100, 2),
            "metric": round(e2e.get("metric_relaxed", 0.0) * 100, 2),
            "all3": round(e2e.get("all3_relaxed", 0.0) * 100, 2),
        },
        "per_table_lat_median_s": rt.get("per_table_latency_median_sec"),
        "per_table_lat_p95_s": rt.get("per_table_latency_p95_sec"),
        "generation_wall_sec": rt.get("generation_wall_sec"),
        "batch_size_target": rt.get("batch_size"),
        "batches_at_target_bs": rt.get("batches_at_target_bs"),
        "batches_fallback_bs1": rt.get("batches_fallback_bs1"),
        "input_tokens_median": rt.get("input_tokens_median"),
        "max_new_tokens_truncation_count": rt.get("max_new_tokens_truncation_count"),
        "invalid_json_at_truncation_count": rt.get("invalid_json_at_truncation_count"),
        "peak_vram_alloc_gb": rt.get("peak_vram_alloc_gb"),
        "requests": rt.get("requests_evaluated"),
    }


def paired_paper_bootstrap(
    m_c: Dict[str, Any],
    m_base: Dict[str, Any],
    metric_key: str = "strict",
    n_resamples: int = 10000,
    seed: int = 42,
    exclude_papers: Optional[set] = None,
) -> Dict[str, Any]:
    """Paired cluster bootstrap over independent papers (10,000 resamples, Random(42))."""
    papers = sorted(
        pid for pid in m_c["per_paper"].keys() if pid in m_base["per_paper"] and (not exclude_papers or pid not in exclude_papers)
    )
    rng = random.Random(seed)
    c_stats = {pid: m_c["per_paper"][pid][metric_key] for pid in papers}
    b_stats = {pid: m_base["per_paper"][pid][metric_key] for pid in papers}

    def micro_f1(selected, stats):
        tp = sum(stats[p]["tp"] for p in selected)
        fp = sum(stats[p]["fp"] for p in selected)
        fn = sum(stats[p]["fn"] for p in selected)
        return (2 * tp / (2 * tp + fp + fn)) * 100.0 if (2 * tp + fp + fn) else 0.0

    obs = micro_f1(papers, c_stats) - micro_f1(papers, b_stats)
    diffs = []
    k = len(papers)
    for _ in range(n_resamples):
        sample = [papers[rng.randrange(k)] for _ in range(k)]
        diffs.append(micro_f1(sample, c_stats) - micro_f1(sample, b_stats))
    diffs.sort()
    lo = diffs[int(0.025 * n_resamples)]
    hi = diffs[int(0.975 * n_resamples)]
    return {
        "n_papers": k,
        "observed_delta_pp": round(obs, 2),
        "bootstrap_ci95_pp": [round(lo, 2), round(hi, 2)],
        "n_resamples": n_resamples,
        "seed": seed,
    }


def extract_error_cases(
    gold_file: Path,
    extracted_jsonl: Path,
    max_cases: int = 15,
) -> Dict[str, List[Dict[str, Any]]]:
    gold_bundle = load_json(gold_file)
    preds_all = load_jsonl(extracted_jsonl)
    preds_by_tbl: Dict[str, List[Dict[str, Any]]] = {}
    for r in preds_all:
        preds_by_tbl.setdefault(r["table_id"], []).append(r)

    same_val_misassign = []
    field_mismatch_on_correct_span = []
    false_positives = []
    false_negatives = []

    for tid, golds in sorted(gold_bundle["table_golds"].items()):
        preds = preds_by_tbl.get(tid, [])
        gold_by_span = {tuple(g["char_span"]): g for g in golds}
        pred_by_span = {tuple(p["char_span"]): p for p in preds if p.get("char_span")}

        for p in preds:
            sp = tuple(p["char_span"]) if p.get("char_span") else None
            g = gold_by_span.get(sp) if sp else None
            if g is None:
                if len(false_positives) < max_cases:
                    false_positives.append({"table_id": tid, "pred": p})
            else:
                if not record_matches(p, g, mode="strict", require_span=True):
                    matched_other = any(
                        record_matches(p, g2, mode="strict", require_span=False) and tuple(g2["char_span"]) != sp
                        for g2 in golds
                    )
                    item = {
                        "table_id": tid,
                        "char_span": list(sp),
                        "value_raw": p["value_raw"],
                        "pred": {k: p.get(k) for k in ("model", "test_dataset", "metric", "evidence_id")},
                        "gold": {
                            "model_aliases": g["model_aliases"],
                            "test_dataset_aliases": g["test_dataset_aliases"],
                            "metric_aliases": g["metric_aliases"],
                        },
                    }
                    if matched_other and len(same_val_misassign) < max_cases:
                        same_val_misassign.append(item)
                    elif len(field_mismatch_on_correct_span) < max_cases:
                        field_mismatch_on_correct_span.append(item)

        for sp, g in gold_by_span.items():
            if sp not in pred_by_span and len(false_negatives) < max_cases:
                false_negatives.append(
                    {
                        "table_id": tid,
                        "char_span": list(sp),
                        "value_raw": g["value_raw"],
                        "gold_model": g["model_aliases"][:2],
                        "gold_dataset": g["test_dataset_aliases"][:2],
                        "gold_metric": g["metric_aliases"][:2],
                    }
                )

    return {
        "same_value_misassignment": same_val_misassign,
        "field_mismatch_on_correct_span": field_mismatch_on_correct_span,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _pair_delta(hi: Dict[str, Any], lo: Dict[str, Any]) -> Dict[str, float]:
    keys = (
        "strict_f1",
        "relaxed_f1",
        "evidence_grounded_f1",
        "localization_f1",
        "dup_val_loc_recall",
        "paper_macro_strict_f1",
        "strict_json_and_id_pass_rate",
        "neg_group_fp_rate",
    )
    return {k: round(hi[k] - lo[k], 2) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--gold-file", type=Path, required=True)
    ap.add_argument("--manifest-file", type=Path, default=None)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["A_base_zs", "B_base_fs", "C_lora_fixed", "A_base_autoscan", "C_lora_autoscan"],
    )
    ap.add_argument("--out-file", type=Path, required=True, help="Local audit report path (includes error examples)")
    ap.add_argument("--public-out-file", type=Path, default=None, help="Sanitized PR-safe aggregate summary path")
    args = ap.parse_args()

    loaded = {}
    table_rows = []
    summaries = {}
    for arm in args.arms:
        mp = args.eval_dir / f"{arm}_metrics.json"
        if mp.exists():
            m = load_json(mp)
            loaded[arm] = m
            s = summarize_arm(m)
            summaries[arm] = s
            table_rows.append(s)

    # Compute Always-Predict-All analytical localization baselines if manifest provided
    always_all_loc = {}
    if args.manifest_file and args.manifest_file.exists():
        man = load_json(args.manifest_file)
        for mode in ("fixed", "auto_scan"):
            st = man.get("splits", {}).get("test", {}).get(mode)
            if st:
                hits = st["gold_result_hits"]
                cands = st["total_candidates"]
                tot_g = st["total_gold_results"]
                always_all_loc[mode] = {
                    "formula": "2 * gold_hits / (total_candidates + total_gold_results)",
                    "gold_hits": hits,
                    "total_candidates": cands,
                    "total_gold_results": tot_g,
                    "localization_f1_pct": round(2.0 * hits / (cands + tot_g) * 100.0, 2),
                }

    deltas = {}
    bootstraps = {}
    sensitivity_no_00044 = {}

    comparisons = [
        ("C_fixed_minus_A_fixed", "C_lora_fixed", "A_base_zs"),
        ("C_fixed_minus_B_fixed", "C_lora_fixed", "B_base_fs"),
        ("C_autoscan_minus_A_autoscan", "C_lora_autoscan", "A_base_autoscan"),
    ]
    for label, hi_arm, lo_arm in comparisons:
        if hi_arm in loaded and lo_arm in loaded:
            deltas[label] = _pair_delta(summaries[hi_arm], summaries[lo_arm])
            bootstraps[label] = {
                "strict_f1": paired_paper_bootstrap(loaded[hi_arm], loaded[lo_arm], metric_key="strict"),
                "relaxed_f1": paired_paper_bootstrap(loaded[hi_arm], loaded[lo_arm], metric_key="relaxed"),
            }
            sensitivity_no_00044[label] = {
                "strict_f1": paired_paper_bootstrap(
                    loaded[hi_arm], loaded[lo_arm], metric_key="strict", exclude_papers={"2210.00044"}
                ),
                "relaxed_f1": paired_paper_bootstrap(
                    loaded[hi_arm], loaded[lo_arm], metric_key="relaxed", exclude_papers={"2210.00044"}
                ),
            }

    # Per-paper aggregate numeric comparison (sanitized — paper IDs and aggregate F1 only)
    per_paper_cmp = []
    ref_arm = next(iter(loaded.values()), None)
    if ref_arm:
        for pid in sorted(ref_arm["per_paper"].keys()):
            row: Dict[str, Any] = {
                "paper_id": pid,
                "tables": ref_arm["per_paper"][pid]["tables"],
                "n_gold": ref_arm["per_paper"][pid]["n_gold"],
            }
            for arm in args.arms:
                if arm in loaded and pid in loaded[arm]["per_paper"]:
                    row[f"{arm}_strict_f1"] = round(loaded[arm]["per_paper"][pid]["strict"]["f1"] * 100, 2)
                    row[f"{arm}_relaxed_f1"] = round(loaded[arm]["per_paper"][pid]["relaxed"]["f1"] * 100, 2)
            if "A_base_zs_strict_f1" in row and "C_lora_fixed_strict_f1" in row:
                row["C_minus_A_fixed_pp"] = round(row["C_lora_fixed_strict_f1"] - row["A_base_zs_strict_f1"], 2)
            if "B_base_fs_strict_f1" in row and "C_lora_fixed_strict_f1" in row:
                row["C_minus_B_fixed_pp"] = round(row["C_lora_fixed_strict_f1"] - row["B_base_fs_strict_f1"], 2)
            if "A_base_autoscan_strict_f1" in row and "C_lora_autoscan_strict_f1" in row:
                row["C_minus_A_autoscan_pp"] = round(row["C_lora_autoscan_strict_f1"] - row["A_base_autoscan_strict_f1"], 2)
            per_paper_cmp.append(row)

    public_report = {
        "always_predict_all_localization_baselines": always_all_loc,
        "summary_table": table_rows,
        "deltas_pp": deltas,
        "paired_paper_bootstrap_10k": bootstraps,
        "sensitivity_excluding_2210_00044_uniter_overlap": sensitivity_no_00044,
        "per_paper_comparison": per_paper_cmp,
    }

    if args.public_out_file:
        args.public_out_file.parent.mkdir(parents=True, exist_ok=True)
        args.public_out_file.write_text(json.dumps(public_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Local audit report (contains representative error examples — NOT for PR redistribution)
    errors = {}
    for arm in ("C_lora_fixed", "C_lora_autoscan", "A_base_autoscan"):
        ep = args.eval_dir / f"{arm}.jsonl"
        if ep.exists():
            errors[arm] = extract_error_cases(args.gold_file, ep, max_cases=15)

    local_report = {**public_report, "representative_errors_local_only": errors}
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(local_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"deltas_pp": deltas, "paired_paper_bootstrap_10k": bootstraps}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
