"""Strict JSON parsing, evidence validation, source-span backfill, and CSV/JSONL export."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from paper2data.scanner import Candidate, compute_table_hash

MISSING_PLACEHOLDERS = {
    "",
    "xx",
    "none",
    "null",
    "n/a",
    "na",
    "unknown",
    "-",
    "--",
    "unspecified",
}


def clean_optional_field(val: Any) -> Optional[str]:
    """Convert missing placeholders to None; preserve non-empty strings."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return str(val)
    if not isinstance(val, str):
        return None
    s = re.sub(r"\s+", " ", val).strip()
    if s.lower() in MISSING_PLACEHOLDERS:
        return None
    return s


def parse_model_json(raw_text: str) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Parse raw model output strictly as JSON object with a list field `results`.

    Returns: (parsed_dict_or_None, strict_json_valid, error_reason)
    Note: Per v0.2 spec, markdown-fenced or prose-wrapped responses fail strict JSON check!
    """
    text = raw_text.strip()
    if not text:
        return None, False, "empty_response"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return None, False, f"json_decode_error: {e.msg}"
    if not isinstance(obj, dict):
        return None, False, "root_not_object"
    if "results" not in obj or not isinstance(obj["results"], list):
        return None, False, "missing_or_invalid_results_list"
    for idx, item in enumerate(obj["results"]):
        if not isinstance(item, dict):
            return None, False, f"result_item_{idx}_not_object"
        if "evidence_id" not in item or not isinstance(item["evidence_id"], str):
            return None, False, f"result_item_{idx}_missing_evidence_id"
    return obj, True, None


def backfill_group_predictions(
    raw_response: str,
    paper_id: str,
    table_id: str,
    table_code: str,
    target_candidates: Sequence[Candidate],
    dataset_version: str = "mltables@66e610d9",
) -> Dict[str, Any]:
    """Validate one group's JSON response and backfill `value_raw` from unmodified `table_code`.

    Rules (v0.2 Section 2 & 4.1):
    - Invalid JSON -> zero valid records, recorded in review queue.
    - Out-of-group or nonexistent `evidence_id` -> NEVER backfilled, counted as invalid ID.
    - Duplicate `evidence_id` within the same group -> first kept (marked if missing fields),
      duplicate flagged in review queue and also retained in raw_predictions if needed?
      Wait: per Section 6.2, duplicate predictions in evaluation count as FP; we keep an explicit
      `records` list of valid backfilled records AND track `invalid_id_count`, `duplicate_id_count`,
      and `review_items` for human inspection.
    """
    table_hash = compute_table_hash(table_code)
    cand_map: Dict[str, Candidate] = {c.evidence_id: c for c in target_candidates}

    parsed, json_valid, parse_err = parse_model_json(raw_response)
    review_items: List[Dict[str, Any]] = []
    exported_records: List[Dict[str, Any]] = []
    total_emitted_ids = 0
    invalid_id_count = 0
    duplicate_id_count = 0
    unsupported_value_count = 0

    if not json_valid or parsed is None:
        review_items.append(
            {
                "paper_id": paper_id,
                "table_id": table_id,
                "table_hash": table_hash,
                "issue": "invalid_json",
                "detail": parse_err,
                "raw_response": raw_response,
            }
        )
        return {
            "json_valid": False,
            "parse_error": parse_err,
            "records": [],
            "review_items": review_items,
            "total_emitted_ids": 0,
            "invalid_id_count": 0,
            "duplicate_id_count": 0,
            "unsupported_value_count": 0,
        }

    seen_ids = set()
    for item in parsed["results"]:
        total_emitted_ids += 1
        ev_id = str(item.get("evidence_id", "")).strip()
        model_name = clean_optional_field(item.get("model"))
        test_dataset = clean_optional_field(item.get("test_dataset"))
        metric = clean_optional_field(item.get("metric"))

        if ev_id not in cand_map:
            invalid_id_count += 1
            unsupported_value_count += 1
            review_items.append(
                {
                    "paper_id": paper_id,
                    "table_id": table_id,
                    "table_hash": table_hash,
                    "issue": "invalid_evidence_id",
                    "evidence_id": ev_id,
                    "item": item,
                }
            )
            continue

        cand = cand_map[ev_id]
        a, b = cand.char_span
        sliced = table_code[a:b]
        if sliced != cand.value_raw:
            # Should never happen if index is valid; refuse backfill and isolate
            unsupported_value_count += 1
            review_items.append(
                {
                    "paper_id": paper_id,
                    "table_id": table_id,
                    "table_hash": table_hash,
                    "issue": "span_mismatch",
                    "evidence_id": ev_id,
                    "expected": cand.value_raw,
                    "sliced": sliced,
                }
            )
            continue

        is_dup = ev_id in seen_ids
        seen_ids.add(ev_id)
        if is_dup:
            duplicate_id_count += 1

        missing_fields = [
            k
            for k, v in (("model", model_name), ("test_dataset", test_dataset), ("metric", metric))
            if v is None
        ]

        if is_dup:
            status = "duplicate_evidence_id"
        elif missing_fields:
            status = "source_matched_missing_field"
        else:
            status = "source_matched"

        rec = {
            "paper_id": paper_id,
            "table_id": table_id,
            "dataset_version": dataset_version,
            "table_hash": table_hash,
            "model": model_name,
            "test_dataset": test_dataset,
            "metric": metric,
            "value_raw": sliced,
            "evidence_id": ev_id,
            "char_span": [a, b],
            "status": status,
        }
        exported_records.append(rec)

        if is_dup or missing_fields:
            review_items.append(
                {
                    "paper_id": paper_id,
                    "table_id": table_id,
                    "table_hash": table_hash,
                    "issue": "duplicate_evidence_id" if is_dup else "missing_field",
                    "missing_fields": missing_fields,
                    "record": rec,
                }
            )

    return {
        "json_valid": True,
        "parse_error": None,
        "records": exported_records,
        "review_items": review_items,
        "total_emitted_ids": total_emitted_ids,
        "invalid_id_count": invalid_id_count,
        "duplicate_id_count": duplicate_id_count,
        "unsupported_value_count": unsupported_value_count,
    }


CSV_COLUMNS = [
    "paper_id",
    "table_id",
    "model",
    "test_dataset",
    "metric",
    "value_raw",
    "evidence_id",
    "char_start",
    "char_end",
    "status",
    "dataset_version",
    "table_hash",
]


def export_records(
    records: Sequence[Dict[str, Any]],
    review_items: Sequence[Dict[str, Any]],
    out_dir: Path,
    prefix: str = "extracted",
) -> Dict[str, str]:
    """Write JSONL records, flat CSV comparison table, and review queue JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{prefix}.jsonl"
    csv_path = out_dir / f"{prefix}.csv"
    review_path = out_dir / f"{prefix}_review.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            sp = r.get("char_span") or [None, None]
            writer.writerow(
                {
                    "paper_id": r.get("paper_id"),
                    "table_id": r.get("table_id"),
                    "model": "" if r.get("model") is None else r.get("model"),
                    "test_dataset": "" if r.get("test_dataset") is None else r.get("test_dataset"),
                    "metric": "" if r.get("metric") is None else r.get("metric"),
                    "value_raw": r.get("value_raw"),
                    "evidence_id": r.get("evidence_id"),
                    "char_start": sp[0],
                    "char_end": sp[1],
                    "status": r.get("status"),
                    "dataset_version": r.get("dataset_version"),
                    "table_hash": r.get("table_hash"),
                }
            )

    with review_path.open("w", encoding="utf-8") as f:
        for item in review_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "jsonl": str(jsonl_path),
        "csv": str(csv_path),
        "review": str(review_path),
    }
