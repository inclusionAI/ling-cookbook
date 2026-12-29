#!/usr/bin/env python3
"""Score base/LoRA predictions for the support-ticket triage recipe.

Standard library only: this module is intentionally importable on CPU machines
without PyTorch so that tests and report post-processing stay cheap.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("intent", "urgency", "order_id", "category", "route", "need_human")
ENUMS = {
    "intent": ("退款", "退货", "换货", "物流查询", "发票", "账户", "投诉", "咨询"),
    "urgency": ("低", "中", "高"),
    "category": ("服饰", "数码", "家电", "美妆", "食品", "家居", "其他"),
    "route": ("售后组", "物流组", "财务组", "账户组", "投诉升级组", "售前组"),
}
ORDER_RE = re.compile(r"^ORD-(\d{4})-?(\d{6})$", re.IGNORECASE)
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_no}: invalid JSONL: {error}") from error
    return rows


def normalize_order_id(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    text = value.strip().upper().replace(" ", "")
    if text in {"", "NULL", "NONE", "N/A", "无"}:
        return None
    match = ORDER_RE.match(text)
    if match:
        return f"ORD-{match.group(1)}-{match.group(2)}"
    return text


def extract_json_object(raw: str) -> tuple[dict | None, str | None]:
    """Parse the leading JSON object from model output.

    Models sometimes wrap JSON in a markdown fence despite the prompt. We
    accept a leading fenced block or a raw object, but do not search for an
    object embedded in arbitrary prose.
    """
    if not isinstance(raw, str):
        return None, "raw output is not a string"
    text = raw.strip()
    text = FENCE_RE.sub("", text).strip()
    start = text.find("{")
    if start != 0:
        return None, "output does not start with a JSON object"
    try:
        value, end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as error:
        return None, f"invalid JSON: {error.msg}"
    trailing = text[end:].strip()
    if trailing:
        return None, "trailing content after JSON object"
    if not isinstance(value, dict):
        return None, "top-level JSON is not an object"
    return value, None


def schema_errors(pred: dict) -> list[str]:
    errors = []
    if set(pred) != set(FIELDS):
        missing = sorted(set(FIELDS) - set(pred))
        extra = sorted(set(pred) - set(FIELDS))
        if missing:
            errors.append(f"missing keys: {missing}")
        if extra:
            errors.append(f"extra keys: {extra}")
    for key, allowed in ENUMS.items():
        if key in pred and pred[key] not in allowed:
            errors.append(f"invalid {key}: {pred[key]!r}")
    if "order_id" in pred:
        value = pred["order_id"]
        if value is not None and not isinstance(value, str):
            errors.append("order_id must be string or null")
    if "need_human" in pred and not isinstance(pred["need_human"], bool):
        errors.append("need_human must be boolean")
    return errors


def normalize_field(key: str, value):
    if key == "order_id":
        return normalize_order_id(value)
    if key == "need_human":
        return value if isinstance(value, bool) else None
    if isinstance(value, str):
        return value.strip()
    return value


def score_row(expected: dict, raw: str) -> dict:
    parsed, parse_error = extract_json_object(raw)
    record = {
        "valid_json": int(parsed is not None),
        "schema_valid": 0,
        "exact_match": 0,
        "parse_error": parse_error,
        "field_correct": {key: 0 for key in FIELDS},
        "errors": [],
    }
    if parsed is None:
        record["errors"] = [parse_error or "parse error"]
        return record
    errors = schema_errors(parsed)
    if errors:
        record["errors"] = errors
        return record
    record["schema_valid"] = 1
    all_ok = True
    for key in FIELDS:
        ok = normalize_field(key, parsed[key]) == normalize_field(key, expected[key])
        record["field_correct"][key] = int(ok)
        all_ok = all_ok and ok
    record["exact_match"] = int(all_ok)
    return record


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def aggregate(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        raise ValueError("cannot aggregate empty records")
    field_acc = {
        key: sum(r["field_correct"][key] for r in records) / n for key in FIELDS
    }
    per_intent = defaultdict(list)
    for record in records:
        per_intent[record["intent"]].append(record)
    return {
        "n": n,
        "valid_json_rate": sum(r["valid_json"] for r in records) / n,
        "schema_valid_rate": sum(r["schema_valid"] for r in records) / n,
        "exact_match_rate": sum(r["exact_match"] for r in records) / n,
        "field_accuracy": field_acc,
        "mean_field_accuracy": sum(field_acc.values()) / len(FIELDS),
        "by_intent": {
            key: {
                "n": len(items),
                "exact_match_rate": sum(r["exact_match"] for r in items) / len(items),
                "schema_valid_rate": sum(r["schema_valid"] for r in items) / len(items),
            }
            for key, items in sorted(per_intent.items())
        },
        "parse_error_counts": dict(Counter(
            (r["parse_error"] or "; ".join(r["errors"])).split(":")[0]
            for r in records if not r["schema_valid"]
        )),
    }


def evaluate_predictions(data_rows: list[dict], prediction_rows: list[dict]) -> dict:
    expected_by_id = {row["id"]: row for row in data_rows}
    pred_by_id = {}
    for row in prediction_rows:
        if row["id"] in pred_by_id:
            raise ValueError(f"duplicate prediction id: {row['id']}")
        pred_by_id[row["id"]] = row
    if set(pred_by_id) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(pred_by_id))[:5]
        extra = sorted(set(pred_by_id) - set(expected_by_id))[:5]
        raise ValueError(f"prediction ids do not match dataset (missing={missing}, extra={extra})")

    records = []
    for row in data_rows:
        prediction = pred_by_id[row["id"]]
        record = score_row(row["expected"], prediction.get("raw", ""))
        record.update({
            "id": row["id"],
            "intent": row["expected"]["intent"],
            "urgency": row["expected"]["urgency"],
            "raw": prediction.get("raw", ""),
            "elapsed_s": prediction.get("elapsed_s"),
        })
        records.append(record)
    report = aggregate(records)
    report["mean_elapsed_s"] = (
        sum(r["elapsed_s"] for r in records if isinstance(r.get("elapsed_s"), (int, float)))
        / max(1, sum(1 for r in records if isinstance(r.get("elapsed_s"), (int, float))))
    )
    report["per_case"] = records
    return report


def compact_report(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "per_case"}


def compare_reports(base: dict, adapter: dict, min_valid_json: float = 0.99) -> dict:
    keys = ("exact_match_rate", "mean_field_accuracy", "schema_valid_rate", "valid_json_rate")
    delta = {key: adapter[key] - base[key] for key in keys}
    delta["field_accuracy"] = {
        field: adapter["field_accuracy"][field] - base["field_accuracy"][field] for field in FIELDS
    }
    acceptance = {
        "exact_match_improves": adapter["exact_match_rate"] > base["exact_match_rate"],
        "schema_valid_at_least_threshold": adapter["schema_valid_rate"] >= min_valid_json,
        "order_id_accuracy_not_regressed": (
            adapter["field_accuracy"]["order_id"] >= base["field_accuracy"]["order_id"]
        ),
        "need_human_accuracy_not_regressed": (
            adapter["field_accuracy"]["need_human"] >= base["field_accuracy"]["need_human"]
        ),
    }
    acceptance["all_passed"] = all(acceptance.values())
    return {"base": compact_report(base), "adapter": compact_report(adapter),
            "delta": delta, "acceptance": acceptance}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="test.jsonl with expected labels")
    parser.add_argument("--base", type=Path, required=True, help="base model predictions jsonl")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter predictions jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data_rows = load_jsonl(args.data)
    base_report = evaluate_predictions(data_rows, load_jsonl(args.base))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "base-report.json").write_text(
        json.dumps(base_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("BASE", json.dumps(compact_report(base_report), ensure_ascii=False, indent=2))

    if args.adapter:
        adapter_report = evaluate_predictions(data_rows, load_jsonl(args.adapter))
        (args.output_dir / "adapter-report.json").write_text(
            json.dumps(adapter_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        comparison = compare_reports(base_report, adapter_report)
        (args.output_dir / "comparison.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("ADAPTER", json.dumps(compact_report(adapter_report), ensure_ascii=False, indent=2))
        print("COMPARISON", json.dumps(comparison["acceptance"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
