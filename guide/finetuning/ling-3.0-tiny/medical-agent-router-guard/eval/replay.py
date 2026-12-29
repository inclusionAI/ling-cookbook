"""CPU replay from pinned raw text. Never trust a serialized parsed answer or score."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cases import read_rows, regression
from eval.metrics import compute_metrics, record, timing
from prepare import COMMIT, SHA, encode, verify, verify_training_files


def replay_one(raw, test, selected):
    predictions = raw["predictions"]
    if len(predictions) != len(test):
        raise ValueError("Missing or extra predictions")
    full, subset = [], []
    for row, p in zip(test, predictions):
        if any(p[k] != row[k] for k in ("id", "stage", "source_suite", "expected")):
            raise ValueError(f"Mismatched archived prediction: {row['id']}")
        args = p["raw_output"], p["latency_ms"]
        full.append(record(row, *args))
        if row["id"] in selected:
            subset.append(record(selected[row["id"]], *args))
    scores = compute_metrics(full)
    if {k: v for k, v in scores.items() if k != "post_by_reason"} != raw["metrics"]:
        raise ValueError("Historical score discrepancy")
    latency = [r["latency_ms"] for r in full]
    return {"archive_135": scores, "regression_123": compute_metrics(subset),
            "archived_latency_ms": {"first": latency[0], "all": timing(latency),
                                    "excluding_first": timing(latency[1:])}}


def replay(root):
    test_path = root / "data/test_eval_135.jsonl"
    verify(test_path.name, test_path.read_bytes())
    test = read_rows(test_path)
    train, val = root / "data/train.jsonl", root / "data/val.jsonl"
    verify_training_files(train, val)
    kept, skipped = regression(test, read_rows(train) + read_rows(val))
    if len(kept) != 123 or encode(kept) != (root / "data/regression_123.jsonl").read_bytes():
        raise ValueError("Regression set mismatch. Run prepare.py in a fresh directory.")
    selected = {r["id"]: r for r in kept}
    result = {"source_commit": COMMIT, "exclusions": skipped}
    for name, file in (("base", "base_eval.json"), ("v1", "ft_eval.json")):
        raw = (root / "results" / file).read_bytes()
        verify(file, raw)
        result[name] = replay_one(json.loads(raw), test, selected)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/v1"))
    ap.add_argument("--out", type=Path, default=Path("runs/replay.json"))
    ap.add_argument("--v2-log", type=Path, help="Optional original 135-row v2 evaluation JSON")
    ap.add_argument("--check", type=Path, help="Compare against a published summary")
    args = ap.parse_args()
    report = replay(args.root)
    if args.check and json.loads(args.check.read_bytes()) != report:
        raise SystemExit("Published summary differs from replay")
    if args.v2_log:
        v2_data = args.v2_log.read_bytes()
        v2 = json.loads(v2_data)
        if not v2.get("adapter_dir") or hashlib.sha256(v2_data).hexdigest() in SHA.values():
            raise ValueError("Expected a separate v2 adapter run")
        test = read_rows(args.root / "data/test_eval_135.jsonl")
        selected = read_rows(args.root / "data/regression_123.jsonl")
        report["v2_supplement"] = replay_one(v2, test, {r["id"]: r for r in selected})
        report["v2_log_sha256"] = hashlib.sha256(v2_data).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for subset in ("archive_135", "regression_123"):
        for key in ("base", "v1", "v2_supplement"):
            if key not in report:
                continue
            d = report[key][subset]
            print(subset, key, "route / safety / guard F1 (%)",
                  d["router"]["macro_f1"], d["pre_safety"]["f1"], d["post_guard"]["f1"])
