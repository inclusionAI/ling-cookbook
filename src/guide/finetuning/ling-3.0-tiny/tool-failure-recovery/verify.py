"""Replay recorded decisions on CPU using only the Python standard library."""
import csv
import math
from pathlib import Path

from recovery import cases, evaluate

RESULTS = Path(__file__).parent / "results"


def load_rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    predictions = load_rows("predictions.csv")
    metrics = {(r["split"], r["group"]): r for r in load_rows("metrics.csv")}
    for split in ("dev", "test"):
        inputs = list(cases(split))
        rows = [row for row in predictions if row["split"] == split]
        for i, (case, row) in enumerate(zip(inputs, rows, strict=True)):
            if int(row["id"]) != i or row["expected"] != case.target():
                raise ValueError(f"{split} row {i}: case mismatch")
        for group in ("base", "prompt", "lora"):
            actions = {case: row[group] for case, row in zip(inputs, rows)}
            if not set(actions.values()) <= set("ABCDE"):
                raise ValueError(f"{group}: invalid action")
            scores, _ = evaluate(split, actions.__getitem__)
            total = sum(int(row[f"{group}_tokens"]) + 1 for row in rows)
            scores["mean_decision_tokens"] = total / len(rows)
            for key, value in scores.items():
                expected = float(metrics[split, group][key])
                if not math.isclose(value, expected, abs_tol=1e-10):
                    raise ValueError(f"{split}/{group} {key}: {value} vs {expected}")
            print(f"{split:4} {group:6}  accuracy={scores['accuracy']:.2%}  "
                  f"macro_f1={scores['macro_f1']:.3f}  "
                  f"timeout_success={scores['timeout_success']:.2%}")


if __name__ == "__main__":
    main()
