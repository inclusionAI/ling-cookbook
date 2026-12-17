"""Render a self-contained, offline HTML report from the paired model predictions."""

import json
from pathlib import Path

from report import LABELS, compare, load_pairs, paired


def main():
    rows = load_pairs(Path("data/test.jsonl"), Path("results/predictions.jsonl"))
    summary = compare(rows)
    payload = {
        "labels": LABELS,
        "interval": paired(rows)["accuracy_delta_ci95"],
        "base": summary["base"]["macro_f1"],
        "tuned": summary["tuned"]["macro_f1"],
        "rows": [
            {k: row[k] for k in ("id", "kind", "text", "label", "base", "tuned")} for row in rows
        ],
    }
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = Path("explore.template.html").read_text(encoding="utf-8")
    Path("results/explore.html").write_text(page.replace("/*DATA*/", data), encoding="utf-8")


if __name__ == "__main__":
    main()
