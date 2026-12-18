"""Compare two routing models on exactly the same held-out campus tickets."""

import argparse
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

from build_data import LABELS

LETTERS = tuple(sorted(LABELS))
KINDS = {"direct": "直接描述", "context": "含干扰信息"}
DRAWS, SEED = 10000, 42


def metrics(gold, pred):
    """Return fractions; a class with no true or predicted examples has F1 zero."""
    if not gold or len(gold) != len(pred):
        raise ValueError("Expected non-empty, equal-length lists")
    matrix = {a: dict.fromkeys(LETTERS, 0) for a in LETTERS}
    for a, b in zip(gold, pred):
        if a not in LETTERS or b not in LETTERS:
            raise ValueError(f"Unknown label: {a!r} or {b!r}")
        matrix[a][b] += 1

    classes = {}
    for a in LETTERS:
        tp = matrix[a][a]
        n = sum(matrix[a].values())
        predicted = sum(row[a] for row in matrix.values())
        classes[a] = {
            "n": n,
            "precision": tp / max(predicted, 1),
            "recall": tp / max(n, 1),
            "f1": 2 * tp / max(n + predicted, 1),
        }
    correct = sum(matrix[a][a] for a in LETTERS)
    return {
        "n": len(gold),
        "correct": correct,
        "accuracy": correct / len(gold),
        "macro_f1": math.fsum(c["f1"] for c in classes.values()) / len(classes),
        "per_label": classes,
        "confusion": matrix,
    }


def read_index(path):
    rows = {}
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip() or key in rows:
            raise ValueError(f"{path}:{i} duplicate or invalid id {key!r}")
        rows[key] = row
    if not rows:
        raise ValueError(f"Empty file: {path}")
    return rows


def load_pairs(test, predictions, *, contrast=False):
    truth, outputs = read_index(test), read_index(predictions)
    if truth.keys() != outputs.keys():
        raise ValueError(f"Unmatched ids: {sorted(truth.keys() ^ outputs.keys())}")
    pairs = []
    for key, row in truth.items():
        if (
            row.get("label") not in LETTERS
            or not isinstance(row.get("text"), str)
            or not row["text"].strip()
        ):
            raise ValueError(f"{key}: invalid label or ticket text")
        if contrast:
            if type(row.get("pair")) is not int:
                raise ValueError(f"{key}: missing pair ID")
        elif row.get("kind") not in KINDS or any(
            not isinstance(row.get(k), str) or not row[k].strip() for k in ("family", "template")
        ):
            raise ValueError(f"{key}: malformed test row")
        out = outputs[key]
        pair = row.copy()
        for model in ("base", "tuned"):
            scores = out.get(model + "_scores")
            if (
                not isinstance(scores, list)
                or len(scores) != len(LETTERS)
                or any(type(s) not in (int, float) or not math.isfinite(s) for s in scores)
            ):
                raise ValueError(f"{key}: expected six finite {model} logits")
            if out.get(model) != LETTERS[scores.index(max(scores))]:
                raise ValueError(f"{key}: {model} does not match first argmax")
            pair[model] = out[model]
        pairs.append(pair)
    return pairs


def compare(rows):
    gold = [r["label"] for r in rows]
    result = {m: metrics(gold, [r[m] for r in rows]) for m in ("base", "tuned")}
    for name in ("accuracy", "macro_f1"):
        result[name + "_delta"] = result["tuned"][name] - result["base"][name]
    return result


def change(row):
    return (row["tuned"] == row["label"]) - (row["base"] == row["label"])


def paired(rows):
    # Preserve the two models' pairing and sample entire case families within labels.
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["label"]][r["family"]].append(change(r))
    strata = [[(sum(v), len(v)) for v in cases.values()] for cases in groups.values()]
    rng = random.Random(SEED)
    deltas = []
    for _ in range(DRAWS):
        gain = n = 0
        for cases in strata:
            for diff, size in rng.choices(cases, k=len(cases)):
                gain += diff
                n += size
        deltas.append(gain / n)
    deltas.sort()
    return {
        "wins": sum(change(r) == 1 for r in rows),
        "losses": sum(change(r) == -1 for r in rows),
        "families": sum(map(len, strata)),
        "draws": DRAWS,
        "seed": SEED,
        "accuracy_delta_ci95": [deltas[DRAWS // 40], deltas[-DRAWS // 40 - 1]],
    }


def markdown(rows, summary, args):
    p = summary["paired"]
    lo, hi = p["accuracy_delta_ci95"]
    lines = [
        "# 校园 IT 工单分派评测",
        "",
        (
            f"两次预测使用同一批 {len(rows)} 条合成测试工单，覆盖 {p['families']} 个问题族。"
            "每次只在六个队列字母中选择得分最高的一个，同分时按 A 到 F 的顺序取首项。"
        ),
        "",
        "| 样本 | 条数 | 原模型答对 | 微调后答对 | 准确率变化（百分点） | 原模型宏 F1 | 微调后宏 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in [("全部", summary)] + [
        (KINDS[k], v) for k, v in summary["by_kind"].items()
    ]:
        b, t = result["base"], result["tuned"]
        lines.append(
            f"| {name} | {b['n']} | {b['correct']}（{b['accuracy']:.2%}）"
            f" | {t['correct']}（{t['accuracy']:.2%}） | {100 * result['accuracy_delta']:+.2f}"
            f" | {b['macro_f1']:.4f} | {t['macro_f1']:.4f} |"
        )
    lines += [
        "",
        (
            f"微调纠正了 {p['wins']} 条原先分错的工单，也将 {p['losses']} 条原先正确的工单分错。"
            f"准确率差值的 95% 配对自助法区间为 [{100 * lo:+.2f}, {100 * hi:+.2f}] 个百分点。"
            f"在各队列内按问题族有放回重抽 {p['draws']:,} 次，每次保留同族全部工单及两套预测，取差值的 2.5% 和 97.5% 分位数。"
            "每个队列的问题族有限，区间只反映本批合成工单上的波动，无法推断真实校园流量下的效果。"
        ),
        "",
        "## 各队列表现",
        "",
        "召回率表示本应分给该队列的工单中分派正确的比例。宏 F1 对六个队列的 F1 等权平均。",
        "",
        "| 队列 | 条数 | 原模型召回率 | 微调后召回率 | 原模型 F1 | 微调后 F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for letter in LETTERS:
        b, t = (summary[m]["per_label"][letter] for m in ("base", "tuned"))
        lines.append(
            f"| {letter} {LABELS[letter]} | {b['n']} | {b['recall']:.2%} | {t['recall']:.2%}"
            f" | {b['f1']:.4f} | {t['f1']:.4f} |"
        )

    lines += ["", "## 错分样例", "", "按测试集顺序，每种情况最多列出两条。", ""]
    for name, diff in [("纠正", 1), ("新增错误", -1), ("两次均错", 0)]:
        cases = [r for r in rows if change(r) == diff and (diff != 0 or r["base"] != r["label"])]
        for r in cases[:2]:
            lines.append(
                f"- **{name}** `{r['id']}`　{r['text']}。"
                f"应分到 {r['label']}，原模型选 {r['base']}，微调后选 {r['tuned']}。"
            )
        if not cases:
            lines.append(f"- {name} 0 条。")
    predictions = os.path.relpath(args.predictions, args.report.parent)
    stats = os.path.relpath(args.summary, args.report.parent)
    lines += [
        "",
        (
            f"可查看[逐条预测和原始得分](<{predictions}>)及"
            f"[完整指标和混淆矩阵](<{stats}>)。混淆矩阵的行是真实队列，列是预测队列。"
        ),
    ]
    return "\n".join(lines) + "\n"


def summary_for(rows):
    summary = compare(rows)
    summary["paired"] = paired(rows)
    summary["by_kind"] = {
        k: compare(sub) for k in KINDS if (sub := [r for r in rows if r["kind"] == k])
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--report", type=Path, default=Path("RESULTS.md"))
    args = parser.parse_args()
    rows = load_pairs(args.test, args.predictions)
    summary = summary_for(rows)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.report.write_text(markdown(rows, summary, args), encoding="utf-8")
    print(f"Accuracy {summary['base']['accuracy']:.2%} -> {summary['tuned']['accuracy']:.2%}")


if __name__ == "__main__":
    main()
