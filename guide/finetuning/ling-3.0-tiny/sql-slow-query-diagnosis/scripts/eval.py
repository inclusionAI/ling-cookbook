"""按测试集从零开始的行号对齐两组预测，输出 Markdown 对比表。"""
import argparse
import json
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from common import FIELDS, ROOT, read_jsonl
from generate_dataset import CATEGORIES


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 存在重复键")
    return obj


def reject_constant(value):
    raise ValueError(f"JSON 不允许 {value}")


def parse(raw):
    if not isinstance(raw, str):
        return None
    try:
        start = raw.find('{')
        depth = 0; end = None
        for i in range(start, len(raw)):
            if raw[i] == '{': depth += 1
            elif raw[i] == '}':
                depth -= 1
                if depth == 0: end = i + 1; break
        if start < 0 or end is None: return None
        obj = json.loads(raw[start:end], object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) and set(obj) == set(FIELDS) else None


def index_columns(sql):
    # 忽略表名、索引名、大小写和反引号，联合索引保留列顺序
    if not isinstance(sql, str):
        return ()
    match = re.search(r"\b(?:INDEX|KEY)\b[^();]*\(([^()]+)\)\s*;?\s*$", sql, re.I)
    if not match:
        return ()
    return tuple(col.strip().strip("`").lower() for col in match[1].split(","))


def evaluate(gold, path):
    outputs = {}
    for row in read_jsonl(path):
        idx = row["id"]
        if type(idx) is not int or not 0 <= idx < len(gold) or idx in outputs:
            raise ValueError(f"{path} 中的 id 重复或越界：{idx}")
        outputs[idx] = parse(row.get("raw_output"))

    actual, predicted = [], []
    valid = hits = indexes = false_alarms = healthy = 0
    for idx, target in enumerate(gold):
        pred = outputs.get(idx)  # 缺行也保留在分母中
        valid += pred is not None
        pred = pred or {}
        actual.append(target["category"])
        label = pred.get("category")
        predicted.append(label if isinstance(label, str) and label in CATEGORIES else "__parse_error__")
        if target["recommended_index"] is not None:
            indexes += 1
            cols = index_columns(target["recommended_index"])
            if not cols:
                raise ValueError(f"无法提取第 {idx} 条标准索引列")
            hits += cols == index_columns(pred.get("recommended_index"))
        if target["category"] == "healthy":
            healthy += 1
            false_alarms += pred.get("is_slow_query") is True  # 仅显式报警算误报
    return {
        "JSON 严格解析率": valid / len(gold),
        "11 类 Accuracy": accuracy_score(actual, predicted),
        "11 类 Macro F1": f1_score(actual, predicted, labels=CATEGORIES, average="macro", zero_division=0),
        "索引建议命中率": hits / indexes if indexes else None,
        "healthy 误报率": false_alarms / healthy if healthy else None,
    }


def percent(value):
    return "N/A" if value is None else f"{value:.2%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/baseline_preds.jsonl")
    parser.add_argument("--finetuned", type=Path, default=ROOT / "outputs/finetuned_preds.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data/test.jsonl")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    gold = [json.loads(row["assistant"]) for row in read_jsonl(args.gold)]
    if not gold:
        parser.error("测试集为空")
    base = evaluate(gold, args.baseline)
    tuned = evaluate(gold, args.finetuned)
    lines = ["| 指标 | Baseline | LoRA |", "|---|---:|---:|"]
    for metric in base:
        lines.append(f"| {metric} | {percent(base[metric])} | {percent(tuned[metric])} |")
    table = "\n".join(lines) + "\n"
    print(table, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
