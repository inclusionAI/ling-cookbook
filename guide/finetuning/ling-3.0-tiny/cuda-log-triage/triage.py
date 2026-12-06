"""Prompt, strict response validation and metrics shared by train and inference."""

import json

from data import CATEGORIES

SYSTEM = (
    "Classify the immediate training failure from the numbered log. Return only JSON with keys "
    "category and evidence_lines. Choose one category: "
    + ", ".join(CATEGORIES)
    + ". For a known cause cite one or two one-based line numbers that directly support it. "
    "For unknown use an empty evidence_lines array. Routine setup, previous failures and "
    "shutdown summaries are not evidence for the current failure."
)


def messages(log):
    numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(log.splitlines(), 1))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": numbered}]


def parse_answer(response, log):
    try:
        value = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict) or set(value) != {"category", "evidence_lines"}:
        return None
    category, lines = value["category"], value["evidence_lines"]
    if category not in CATEGORIES or not isinstance(lines, list):
        return None
    limit = len(log.splitlines())
    if any(type(line) is not int or not 1 <= line <= limit for line in lines):
        return None
    if len(set(lines)) != len(lines) or len(lines) > 2:
        return None
    if (category == "unknown" and lines) or (category != "unknown" and not lines):
        return None
    return value


def score(rows, responses):
    if not rows or len(rows) != len(responses):
        raise ValueError("Expected one response per nonempty evaluation row")
    predicted = [parse_answer(response, row["log"]) for row, response in zip(rows, responses, strict=True)]
    expected = [row["answer"] for row in rows]
    per_class = {}
    for category in CATEGORIES:
        support = sum(item["category"] == category for item in expected)
        count = sum(item is not None and item["category"] == category for item in predicted)
        matches = sum(
            actual is not None and actual["category"] == target["category"] == category
            for actual, target in zip(predicted, expected, strict=True)
        )
        per_class[category] = {"support": support, "f1": 2 * matches / (support + count) if support + count else 0.0}

    category_matches = evidence_matches = joint = lines_correct = lines_predicted = lines_expected = 0
    for actual, target in zip(predicted, expected, strict=True):
        target_lines = set(target["evidence_lines"])
        actual_lines = set(actual["evidence_lines"]) if actual else set()
        label_match = actual is not None and actual["category"] == target["category"]
        evidence_match = actual is not None and actual_lines == target_lines
        category_matches += label_match
        evidence_matches += evidence_match
        joint += label_match and evidence_match
        lines_correct += len(actual_lines & target_lines)
        lines_predicted += len(actual_lines)
        lines_expected += len(target_lines)
    observed = [v["f1"] for v in per_class.values() if v["support"]]
    return {
        "samples": len(rows),
        "valid_json_schema_rate": sum(item is not None for item in predicted) / len(rows),
        "category_accuracy": category_matches / len(rows),
        "category_macro_f1": sum(observed) / len(observed),
        "evidence_exact": evidence_matches / len(rows),
        "evidence_line_f1": 2 * lines_correct / (lines_predicted + lines_expected) if lines_predicted + lines_expected else None,
        "joint_exact": joint / len(rows),
        "per_class": per_class,
    }
