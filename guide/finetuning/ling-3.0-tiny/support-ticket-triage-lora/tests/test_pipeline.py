#!/usr/bin/env python3
"""CPU-only regression tests for dataset construction and scoring."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

RECIPE_ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


builder = load_module("build_dataset", RECIPE_ROOT / "data" / "build_dataset.py")
evaluate = load_module("evaluate", RECIPE_ROOT / "eval" / "evaluate.py")


class DatasetTests(unittest.TestCase):
    def test_build_is_deterministic(self):
        first = builder.build(42)
        second = builder.build(42)
        self.assertEqual(first, second)
        self.assertEqual({k: len(v) for k, v in first.items()},
                         {"train": 1200, "validation": 150, "test": 150})

    def test_committed_files_match_builder(self):
        datasets = builder.build(42)
        for split, rows in datasets.items():
            path = RECIPE_ROOT / "data" / f"{split}.jsonl"
            with path.open("r", encoding="utf-8") as handle:
                committed = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(rows, committed, f"{split}.jsonl is stale; rerun build_dataset.py")

    def test_splits_have_disjoint_templates_and_products(self):
        for intent in builder.INTENTS:
            texts = {split: set(builder.CORE[split][intent]) for split in builder.SPLITS}
            self.assertEqual(len(texts["train"] & texts["validation"]), 0)
            self.assertEqual(len(texts["train"] & texts["test"]), 0)
            self.assertEqual(len(texts["validation"] & texts["test"]), 0)
        products = {
            split: {item for items in builder.PRODUCTS[split].values() for item in items}
            for split in builder.SPLITS
        }
        self.assertEqual(len(products["train"] & products["validation"]), 0)
        self.assertEqual(len(products["train"] & products["test"]), 0)
        self.assertEqual(len(products["validation"] & products["test"]), 0)

    def test_label_rules_are_consistent(self):
        data = builder.build(42)
        for split, rows in data.items():
            for row in rows:
                expected = row["expected"]
                text = row["messages"][-1]["content"]
                self.assertEqual(expected["route"], builder.ROUTES[expected["intent"]])
                expected_human = (
                    expected["urgency"] == "高"
                    or expected["intent"] == "投诉"
                    or "人工" in text
                )
                self.assertEqual(expected["need_human"], expected_human, row["id"])
                if expected["order_id"] is None:
                    self.assertNotIn("ORD-", text, row["id"])
                else:
                    self.assertIn(expected["order_id"], text, row["id"])

    def test_dataset_has_expected_balance_and_traps(self):
        data = builder.build(42)
        test = data["test"]
        intents = {row["expected"]["intent"] for row in test}
        urgencies = {row["expected"]["urgency"] for row in test}
        categories = {row["expected"]["category"] for row in test}
        self.assertEqual(intents, set(builder.INTENTS))
        self.assertEqual(urgencies, set(builder.URGENCIES))
        self.assertEqual(categories, set(builder.CATEGORIES))
        trap_count = sum(
            1 for row in test
            if row["expected"]["order_id"] is not None
            and ("旧订单" in row["messages"][-1]["content"]
                 or "处理完了" in row["messages"][-1]["content"])
        )
        self.assertGreater(trap_count, 0)
        self.assertGreater(sum(1 for row in test if row["expected"]["order_id"] is None), 0)


class ScoringTests(unittest.TestCase):
    def test_normalize_order_id(self):
        self.assertEqual(evaluate.normalize_order_id(" ord-2026-123456 "), "ORD-2026-123456")
        self.assertEqual(evaluate.normalize_order_id("ORD-2026123456"), "ORD-2026-123456")
        self.assertIsNone(evaluate.normalize_order_id(None))
        self.assertIsNone(evaluate.normalize_order_id("null"))
        self.assertEqual(evaluate.normalize_order_id("not-an-id"), "NOT-AN-ID")

    def test_perfect_prediction_scores_one(self):
        expected = {"intent": "退货", "urgency": "中", "order_id": "ORD-2026-123456",
                    "category": "服饰", "route": "售后组", "need_human": False}
        raw = json.dumps(expected, ensure_ascii=False)
        score = evaluate.score_row(expected, raw)
        self.assertEqual(score["schema_valid"], 1)
        self.assertEqual(score["exact_match"], 1)
        self.assertEqual(sum(score["field_correct"].values()), 6)

    def test_markdown_fence_and_wrong_field(self):
        expected = {"intent": "退货", "urgency": "中", "order_id": "ORD-2026-123456",
                    "category": "服饰", "route": "售后组", "need_human": False}
        wrong = dict(expected, urgency="高")
        raw = "```json\n" + json.dumps(wrong, ensure_ascii=False) + "\n```"
        score = evaluate.score_row(expected, raw)
        self.assertEqual(score["schema_valid"], 1)
        self.assertEqual(score["exact_match"], 0)
        self.assertEqual(score["field_correct"]["urgency"], 0)
        self.assertEqual(score["field_correct"]["intent"], 1)

    def test_invalid_outputs_are_penalized(self):
        expected = {"intent": "退款", "urgency": "低", "order_id": None,
                    "category": "其他", "route": "售后组", "need_human": False}
        for raw in ("", "not json", '{"intent": "退款"}', json.dumps({**expected, "extra": 1})):
            score = evaluate.score_row(expected, raw)
            self.assertEqual(score["exact_match"], 0)
            self.assertEqual(score["schema_valid"], 0)

    def test_order_id_trap_scores_only_canonical_match(self):
        expected = {"intent": "发票", "urgency": "高", "order_id": "ORD-2026-000123",
                    "category": "数码", "route": "财务组", "need_human": True}
        trap = dict(expected, order_id="ORD-2025-000123")
        score_good = evaluate.score_row(expected, json.dumps(expected, ensure_ascii=False))
        score_bad = evaluate.score_row(expected, json.dumps(trap, ensure_ascii=False))
        self.assertEqual(score_good["field_correct"]["order_id"], 1)
        self.assertEqual(score_bad["field_correct"]["order_id"], 0)

    def test_end_to_end_report_from_dataset(self):
        data = builder.build(42)["test"]
        predictions = []
        for i, row in enumerate(data):
            raw = json.dumps(row["expected"], ensure_ascii=False) if i % 10 else "bad"
            predictions.append({"id": row["id"], "raw": raw, "elapsed_s": 0.01})
        report = evaluate.evaluate_predictions(data, predictions)
        self.assertEqual(report["n"], 150)
        self.assertEqual(report["valid_json_rate"], 0.9)
        self.assertAlmostEqual(report["exact_match_rate"], 0.9)
        # compare helper works
        comparison = evaluate.compare_reports(report, report)
        self.assertFalse(comparison["acceptance"]["exact_match_improves"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
