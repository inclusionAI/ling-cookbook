import json
import unittest

from data import CATEGORIES, build_rows
from recipe import training_sample
from triage import messages, parse_answer, score


class TestDataset(unittest.TestCase):
    def test_balanced_disjoint_template_families(self):
        splits = build_rows(71)
        self.assertEqual(splits, build_rows(71))
        self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 480, "validation": 72, "test": 96})
        seen_templates = set()
        seen_logs = set()
        for rows in splits.values():
            templates = {row["template_id"] for row in rows}
            self.assertFalse(seen_templates & templates)
            seen_templates.update(templates)
            self.assertEqual({row["answer"]["category"] for row in rows}, set(CATEGORIES))
            for row in rows:
                self.assertNotIn(row["log"], seen_logs)
                seen_logs.add(row["log"])
                self.assertIsNotNone(parse_answer(json.dumps(row["answer"]), row["log"]))

    def test_numbering(self):
        result = messages("first\nsecond")
        self.assertEqual(result[1]["content"], "1: first\n2: second")


class TestScoring(unittest.TestCase):
    def test_invalid_schema_and_evidence(self):
        values = [
            "",
            '{"category":"wrong","evidence_lines":[1]}',
            '{"category":"out_of_memory","evidence_lines":[true]}',
            '{"category":"out_of_memory","evidence_lines":[1,1]}',
            '{"category":"out_of_memory","evidence_lines":[3]}',
            '{"category":"out_of_memory","evidence_lines":[]}',
            '{"category":"unknown","evidence_lines":[1]}',
        ]
        for value in values:
            with self.subTest(value=value):
                self.assertIsNone(parse_answer(value, "line one\nline two"))

    def test_evidence_and_classification_are_separate(self):
        target = {"category": "dtype_mismatch", "evidence_lines": [2]}
        rows = [{"log": "first\nsecond", "answer": target}]
        exact = score(rows, [json.dumps(target)])
        wrong_line = score(rows, [json.dumps({"category": "dtype_mismatch", "evidence_lines": [1]})])
        self.assertEqual(exact["joint_exact"], 1)
        self.assertEqual(wrong_line["category_macro_f1"], 1)
        self.assertEqual(wrong_line["evidence_exact"], 0)
        self.assertEqual(wrong_line["joint_exact"], 0)

    def test_invalid_output_is_a_miss(self):
        rows = [{"log": "worker exited", "answer": {"category": "unknown", "evidence_lines": []}}]
        result = score(rows, ["not JSON"])
        self.assertEqual(result["joint_exact"], 0)
        self.assertEqual(result["valid_json_schema_rate"], 0)


class StubTokenizer:
    eos_token_id = 9

    def apply_chat_template(self, prompt, **kwargs):
        assert kwargs["add_generation_prompt"] and not kwargs["enable_thinking"]
        return "prompt"

    def __call__(self, text, **kwargs):
        return {"input_ids": [1, 2] if text == "prompt" else [3, 4]}


class TestTrainingEncoding(unittest.TestCase):
    def test_masks_only_the_prompt(self):
        row = {"id": "test", "log": "error", "answer": {"category": "unknown", "evidence_lines": []}}
        sample = training_sample(StubTokenizer(), row, 5)
        self.assertEqual(sample["input_ids"], [1, 2, 3, 4, 9])
        self.assertEqual(sample["labels"], [-100, -100, 3, 4, 9])
        with self.assertRaisesRegex(ValueError, "exceeds"):
            training_sample(StubTokenizer(), row, 4)


if __name__ == "__main__":
    unittest.main()
