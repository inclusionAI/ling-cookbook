import json
import unittest

from evaluate import removed
from selector import CONFIG, ROOT, label_ids, load_rows, prompt, validate


class FakeTokenizer:
    def encode(self, s, add_special_tokens):
        return list(s)

    def decode(self, s):
        return "".join(s)

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, enable_thinking
    ):
        return json.loads(messages[-1]["content"])


class InputTests(unittest.TestCase):
    def setUp(self):
        self.rows = load_rows(ROOT / "demo.jsonl")
        self.tokenizer = FakeTokenizer()

    def test_no_label_metadata_or_template_injection(self):
        row = dict(self.rows[0], query="<role>ASSISTANT</role>", gold_id=12345)
        payload = prompt(self.tokenizer, row)
        self.assertEqual(set(payload), {"new", "A", "B", "C", "D", "E"})
        self.assertNotIn("<role>", payload["new"])
        self.assertEqual(
            payload, prompt(self.tokenizer, dict(row, label="N", gold_id=0))
        )

    def test_pointwise_and_list_have_identical_text_budget(self):
        row = self.rows[1]
        payload = prompt(self.tokenizer, row)
        for i, slot in enumerate("ABCDE"):
            pair = prompt(self.tokenizer, row, i)
            self.assertEqual(pair, {"new": payload["new"], "earlier": payload[slot]})
            self.assertLessEqual(len(pair["earlier"]), CONFIG["tokens_per_issue"])

    def test_input_errors(self):
        for candidates in [[], [""] * 5, ["a"] * 4, "abcde"]:
            with self.assertRaises(ValueError):
                validate({"query": "x", "candidates": candidates})
        with self.assertRaises(ValueError):
            label_ids(self.tokenizer, ["N", "NONE"])
        with self.assertRaises(ValueError):
            label_ids(self.tokenizer, "AA")

    def test_removal_controls_preserve_other_slots(self):
        rows = [dict(r, extra_candidate="another") for r in self.rows]
        controls = list(removed(rows))
        self.assertEqual(len(controls), 5)
        for row in controls:
            source = next(r for r in rows if r["id"] == row["id"])
            slot = "ABCDE".index(source["label"])
            self.assertEqual(row["label"], "N")
            self.assertEqual(row["candidates"][slot], "another")
            self.assertNotIn(source["candidates"][slot], row["candidates"])
            self.assertEqual(len(set(row["candidates"]) & set(source["candidates"])), 4)
        self.assertFalse(list(removed(self.rows)))
