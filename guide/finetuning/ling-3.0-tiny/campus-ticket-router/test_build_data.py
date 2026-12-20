"""Checks for the campus ticket generator. Run with python -m unittest test_build_data."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

import build_data as corpus


def trigrams(text):
    clean = re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", text.casefold())
    return {clean[i : i + 3] for i in range(len(clean) - 2)}


class TicketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = corpus.build()

    def test_cli_and_determinism(self):
        self.assertEqual(self.rows, corpus.build())
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, str(Path(corpus.__file__).resolve())],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
            )
            for split, rows in self.rows.items():
                path = Path(directory) / "data" / f"{split}.jsonl"
                lines = path.read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(line) for line in lines], rows)

    def test_balanced_labels_kinds_and_templates(self):
        self.assertEqual(set(corpus.LABELS), set("ABCDEF"))
        self.assertEqual(set(self.rows), {"train", "valid", "test"})
        for split, per_label in (("train", 48), ("valid", 6), ("test", 16)):
            rows = self.rows[split]
            counts = Counter((r["label"], r["kind"]) for r in rows)
            self.assertEqual(
                counts,
                {
                    (key, kind): per_label // 2
                    for key in corpus.LABELS
                    for kind in ("direct", "context")
                },
            )
            templates = corpus.TEMPLATES[split]
            usage = Counter((r["label"], r["template"]) for r in rows)
            self.assertEqual(
                usage,
                {
                    (key, template): per_label // len(templates)
                    for key in corpus.LABELS
                    for template in templates
                },
            )

    def test_ids_and_inputs(self):
        ids, texts = set(), set()
        for split, rows in self.rows.items():
            for row in rows:
                self.assertIn(
                    row["text"],
                    [
                        row["template"].format(s)
                        for s in corpus.CASES[split][row["label"]][row["family"]]
                    ],
                )
                self.assertNotIn(row["id"], ids)
                self.assertNotIn(row["text"], texts)
                ids.add(row["id"])
                texts.add(row["text"])
                question = corpus.prompt(row["text"])
                self.assertIn(row["text"], question)
                self.assertLessEqual(len(question), 120)
                for key, name in corpus.LABELS.items():
                    self.assertIn(key + name, question)
                self.assertNotIn(row["id"], question)

    def test_holdouts(self):
        for a, b in combinations(self.rows, 2):
            for column in ("family", "template"):
                left = {r[column] for r in self.rows[a]}
                right = {r[column] for r in self.rows[b]}
                self.assertFalse(left & right, (a, b, column, left & right))

    def test_no_near_duplicate_stems(self):
        # Compare before adding greetings so wrappers cannot mask overlap.
        grams = {
            split: [
                (text, trigrams(text))
                for queue in queues.values()
                for family in queue.values()
                for text in family
            ]
            for split, queues in corpus.CASES.items()
        }
        for a, b in combinations(grams, 2):
            for x, left in grams[a]:
                for y, right in grams[b]:
                    overlap = len(left & right) / len(left | right)
                    self.assertLess(overlap, 0.40, (a, x, b, y, overlap))


if __name__ == "__main__":
    unittest.main()
