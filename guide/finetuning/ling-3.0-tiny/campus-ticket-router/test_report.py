"""Synthetic fixtures only. No model weights or evaluation results are needed."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report


def prediction(key, base, tuned):
    def scores(letter):
        return [int(c == letter) for c in "ABCDEF"]

    return {
        "id": key,
        "base": base,
        "tuned": tuned,
        "base_scores": scores(base),
        "tuned_scores": scores(tuned),
    }


class TestReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.test = Path(tmp.name) / "test.jsonl"
        self.pred = self.test.with_name("pred.jsonl")
        self.rows = [
            {
                "id": c,
                "label": c,
                "text": "工单" + c,
                "family": "族" + c,
                "template": "{}",
                "kind": "direct" if c < "D" else "context",
            }
            for c in "ABCDEF"
        ]
        self.outputs = [prediction(*args) for args in zip("ABCDEF", "BBCEEF", "AACEFF")]
        self.write(self.test, self.rows)

    def write(self, path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_metrics(self):
        scores = report.metrics(list("ABCDEF"), list("BBCDEF"))
        self.assertAlmostEqual(scores["accuracy"], 5 / 6)
        self.assertAlmostEqual(scores["macro_f1"], (4 + 2 / 3) / 6)
        self.assertEqual(scores["confusion"]["A"]["B"], 1)
        for truth, pred in [([], []), (["A"], []), (["X"], ["A"])]:
            with self.assertRaises(ValueError):
                report.metrics(truth, pred)

    def test_pairing(self):
        for bad in [
            [],
            self.outputs[:-1],
            self.outputs + self.outputs,
            self.outputs + [prediction("extra", "A", "A")],
        ]:
            self.write(self.pred, bad)
            with self.assertRaises(ValueError):
                report.load_pairs(self.test, self.pred)
        self.write(self.test, self.rows * 2)
        self.write(self.pred, self.outputs)
        with self.assertRaises(ValueError):
            report.load_pairs(self.test, self.pred)

    def test_logit_integrity(self):
        for bad in [
            {"base": "A"},
            {"tuned": "G"},
            {"base_scores": [0] * 6},
            {"base_scores": [1]},
            {"base_scores": [True] * 6},
            {"tuned_scores": [float("nan")] * 6},
            {"base_scores": None},
        ]:
            row = {**self.outputs[0], **bad}
            self.write(self.pred, [row, *self.outputs[1:]])
            with self.assertRaises(ValueError):
                report.load_pairs(self.test, self.pred)

    def test_integration(self):
        self.write(self.pred, reversed(self.outputs))
        stats = self.test.with_name("summary.json")
        md = self.test.with_name("RESULTS.md")
        args = [
            "report.py",
            "--test",
            str(self.test),
            "--predictions",
            str(self.pred),
            "--summary",
            str(stats),
            "--report",
            str(md),
        ]
        with patch("sys.argv", args), patch("builtins.print"):
            report.main()
        result = json.loads(stats.read_text(encoding="utf-8"))
        self.assertEqual(result["base"]["correct"], 4)
        self.assertEqual(result["paired"]["wins"], 1)
        self.assertEqual(result["paired"]["losses"], 2)
        self.assertEqual(result["paired"]["accuracy_delta_ci95"], [-1 / 6, -1 / 6])
        self.assertEqual(result["by_kind"]["context"]["tuned"]["correct"], 1)
        text = md.read_text(encoding="utf-8")
        for word in ("工单A", "工单B", "工单D", "工单E"):
            self.assertIn(word, text)
        self.assertNotIn("工单F", text)

    def test_resamples_families_together(self):
        # Both tickets per family have opposing outcomes. The paired family gain is zero.
        pairs = [
            {"label": "A", "family": f, "base": b, "tuned": t}
            for f in ("x", "y")
            for b, t in [("A", "B"), ("B", "A")]
        ]
        self.assertEqual(report.paired(pairs)["accuracy_delta_ci95"], [0, 0])


if __name__ == "__main__":
    unittest.main()
