"""Run with python -m unittest test_metrics from this recipe directory."""

import unittest

from metrics import pointwise, rotate, summarize


def rows(labels):
    return [{"id": i, "repo": "example/app", "label": g} for i, g in enumerate(labels)]


class DecisionTests(unittest.TestCase):
    def test_unique_winner_and_rejection_boundary(self):
        scores = [-1, 0, -1, 0, 0.2]
        self.assertEqual(pointwise(scores), "E")
        self.assertEqual(pointwise(scores, threshold=0.2), "N")
        self.assertEqual(pointwise([1, 1, 0, 0, 0]), "N")
        self.assertEqual(pointwise([-1, -2, -2, -2, -2]), "N")
        self.assertEqual(pointwise([-1, -2, -2, -2, -2], threshold=-1.5), "A")

    def test_invalid_scores(self):
        for scores in ([1] * 4, [1] * 6, [1, 2, 3, 4, float("nan")]):
            with self.assertRaises(ValueError):
                pointwise(scores)
        with self.assertRaises(ValueError):
            pointwise([1] * 5, threshold=float("inf"))


class RotationTests(unittest.TestCase):
    def test_preserves_candidate_identity_and_retrieval_metadata(self):
        original = {
            "label": "A",
            "candidates": list("abcde"),
            "candidate_ids": [9, 3, 7, 5, 1],
            "bm25_top1": "C",
            "bm25_rank": 2,
            "extra_candidate_id": 8,
        }
        rotated = rotate(original)
        self.assertEqual(rotated["label"], "E")
        self.assertEqual(rotated["candidates"], list("bcdea"))
        self.assertEqual(rotated["candidate_ids"], [3, 7, 5, 1, 9])
        self.assertEqual(rotated["bm25_top1"], "B")
        self.assertEqual(rotated["bm25_rank"], 2)
        self.assertEqual(rotated["extra_candidate_id"], 8)
        self.assertEqual(original["candidates"], list("abcde"))
        for _ in range(4):
            rotated = rotate(rotated)
        self.assertEqual(rotated, original)

    def test_missing_match_stays_absent(self):
        self.assertEqual(
            rotate({"label": "N", "candidates": list("abcde")})["label"], "N"
        )

    def test_wrong_candidate_count(self):
        with self.assertRaises(ValueError):
            rotate({"label": "A", "candidates": list("abcd")})


class MetricTests(unittest.TestCase):
    def test_mixed_groups_and_mapped_rotation(self):
        result = summarize(rows("ABENN"), list("ABBNA"), list("EADNB"))
        self.assertEqual((result["n"], result["covered"], result["missing"]), (5, 3, 2))
        self.assertEqual(result["accuracy"], 3 / 5)
        self.assertEqual(result["retrieval_coverage"], 3 / 5)
        self.assertEqual(result["selection_accuracy"], 2 / 3)
        self.assertEqual(result["false_selection_rate"], 1 / 2)
        self.assertAlmostEqual(result["balanced_accuracy"], 7 / 12)
        self.assertEqual(result["rotation_consistency"], 3 / 5)
        self.assertEqual(result["rotated_accuracy"], 4 / 5)

    def test_consistent_wrong_answer_and_slot_bias(self):
        stable = summarize(rows("A"), ["B"], ["A"])
        self.assertEqual(stable["rotation_consistency"], 1)
        self.assertEqual(stable["rotated_accuracy"], 0)
        biased = summarize(rows("A"), ["A"], ["A"])
        self.assertEqual(biased["rotation_consistency"], 0)
        self.assertEqual(biased["rotated_accuracy"], 0)

    def test_zero_denominators_and_omitted_rotation(self):
        empty = summarize([], [], [])
        for key, value in empty.items():
            if key not in ("n", "covered", "missing"):
                self.assertIsNone(value)
        absent = summarize(rows("N"), ["N"])
        self.assertEqual(absent["false_selection_rate"], 0)
        self.assertIsNone(absent["selection_accuracy"])
        self.assertIsNone(absent["balanced_accuracy"])
        covered = summarize(rows("C"), ["N"])
        self.assertEqual(covered["selection_accuracy"], 0)
        self.assertIsNone(covered["false_selection_rate"])
        self.assertIsNone(covered["balanced_accuracy"])
        self.assertIsNone(covered["rotated_accuracy"])
        self.assertIsNone(covered["rotation_consistency"])

    def test_length_mismatch_and_unknown_labels(self):
        for gold, pred, rotated in [
            ("AB", ["A"], None),
            ("A", ["A"], []),
            ("F", ["A"], None),
            ("A", ["NONE"], None),
            ("A", ["A"], ["Z"]),
        ]:
            with self.assertRaises(ValueError):
                summarize(rows(gold), pred, rotated)


if __name__ == "__main__":
    unittest.main()
