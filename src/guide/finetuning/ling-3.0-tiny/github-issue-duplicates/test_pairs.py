"""CPU-only checks for hard-negative mining, pair ranking and abstention."""

import math
import unittest
from itertools import permutations

from calibrate import calibration, choose, confidence, refine
from metrics import SLOTS, accepted_stats
from mine import candidates
from pairs import check_splits, ordered_indices, restore


def example():
    return {
        "candidates": ["z", "m", "a", "x", "q"],
        "candidate_ids": [50, 20, 10, 40, 30],
        "gold_id": 40,
        "label": "D",
        "bm25_top1": "B",
    }


class PairTests(unittest.TestCase):
    def test_precision_counts_incorrect_choices_on_covered_queries(self):
        rows = [{"label": s} for s in "ABCN"]
        self.assertEqual(
            accepted_stats(rows, list("AACB")), {"selected": 4, "precision": 0.5}
        )
        self.assertEqual(
            accepted_stats(rows, list("NNNN")), {"selected": 0, "precision": None}
        )

    def test_cross_split_contamination(self):
        first = dict(
            example(), id="first", repo="a/b", query_id=1, extra_candidate_id=60
        )
        separate = dict(first, id="second", repo="other/project")
        check_splits([[first], [separate]])
        for repeated in (1, 10, 40, 60):
            other = {"id": "another", "repo": "a/b", "query_id": repeated}
            with self.assertRaises(ValueError):
                check_splits([[first], [other]])

    def test_mine_excludes_gold_and_identical_text(self):
        row = example()
        values = [1, -2, 4, 9, 2]
        self.assertEqual(candidates(row, values), [2, 1])
        row["bm25_top1"] = "D"  # Fall back to the next semantic rival.
        self.assertEqual(candidates(row, values), [2, 4])
        row["candidates"][2] = "x"
        self.assertEqual(candidates(row, values), [4, 0])

    def test_absent_gold_can_be_sixth_but_not_in_the_five(self):
        row = example()
        row.update(label="N", gold_id=60, extra_candidate_id=60)
        self.assertEqual(candidates(row, [1, -2, 4, 9, 2]), [3, 1])
        for label in ("N", "A"):
            with self.assertRaises(ValueError):
                candidates(dict(row, label=label, gold_id=40), [1, -2, 4, 9, 2])

    def test_all_permutations_preserve_identity_and_confidence(self):
        source = example()
        for perm in permutations(range(5)):
            row = {
                "candidates": [source["candidates"][i] for i in perm],
                "candidate_ids": [source["candidate_ids"][i] for i in perm],
                "gold_id": 40,
                "label": SLOTS[perm.index(3)],
                "bm25_top1": SLOTS[perm.index(1)],
            }
            order = ordered_indices(row)
            self.assertEqual(
                [row["candidate_ids"][i] for i in order], [10, 20, 30, 40, 50]
            )
            values = restore(order, [4, -2, 4, 9, 1])
            self.assertEqual(values, [[1, -2, 4, 9, 4][i] for i in perm])
            self.assertEqual(choose(values, 0), row["label"])
            self.assertEqual(confidence(values)[1], confidence([4, -2, 4, 9, 1])[1])
            # Equal-scoring rivals are ordered by text, not position.
            self.assertEqual(
                [row["candidate_ids"][i] for i in candidates(row, values)], [10, 20]
            )

    def test_invalid_slot_maps(self):
        for order in ([0, 1, 2, 3, 3], [0, 1, 2, 3, 5], [0, 1, 2, 3]):
            with self.assertRaises(ValueError):
                restore(order, [0] * 5)
        with self.assertRaises(ValueError):
            restore(list(range(5)), [0] * 4)


class CalibrationTests(unittest.TestCase):
    def test_refine_can_separate_close_scores_on_validation(self):
        rows = [{"label": "A"}] * 8 + [{"label": "N"}] * 8
        high, low = [0.4, -90, -90, -90, -90], [0.2, -90, -90, -90, -90]
        best, options = refine(rows, [high] * 8 + [low] * 8, [low] * 8)
        self.assertEqual(best["step"], 0.05)
        self.assertEqual(best["utility"], 1)
        self.assertLess(options[0]["utility"], best["utility"])
        self.assertEqual(choose(high, 0.3, "absolute"), "A")
        self.assertEqual(choose(low, 0.3, "absolute"), "N")
        self.assertEqual(choose([2, 1.9, 1, 1, 1], 0, "absolute"), "A")
        self.assertEqual(choose([2, 1.9, 1, 1, 1], 0, "relative"), "N")
        with self.assertRaises(ValueError):
            choose(high, 0, "anything")

    def test_stable_log_odds_and_strict_threshold(self):
        values = [1000, 0, 0, 0, 0]
        winner, score = confidence(values)
        self.assertEqual(winner, "A")
        self.assertAlmostEqual(score, 1000 - math.log(5))
        self.assertEqual(choose(values, score), "N")
        self.assertEqual(choose(values, math.nextafter(score, -math.inf)), "A")
        self.assertEqual(choose([1000, 1000, 0, 0, 0], -1000), "N")
        self.assertEqual(choose([-1000, -999, -1000, -1000, -1000], 0), "N")

    def test_invalid_scores(self):
        for invalid in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                confidence([1, 2, invalid, 3, 4])
            with self.assertRaises(ValueError):
                choose([1, 2, 3, 4, 5], invalid)

    def test_independent_false_pick_caps(self):
        rows = [{"label": "A"}] * 8 + [{"label": "N"}] * 8
        high, low = [1, -100, -100, -100, -100], [-1, -100, -100, -100, -100]

        def negatives(n):
            return [high] * n + [low] * (8 - n)

        # One false pick in each group is allowed. Two in either group
        # must reject even if the pooled error rate would still be 12.5%.
        fit = calibration(rows, [high] * 8 + negatives(1), negatives(1))
        self.assertEqual(fit["validation"]["false_selection_rate"], 0.125)
        self.assertEqual(fit["removed_false_rate"], 0.125)
        self.assertEqual(choose(high, fit["threshold"]), "A")
        for natural, removed in ((0, 2), (2, 0)):
            fit = calibration(rows, [high] * 8 + negatives(natural), negatives(removed))
            self.assertEqual(fit["threshold"], 1)
            self.assertEqual(choose(high, fit["threshold"]), "N")
            self.assertEqual(fit["validation"]["false_selection_rate"], 0)
            self.assertEqual(fit["removed_false_rate"], 0)

    def test_extreme_logits_allow_all_abstain(self):
        high = [1000, 0, 0, 0, 0]
        rows = [{"label": "A"}, {"label": "N"}]
        fit = calibration(rows, [high, high], [high])
        self.assertEqual(choose(high, fit["threshold"]), "N")


if __name__ == "__main__":
    unittest.main()
