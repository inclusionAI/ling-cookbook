"""Offline retrieval, calibration and score-alignment regressions."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import fusion
import prepare
from evaluate_fusion import report
from metrics import SLOTS, rotate
from score_fusion import check_signature, model_fingerprint, prompt_digest, read_cache
from test_prepare import issue
from train_fusion import fold


def example():
    return {
        "id": "test/repo#8",
        "repo": "test/repo",
        "query_id": 8,
        "query": "new",
        "candidates": list("abcde"),
        "candidate_ids": [1, 2, 3, 4, 5],
        "gold_id": 2,
        "label": "B",
        "bm25_scores": [3.0, 5.0, 4.0, 1.0, 2.0],
        "query_idf": 10.0,
        "extra_score": 0.5,
        "extra_candidate": "f",
        "extra_candidate_id": 6,
        "bm25_top1": "B",
    }


class RetrievalTests(unittest.TestCase):
    def test_context_change_cannot_reuse_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            cache = root / "cache"
            cache.mkdir()
            cfg = model / "config.json"
            cfg.write_text("{}")
            sig = {"model": model_fingerprint(model), "batch": 8}
            check_signature(cache, sig)
            check_signature(cache, sig)
            cfg.write_text('{"new":true}')
            self.assertNotEqual(sig["model"], model_fingerprint(model))
            with self.assertRaises(ValueError):
                check_signature(cache, dict(sig, batch=1))

    def test_development_isolation(self):
        rows = [issue(i, f"terminal color for example{i}") for i in range(1, 201)]
        for i in range(201, 301):
            if i % 2:
                rows.append(issue(i, f"terminal color issue{i}", parent=i - 200))
            else:
                rows.append(
                    issue(i, f"terminal color request{i}", reviewed_unique=True)
                )
        splits = prepare.build(rows, with_scores=True, development=True)
        self.assertEqual(splits["test"], [])
        self.assertEqual((len(splits["train"]), len(splits["validation"])), (75, 25))
        from pairs import check_splits

        check_splits(splits.values())

    def test_reviewed_and_missing_differ(self):
        rows = [issue(i, f"broken widget example{i}") for i in range(1, 8)]
        rows += [
            issue(8, "another broken widget", reviewed_unique=True),
            issue(9, "broken widget example3", parent=3),
        ]
        samples = prepare.build(rows, ["org/project"], with_scores=True)["holdout"]
        self.assertEqual([fusion.category(r) for r in samples], ["new", "hit"])
        self.assertIsNone(samples[0]["gold_id"])
        for r in samples:
            self.assertNotIn(r["query_id"], r["candidate_ids"])
            self.assertEqual(
                max(r["bm25_scores"]), r["bm25_scores"][SLOTS.index(r["bm25_top1"])]
            )
            self.assertLessEqual(r["extra_score"], min(r["bm25_scores"]))
            self.assertGreater(r["query_idf"], 0)
        self.assertEqual(
            fusion.category(dict(samples[0], reviewed_unique=False)), "miss"
        )

    def test_conflicting_evidence(self):
        for kwargs in ({"parent": 1}, {"flagged": True}):
            with self.assertRaises(ValueError):
                prepare.load([issue(2, "task", reviewed_unique=True, **kwargs)])
        with self.assertRaises(ValueError):
            fusion.category(dict(example(), reviewed_unique=True))

    def test_control_features_and_reordering(self):
        original = example()
        (ctrl,) = fusion.controls([original])
        self.assertEqual(ctrl["bm25_top1"], "C")
        self.assertEqual(ctrl["label"], "N")
        self.assertEqual(ctrl["candidate_ids"], [1, 6, 3, 4, 5])
        self.assertEqual(ctrl["bm25_scores"], [3.0, 0.5, 4.0, 1.0, 2.0])
        self.assertEqual(original["bm25_scores"][1], 5)
        self.assertEqual(rotate(ctrl)["bm25_scores"], [0.5, 4.0, 1.0, 2.0, 3.0])
        self.assertEqual(fold(original), fold(ctrl))
        self.assertEqual(fold(dict(original, query_id=123)), fold(ctrl))

    def test_cache_guard(self):
        rows = [example()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.json"
            path.write_text(
                json.dumps(
                    {
                        "adapter": "base",
                        "inputs": prompt_digest(rows),
                        "main": [[1] * 5],
                        "controls": [[1] * 5],
                    }
                )
            )
            read_cache(path, rows, "base")
            with self.assertRaises(ValueError):
                read_cache(path, rows, "tuned")
            with self.assertRaises(ValueError):
                read_cache(path, [rotate(rows[0])], "base")
            with self.assertRaises(ValueError):
                read_cache(path, [dict(rows[0], extra_candidate="different")], "base")


class DecisionTests(unittest.TestCase):
    def test_compact_gate_uses_top_and_gap(self):
        row = example()
        values = [-1.0, 2.0, 1.5, 0.0, 0.0]
        model = {
            "mode": "fusion",
            "compact": True,
            "ranker": {"weights": [0, 0, 0, 0, 1], "bias": 0},
            "gate": {"weights": [1, 2], "bias": -1},
            "threshold": 2.0,
        }
        self.assertEqual(fusion.propose(row, values, model), fusion.Proposal("B", 2.0))
        self.assertEqual(fusion.decide(row, values, model), "N")
        self.assertEqual(fusion.decide(row, values, dict(model, threshold=1.99)), "B")

    def test_reviewed_identity_cannot_change_prediction(self):
        r = example()
        model = {"mode": "bm25", "threshold": 0.4}
        self.assertEqual(fusion.decide(r, None, model), "B")
        r.update(
            label="N", gold_id=None, reviewed_unique=True, bm25_rank=None, bm25_top1="E"
        )
        self.assertEqual(fusion.decide(r, None, model), "B")

    def test_fusion_is_permutation_invariant_and_label_blind(self):
        row = example()
        values = [1.0, 2.0, 5.0, 3.0, 4.0]
        model = {
            "mode": "fusion",
            "ranker": {"weights": [0, 1, 1, 1, 0.1], "bias": 0},
            "gate": {"weights": [0, 0, 0, 0, 0, 1, 0, 0, 0], "bias": 0},
            "threshold": 1.5,
        }
        for order in itertools.permutations(range(5)):
            item = {
                k: [row[k][i] for i in order] for k in ("bm25_scores", "candidates")
            }
            item["query_idf"] = 10
            scores = [values[i] for i in order]
            label = fusion.decide(item, scores, model)
            self.assertEqual(item["candidates"][SLOTS.index(label)], "b")
        self.assertEqual(fusion.decide(row, values, dict(model, threshold=2)), "N")

    def test_fail_closed(self):
        self.assertEqual(fusion.propose({}, [1] * 5, {"mode": "lm"}).label, "N")
        for changes in [
            {"bm25_scores": [1] * 4},
            {"bm25_scores": [1] * 4 + [float("nan")]},
            {"query_idf": 0},
            {"bm25_scores": [0] * 5},
        ]:
            with self.assertRaises(ValueError):
                fusion.lexical(dict(example(), **changes))
        with self.assertRaises(ValueError):
            fusion.propose(example(), [0, 0, 1, 2, float("inf")], {"mode": "lm"})

    def test_threshold_constraints_and_independent_counts(self):
        hit = example()
        miss = dict(hit, label="N")
        new = dict(miss, reviewed_unique=True, gold_id=None)
        (removed,) = fusion.controls([hit])
        rows = [hit, miss, new, removed]
        proposals = [fusion.Proposal("B", s) for s in [4, 1, 3, 2]]
        fit = fusion.calibrate(rows, proposals)
        self.assertEqual(fit["threshold"], 3)
        self.assertEqual(fit["utility"], 1)
        with self.assertRaises(ValueError):
            fusion.calibrate(rows[:-1], proposals[:-1])
        proposals[2] = fusion.Proposal("C", 5)
        self.assertEqual(fusion.calibrate(rows, proposals)["threshold"], 5)
        metrics = report(rows, ["B", "N", "C", "D"])
        self.assertEqual(metrics["correct"], 2)
        self.assertEqual(metrics["n"], 3)
        self.assertEqual(
            (metrics["miss_false"], metrics["new_false"], metrics["removed_false"]),
            (0, 1, 1),
        )
