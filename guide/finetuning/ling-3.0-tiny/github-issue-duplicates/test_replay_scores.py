"""Run with python -B -m unittest test_replay_scores in the recipe directory."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from replay_scores import SOURCES, check_row, load_scores, samples
from test_fusion import example


def record():
    row = example()
    for field in ("query", "candidates", "extra_candidate"):
        row.pop(field)
    row.update(
        split="test",
        reviewed_unique=False,
        margins={k: [1, 2, 3, 4, 5] for k in SOURCES},
        control_margins={k: [1, -1, 3, 4, 5] for k in SOURCES},
    )
    return row


class ScoreReplayTests(unittest.TestCase):
    def read(self, rows):
        manifest = {
            r["split"]: {
                "n": 1,
                "covered": 1,
                "new": 0,
                "missing": 0,
                "by_repo": {r["repo"]: 1},
            }
            for r in rows
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as f:
                for r in rows:
                    print(json.dumps(r), file=f)
            return load_scores(path, manifest)

    def test_removal_uses_independent_scores_without_text(self):
        rows = self.read([record()])["test"]
        main, ctrl = samples(rows)["round2"]
        self.assertEqual((main[1][1], ctrl[1][1]), (2, -1))
        self.assertEqual(ctrl[0]["candidate_ids"], [1, 6, 3, 4, 5])
        self.assertEqual(ctrl[0]["label"], "N")

    def test_invalid_label_and_control(self):
        for change in ({"label": "N"}, {"control_margins": None}, {"bm25_top1": "A"}):
            with self.assertRaises(ValueError):
                check_row(dict(record(), **change))
        bad = record()
        bad["control_margins"]["base"][0] = float("nan")
        with self.assertRaises(ValueError):
            check_row(bad)

    def test_shared_candidate_across_splits(self):
        train = dict(record(), split="train", query_id=9, id="test/repo#9")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.read([record(), train])
