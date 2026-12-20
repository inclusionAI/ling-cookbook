"""Run with python -B -m unittest test_prepare in the recipe directory."""

import unittest
from datetime import datetime, timedelta, timezone

import prepare


def issue(number, title, *, repo="org/project", parent=None, **extra):
    created = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=number)
    return dict(
        repo=repo,
        number=number,
        title=title,
        body="",
        created_at=created.isoformat(),
        duplicate_of=parent,
        **extra,
    )


class PreparationTests(unittest.TestCase):
    def test_chain_and_reserved_cluster(self):
        rows = [
            issue(1, "root"),
            issue(2, "redirect", parent=1),
            issue(3, "report", parent=2),
            issue(4, "future", parent=5),
            issue(5, "broken", parent=99),
            issue(6, "ambiguous", flagged=True),
            issue(7, "reserved", exclude=True),
            issue(8, "reserved?", repo="other/repo"),
        ]
        roots = prepare.groups(prepare.load(rows))
        self.assertEqual(len(roots), 3)
        self.assertEqual(roots["org/project", 3], ("org/project", 1))
        rows[1]["exclude"] = True
        self.assertEqual(prepare.groups(prepare.load(rows)), {})

    def test_strictly_earlier_and_no_gold_injection(self):
        rows = [issue(i, f"kernel failure case{i}") for i in range(1, 6)]
        rows += [
            issue(6, "unrelated"),
            issue(7, "kernel failure", parent=6),
            issue(8, "kernel failure case1", parent=1),
            issue(9, "kernel failure later"),
        ]
        rows[-1]["created_at"] = rows[-2]["created_at"]
        a, b = prepare.build(rows, ["org/project"])["holdout"]
        self.assertEqual(a["label"], "N")
        self.assertIsNone(a["bm25_rank"])
        self.assertEqual(a["extra_candidate_id"], 6)
        self.assertEqual(b["candidate_ids"]["ABCDE".index(b["label"])], 1)
        self.assertEqual(b["bm25_rank"], 1)
        self.assertEqual(b["bm25_top1"], b["label"])
        for sample in (a, b):
            self.assertEqual(set(sample["candidate_ids"]), set(range(1, 6)))
            self.assertEqual(len(sample["candidates"]), 5)

    def test_short_pools(self):
        rows = [issue(i, f"storage error {i}") for i in range(1, 6)]
        rows += [issue(6, "storage error again", parent=1)]
        samples = prepare.build(rows, ["org/project"])["holdout"]
        self.assertEqual(len(samples), 1)
        self.assertIsNone(samples[0]["extra_candidate"])
        self.assertNotIn("holdout", prepare.build(rows[:1] + rows[2:], ["org/project"]))

    def test_partition_isolation_and_stable_replay(self):
        rows = []
        for repo, prefix in [("org/project", "main"), ("org/other", "secondary")]:
            rows.extend(
                issue(i, f"{prefix} crash target{i}", repo=repo) for i in range(1, 151)
            )
            rows.extend(
                issue(i + 150, f"{prefix} crash report{i}", repo=repo, parent=i)
                for i in range(1, 101)
            )
            rows.append(issue(251, f"{prefix} crash late", repo=repo, parent=1))
        splits = prepare.build(rows, ["org/other"])
        self.assertEqual(splits, prepare.build(reversed(rows), ["org/other"]))
        self.assertEqual(set(splits), {"train", "validation", "test", "holdout"})
        owners = {}
        previous = 0
        for name, samples in splits.items():
            self.assertTrue(samples)
            if name != "holdout":
                self.assertGreater(min(s["query_id"] for s in samples), previous)
                previous = max(s["query_id"] for s in samples)
                self.assertNotIn(151, [s["query_id"] for s in samples])
            for s in samples:
                repo = s["repo"]
                self.assertEqual(repo == "org/other", name == "holdout")
                for n in [
                    s["query_id"],
                    s["gold_id"],
                    *s["candidate_ids"],
                    s["extra_candidate_id"],
                ]:
                    if n is not None:
                        self.assertEqual(owners.setdefault((repo, n), name), name)

    def test_redaction_and_invalid_input(self):
        self.assertEqual(
            prepare.clean(
                "Crash #123 @sample https://example.org x@example.org\nDuplicate of #456\n"
                "token=examplevalue\n192.0.2.1"
            ),
            "Crash",
        )
        row = issue(1, "case")
        with self.assertRaises(ValueError):
            prepare.load([row, row])
        with self.assertRaises(ValueError):
            prepare.load([{**row, "created_at": "2025-01-01"}])


if __name__ == "__main__":
    unittest.main()
