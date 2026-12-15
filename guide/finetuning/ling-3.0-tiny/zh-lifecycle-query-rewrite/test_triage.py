"""Offline tests for the guide. Run python -B -S -m unittest test_triage."""
import base64
import copy
from itertools import permutations
import json
import unittest
import zlib

import triage as t
from evaluate_triage import area, areas, curves, events_for, majority, report, subset
from train_triage import recovery, repository


class Contracts(unittest.TestCase):
    def setUp(self):
        self.demo = t.read(t.HERE / "example.json")
        self.rows = self.demo["rows"]
        self.base = self.demo["views"]["base"]
        self.data = zlib.decompress(base64.b64decode(self.base["blob"]))
        self.model = t.read(t.HERE / "weights.json")
        self.projects = {self.rows[0]["id"]: "owner/project"}

    def views(self):
        return t.sample(self.demo)

    def test_live_example(self):
        answer, = t.plan(self.rows, self.views(), self.model, self.projects)
        self.assertEqual(answer["selected"], "10")
        self.assertEqual(answer["requests"], ['repo:owner/project is:issue "2.1.3"'])
        self.assertFalse(answer["clarify"])

    def test_hashes_use_content(self):
        row = dict(reversed(list(self.rows[0].items())))
        pretty = json.dumps([row], indent=4)
        self.assertEqual(t.input_hash(json.loads(pretty)), self.base["meta"]["inputs"])
        self.rows[0]["turns"].reverse()
        with self.assertRaises(ValueError):
            list(self.views())

    def test_truncated_data(self):
        self.base['blob'] = base64.b64encode(zlib.compress(self.data[:-1])).decode()
        with self.assertRaises(ValueError):
            list(self.views())

    def test_duplicate_ids(self):
        self.rows += self.rows
        with self.assertRaises(ValueError):
            list(self.views())

    def test_labels_forbidden(self):
        self.rows[0]["gold"] = "10"
        with self.assertRaises(ValueError):
            t.candidates(self.rows[0])

    def test_scope(self):
        self.assertEqual(repository({"urls": ["https://github.com/owner/issues/issues/213#issuecomment-42"]}),
                         "owner/issues")
        for turns in (["1.0", "1.0"], ["2.2", "3.0 and 4.0"], ["none", "2.0"]):
            with self.assertRaises(ValueError):
                t.candidates({"id": "a", "turns": turns})
        projects = {self.rows[0]["id"]: "owner/name is:pull"}
        with self.assertRaises(ValueError):
            t.plan(self.rows, self.views(), self.model, projects)

    def test_budget(self):
        for b in range(3):
            q = t.plan(self.rows, self.views(), self.model, self.projects, b)
            self.assertEqual(len(q), b)
        for b in (-1, 3):
            with self.assertRaises(ValueError):
                t.plan(self.rows, self.views(), self.model, self.projects, b)

    def test_short_number_warning(self):
        self.assertEqual(t.prefix("v2.3.4"), "v")
        self.assertEqual(t.prefix("arm2.0"), "letter")
        self.assertEqual(t.prefix("版本1.2.3"), "other")
        self.assertEqual(t.prefix("2.0"), "other")
        r = [{"id": "a", "turns": ["0.11", "0.2"]}]
        answer, = t.plan(r, self.views(), self.model, {"a": "sample/project"})
        self.assertEqual(answer["review_short_numbers"], ["0.11", "0.2"])

    def test_smoothed_lookup(self):
        rows = [{"turns": ["V3.2", "新版本2.1"]}, {"turns": ["v2.0", "a2.1"]}]
        rates = recovery(rows, [{"ranks": [0, 5]}, {"ranks": None}], 1)
        self.assertEqual(rates, {"v": 1/3, "letter": .5, "other": 2/3})

    def test_shared_scheduler(self):
        self.assertEqual(t.schedule([.8, .5]), [.8, .5 * (1 - .75 * .8)])
        self.assertEqual(t.schedule([.5, .8])[1], .8)
        self.assertEqual(t.order(self.rows, [[.1, .9]]), [1, 0])

    def test_curves(self):
        for seq in permutations(range(4)):
            cov, exact = curves(seq, [2, 3], [True, False, True, True])
            for i in range(5):
                got = set(seq[:i])
                self.assertEqual(cov[i], int(0 in got) + int(bool(got & {2, 3})))
                self.assertEqual(exact[i], int(0 in got and 1 not in got) + int({2, 3} <= got))

    def test_cluster_resampling(self):
        good = [True, True, False, True]
        for seq in permutations(range(4)):
            for w in ([1, 1], [2, 0], [0, 2], [1, 3]):
                replicas = [(i, k) for i in seq for k in range(w[i//2])]
                count = sum(len({(i//2, k) for i, k in replicas[:b] if good[i]})
                            for b in range(1, len(replicas)+1))
                self.assertEqual(area(seq, good, w), count / len(replicas))

    def test_reversed_views_are_rejected(self):
        self.demo["views"]["pool10_19"]["meta"]["view"] = "evidence17"
        with self.assertRaises(ValueError):
            list(self.views())

    def test_swap_logits(self):
        weights = self.model["priority"]
        self.assertEqual(t.priority([.7, -.4], weights), t.priority([-.4, .7], weights)[::-1])
        with self.assertRaises(ValueError):
            t.priority([.7, -.4], weights[:-1])

    def test_pair_position(self):
        row = self.rows[0]
        z = t.project(next(self.views()), self.model["head"])
        expected = t.schedule(t.probabilities(t.priority(z, self.model["priority"]), row, self.model["rates"]))
        records = t.plan(self.rows, self.views(), self.model, self.projects, 2)
        self.assertEqual([x["priority"] for x in sorted(records, key=lambda x: x["position"])], expected)

    def test_strict_with_repeated_repositories(self):
        for seq in permutations(range(4)):
            good = [True, False, True, True]
            events = events_for(seq, good, [2, 3])
            for weights in ([1, 1], [3, 2], [0, 2], [2, 0]):
                expanded = [(i, k) for i in seq for k in range(weights[i//2])]
                total = 0
                for b in range(1, len(expanded) + 1):
                    prefix = set(expanded[:b])
                    total += sum((0,k) in prefix and (1,k) not in prefix for k in range(weights[0]))
                    total += sum((2,k) in prefix and (3,k) in prefix for k in range(weights[1]))
                self.assertEqual(areas(events, weights), (area(seq, good, weights), total / len(expanded)))

    def test_saturation(self):
        snapshot = t.read(t.HERE / "snapshot.json")
        stats, detail = report(snapshot)
        self.assertEqual(len({(v["covered"][-1], v["strict"][-1]) for v in detail.values()}), 1)
        for key in ("head1053+R", "refit+R", "calibrated+R", "head653+R"):
            self.assertEqual(sum(stats["methods"][key]["win_tie_loss"]), stats["n"]*2)
            self.assertEqual(sum(stats["methods"][key]["strict_win_tie_loss"]), stats["n"]*2)

    def test_snapshot(self):
        self.assertEqual(majority(["10", "11", "01"]), "11")
        bundle = t.read(t.HERE / "snapshot.json")
        summary, detail = report(bundle)
        self.assertEqual(len(detail["new+R"]["covered"]), 2*summary["n"] + 1)
        self.assertEqual(summary["n"], 260)
        sample = subset(bundle, [1, 3, 7])
        self.assertEqual(report(sample)[0]["n"], 3)
        bundle["orders"]["new+R"][0] = bundle["orders"]["new+R"][1]
        with self.assertRaises(ValueError):
            report(bundle)


if __name__ == "__main__":
    unittest.main()
