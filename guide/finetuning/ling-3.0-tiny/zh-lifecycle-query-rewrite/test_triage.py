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
        answer, = t.plan(self.rows, self.views(), self.model, self.projects, joint_states=self.demo["context"])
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
            q = t.plan(self.rows, self.views(), self.model, self.projects, b, joint_states=self.demo["context"])
            self.assertEqual(len(q), b)
        for b in (-1, 3):
            with self.assertRaises(ValueError):
                t.plan(self.rows, self.views(), self.model, self.projects, b, joint_states=self.demo["context"])

    def test_short_number_warning(self):
        self.assertEqual(t.prefix("v2.3.4"), "v")
        self.assertEqual(t.prefix("arm2.0"), "letter")
        self.assertEqual(t.prefix("版本1.2.3"), "other")
        self.assertEqual(t.prefix("2.0"), "other")
        r = [{"id": "a", "turns": ["0.11", "0.2"]}]
        answer, = t.plan(r, self.views(), self.model, {"a": "sample/project"}, joint_states={"a":self.demo["context"]["demo1"]})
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
        weights = [1.] + [.05]*8
        self.assertEqual(t.priority([.7, -.4], weights), t.priority([-.4, .7], weights)[::-1])
        with self.assertRaises(ValueError):
            t.priority([.7, -.4], weights[:-1])

    def test_pair_position(self):
        row = self.rows[0]
        from joint_model import route,describe
        data=self.demo['context']
        z=describe(self.model,next(self.views()),data['demo1'])
        expected=t.schedule(t.probabilities(route(z,self.model["priority"]),self.rows[0],self.model["rates"]))
        records=t.plan(self.rows,self.views(),self.model,self.projects,2,joint_states=data)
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
        self.assertEqual(summary["n"], len(bundle["issues"]))
        sample = subset(bundle, [1, 3, 7])
        self.assertEqual(report(sample)[0]["n"], 3)
        bundle["orders"]["new+R"][0] = bundle["orders"]["new+R"][1]
        with self.assertRaises(ValueError):
            report(bundle)


    def test_boundary_copies(self):
        for seq in permutations(range(4)):
            changes = events_for(seq, [True,False,True,True], [2, 3])
            w = [3, 2]
            expanded = [2*(k if i//2==0 else k+3)+i%2 for i in seq for k in range(w[i//2])]
            a, b = curves(expanded,[2]*3+[3]*2,[True,False]*3+[True,True]*2)
            for cap in range(1,11):
                self.assertEqual(areas(changes,w,cap),(sum(a[1:cap+1])/cap,sum(b[1:cap+1])/cap))

    def test_two_versions_and_omission(self):
        from focus_pair import focal
        r = {"id":"f","turns":["2.0 失败，换到 2.1 正常。","我也是。"]}
        x = focal(r)
        self.assertEqual(t.candidates(x), ["2.0","2.1"])
        self.assertTrue(all("我也是" in q and "【另版】" in q for q in x["turns"]))
        self.assertEqual(focal(self.rows[0]),self.rows[0])
        with self.assertRaises(ValueError):
            focal({"id":"f","turns":["1.0 2.0","3.0"]})

    def test_focus_prompt_has_no_digits(self):
        from role import prompt
        a = prompt("2.1.3 打不开，但【另版】正常")
        self.assertIn("【甲】",a)
        self.assertIn("【乙】",a)
        self.assertNotIn("2.1.3",a)

    def test_missing_attribution(self):
        from focus_pair import focal
        row = focal({"id":"a","turns":["试过1.0和2.0","后者能用"]})
        with self.assertRaisesRegex(ValueError, "role.py"):
            t.plan([row],self.views(),self.model,{"a":"owner/project"})

    def test_real_case(self):
        from case import replay
        saved = replay()
        self.assertEqual(len(saved["messages"]),2)
        self.assertEqual(len(saved["requests"]),2)
        self.assertEqual(len(set(saved["votes"])),1)
        for r in saved["requests"]:
            self.assertIn(" is:issue ",r["query"])
            self.assertIn(r["current"],range(1,801))

    def test_time_accounting(self):
        from timing import compare
        bundle = t.read(t.HERE / "snapshot.json")
        for k in ("head1053+R","early+R", "joint+R", "rules_svm+R"):
            for budget in [1,100,2*len(bundle["issues"])]:
                result = compare(bundle,k,budget)
                self.assertAlmostEqual(result['single']+result['double'],result['covered'])
                self.assertAlmostEqual(result['necessary']+result['unnecessary']+result['both_strict'],result['strict'])

    def test_context_required(self):
        with self.assertRaisesRegex(ValueError, "joint_state"):
            t.plan(self.rows, self.views(), self.model, self.projects)

    def test_swap_outcomes(self):
        from joint_model import route,marginal,dual
        w=self.model['priority']
        forward=[.6,-.9,1.,-.5]
        reverse=[-.9,.6,1.,-.5]
        self.assertEqual(marginal(forward),marginal(reverse)[::-1])
        self.assertEqual(route(forward,w),route(reverse,w)[::-1])
        self.assertAlmostEqual(dual(forward),dual(reverse))

    def test_joint_prompt(self):
        from joint_state import prompt
        x=prompt(self.rows[0])
        self.assertFalse(t.VERSION.search(x))
        self.assertIn(chr(0x7532),x)
        self.assertIn(chr(0x4e59),x)

    def test_both_or_none(self):
        from joint_model import marginal
        self.assertTrue(all(a>0 for a in marginal([1.,2.,8.,0.])))
        self.assertTrue(all(a<0 for a in marginal([1.,2.,0.,8.])))

if __name__ == "__main__":
    unittest.main()
