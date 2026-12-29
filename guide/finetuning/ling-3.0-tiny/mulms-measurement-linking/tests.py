"""No GPU, private files or API needed. Run python tests.py."""

import unittest

import numpy as np
from audit import masked, negative_pv, paired, paths, traced
from checks import invariant
from contrast import diagnose, suite
from corpus import COND, RESULT, VALUE, M, P, V, make_input, prompt, questions, signature, surface
from extract import batches
from infer import parse, record
from lesson import loss
from metrics import decode, distance, proof, rows_of, score, valid_dev
from replay import encode_predictions, recover
from scoring import labels, predict
from train import sampling, supervised


def demo():
    s = "At pressure 5 kPa we measured resistance 6 Ω, then resistance 8 Ω."
    items = [
        ("pressure", P),
        ("5 kPa", V),
        ("measured", M),
        ("resistance", P),
        ("6 Ω", V),
        ("resistance", P),
        ("8 Ω", V),
    ]
    ents = []
    start = 0
    for term, kind in items:
        i = s.index(term, start)
        start = i + len(term)
        ents.append([i, start, kind])
    row = dict(text=s, uid="made-up:91:" + str(91 + len(s)), doc="made-up", begin=91, entities=ents)
    edges = {(2, COND, 0), (0, VALUE, 1), (2, RESULT, 3), (3, VALUE, 4)}
    return row, {row["uid"]: edges}


class Tests(unittest.TestCase):
    def setUp(self):
        self.s, self.y = demo()
        self.uid = self.s["uid"]
        self.rows = rows_of([self.s], self.y)

    def scores(self):
        edges, bad = decode([self.s], self.rows)
        return score([self.s], self.y, edges, bad)

    def test_gold(self):
        self.assertEqual(self.scores()["metrics"]["all"]["f1"], 1)

    def test_contrast_pairs(self):
        xs, expected = suite()
        self.assertEqual(len(xs), 32)
        self.assertEqual(len(list(questions(xs))), 128)
        for group in diagnose(expected).values():
            self.assertEqual(group["correct_on_both"], 32)
            self.assertEqual(group["paired_exact"], 8)
        for group in diagnose({x["uid"]: set() for x in xs}).values():
            self.assertEqual(group["correct_on_both"], 0)
            self.assertEqual(group["unchanged_pairs"], 8)

    def test_teaching_loss(self):
        self.assertAlmostEqual(loss(0, True), np.log(2))
        self.assertGreater(loss(0.5, False), loss(-0.5, False))
        self.assertEqual(loss(0.5, True), loss(-0.5, False))
        self.assertEqual(loss(-1000, True), 1000)

    def test_scoring_replay(self):
        plans = list(questions([self.s]))
        for original in (self.y, {self.uid: set()}):
            bits = encode_predictions(plans, original)
            self.assertEqual(recover([self.s], plans, bits), original)
            self.assertEqual(bits.count("1"), len(original[self.uid]))
        for wrong in (bits[:-1], bits + "1", "x" + bits[1:], None):
            with self.assertRaises(ValueError):
                recover([self.s], plans, wrong)

    def test_same_text_wrong_position(self):
        i = self.rows[0]["edges"].index([3, VALUE, 4])
        self.rows[0]["edges"][i][0] = 5
        r = self.scores()["metrics"]["all"]
        self.assertEqual((r["tp"], r["fp"], r["fn"], r["f1"]), (3, 1, 1, 0.75))

    def test_wrong_value(self):
        self.rows[0]["edges"].remove([3, VALUE, 4])
        self.rows[0]["edges"].append([3, VALUE, 1])
        r = self.scores()
        self.assertEqual(r["counters"]["wrong_property_links"], 1)
        self.assertEqual(r["metrics"]["all"]["f1"], 0.75)

    def test_direction(self):
        self.rows[0]["edges"].extend(
            [[4, VALUE, 3], [2, RESULT, 91], [-1, COND, 0], [True, COND, 0]]
        )
        r = self.scores()
        self.assertEqual(r["metrics"]["all"]["fp"], 4)
        self.assertEqual(r["counters"]["invalid_edge"], 4)

    def test_duplicate(self):
        self.rows[0]["edges"] *= 2
        self.assertEqual(self.scores()["counters"]["duplicate"], 4)
        self.assertEqual(self.scores()["metrics"]["all"]["fp"], 0)

    def test_truncated(self):
        self.rows[0]["raw"] = '{"edges": [[3,'
        self.assertEqual(self.scores()["metrics"]["all"]["fn"], 4)
        self.assertEqual(self.scores()["counters"]["invalid_response"], 1)

    def test_missing_rows(self):
        with self.assertRaises(ValueError):
            decode([self.s], [])
        with self.assertRaises(ValueError):
            decode([self.s], 2 * self.rows)

    def test_empty(self):
        self.y[self.uid] = set()
        self.rows[0]["edges"] = []
        self.assertIsNone(self.scores()["metrics"]["all"]["f1"])
        self.assertEqual(self.scores()["exact_sentence"], 1)
        self.rows[0]["edges"] = [[2, COND, 3]]
        self.assertEqual(self.scores()["counters"]["empty_fp"], 1)

    def test_recovery(self):
        for e in self.y[self.uid]:
            t = proof(self.s, e)
            for name in ("head", "tail"):
                m = t[name]
                self.assertEqual(m["text"], self.s["text"][m["start"] - 91 : m["end"] - 91])

    def test_multiple_roles(self):
        self.y[self.uid].add((2, RESULT, 0))
        self.rows = rows_of([self.s], self.y)
        self.assertEqual(self.scores()["metrics"]["all"]["tp"], 5)

    def test_raw_order_and_id_invariance(self):
        e = self.s["entities"]
        r = dict(
            doc_id="a",
            beginOffset=91,
            endOffset=91 + len(self.s["text"]),
            category="synthetic",
            sentence=self.s["text"],
            NER_labels={
                "id": list(range(30, 30 + len(e))),
                "begin": [a for a, b, k in e],
                "end": [b for a, b, k in e],
                "value": [k for a, b, k in e],
                "text": [self.s["text"][a:b] for a, b, k in e],
            },
        )
        orig = make_input(r)[0]

        def all_q(z):
            return [prompt(*q) for q in questions([z])]

        for field in r["NER_labels"]:
            r["NER_labels"][field].reverse()
        r["NER_labels"]["id"] = [113 * i + 7 for i in range(len(e))]
        self.assertEqual(all_q(orig), all_q(make_input(r)[0]))
        r["NER_labels"]["end"][0] += 1
        with self.assertRaises(ValueError):
            make_input(r)

    def test_distance_tie(self):
        d = {**self.s, "entities": [[0, 1, P], [3, 4, V], [6, 7, P]]}
        self.assertEqual(distance([d])[self.uid], {(0, VALUE, 1)})

    def test_two_step_identity(self):
        base = paths(self.y[self.uid])
        self.assertEqual(base, {(2, RESULT, 3, 4), (2, COND, 0, 1)})
        self.y[self.uid].remove((3, VALUE, 4))
        self.y[self.uid].add((5, VALUE, 4))
        self.assertEqual(paths(self.y[self.uid]), {(2, COND, 0, 1)})

    def test_order_invariance(self):
        found = invariant([self.s])
        self.assertGreater(found["local_pair_ids_changed"], 0)
        self.assertEqual(found["queries"], found["identical_model_prompts"])

    def test_context_uses_visible_input_only(self):
        x = dict(self.s, domain="secret", relations=["gold_which_must_not_appear"])
        for args in questions([x]):
            rich = prompt(*args, mode="context")[1]["content"]
            plain = prompt(*args, mode="plain")[1]["content"]
            self.assertIn("Gap (", rich)
            self.assertNotIn("Gap (", plain)
            self.assertNotIn("secret", rich)
            self.assertNotIn("gold_which_must_not_appear", rich)
        with self.assertRaises(ValueError):
            prompt(self.s, 3, 4, VALUE, mode="unknown")

    def test_profile_rank_and_nesting(self):
        x = parse(
            dict(
                doc="d",
                marked=(
                    "[PROPERTY]depth[/PROPERTY] and [PROPERTY]width[/PROPERTY] are "
                    "[VALUE]under [VALUE]9 mm[/VALUE][/VALUE] and [VALUE]5 mm[/VALUE]."
                ),
            )
        )
        first = prompt(x, 0, 2, VALUE, mode="context")[1]["content"]
        second = prompt(x, 1, 3, VALUE, mode="context")[1]["content"]
        self.assertIn("Nearest property to value: other", first)
        self.assertIn("Nearest property to value: marked", second)
        self.assertIn("Value span: nested", second)
        self.assertIn("Value span: outer", first)

    def test_duplicate_span(self):
        for e in (
            [1, 1, P],
            [-1, 1, P],
            [True, 2, P],
            [0, 10000, P],
            [0, 1, "anything"],
            self.s["entities"][0],
        ):
            with self.assertRaises(ValueError):
                parse({**self.s, "entities": self.s["entities"] + [e]})

    def test_marked_input(self):
        src = dict(doc="s", begin=17, marked="[PROPERTY]width[/PROPERTY] [VALUE]5 µm[/VALUE]")
        x = parse(src)
        self.assertEqual(x["text"], "width 5 µm")
        self.assertEqual(x["entities"], [[0, 5, P], [6, 10, V]])
        self.assertEqual(parse(x), x)
        for bad in ("[PROPERTY]x", "x[/VALUE]", "[VALUE][/VALUE]", "<event>"):
            with self.assertRaises(ValueError):
                parse(dict(doc="s", marked=bad))

    def test_evidence_corruption(self):
        src = {
            self.uid: {
                signature(self.s, i): dict(text=surface(self.s, i), source_id=i + 1)
                for i in range(len(self.s["entities"]))
            }
        }
        item = proof(self.s, (3, VALUE, 4))
        self.assertEqual(traced(self.s, item, src)["tail"]["source_id"], 5)
        item["head"]["text"] = "altered"
        with self.assertRaises(ValueError):
            traced(self.s, item, src)
        with self.assertRaises(ValueError):
            proof(self.s, (-1, VALUE, 1))

    def test_nested_value_and_wrong_owner_are_distinct(self):
        x = parse(
            dict(
                doc="dup",
                marked=(
                    "[PROPERTY]width[/PROPERTY] [VALUE]under [VALUE]5 mm[/VALUE][/VALUE], "
                    "[PROPERTY]length[/PROPERTY] [VALUE]8 mm[/VALUE]"
                ),
            )
        )
        true = {x["uid"]: {(0, VALUE, 1), (3, VALUE, 4)}}
        bad = {x["uid"]: {(0, VALUE, 2), (0, VALUE, 4), (3, VALUE, 2)}}
        parts = negative_pv([x], true, bad)
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(e["false_links"] == 1 for e in parts.values()))
        self.assertEqual(parts["competing_property"]["candidates"], 2)

    def test_decoding_and_order(self):
        x = [self.s]
        order = list(questions(x))
        y = labels(self.y, order)
        prob = np.eye(2)[y]
        self.assertEqual(predict(x, order, prob), self.y)
        self.assertEqual(predict(x, order, np.zeros_like(prob))[self.uid], set())
        with self.assertRaises(ValueError):
            predict(x, order, prob[:-1])
        prob[0, 1] = np.nan
        with self.assertRaises(ValueError):
            predict(x, order, prob)

    def test_equal_drop(self):
        order = list(questions([self.s]))
        mask = labels(self.y, order)
        fractions = []
        for arm in ("random_drop", "no_competitors"):
            ids, w, n = sampling(self.y, order, arm, 42)
            self.assertEqual(np.sum(mask[ids] == 0), 4)
            self.assertEqual(n, 4)
            self.assertAlmostEqual(float(w[ids].mean()), 1, places=5)
            fractions.append(len(ids))
        self.assertEqual(fractions[0], fractions[1])

    def test_heldout_unlabelled(self):
        old, new = dict(self.s, domain="a"), dict(self.s, domain="b", uid="excluded")
        order = list(questions([old, new]))
        ids, w, n, y = supervised(self.y, order, "tuned", 42, omit="b")
        self.assertTrue(all(order[i][0]["domain"] == "a" for i in ids))
        self.assertTrue(np.all(y[len(ids) :] == -1))
        self.assertTrue(np.all(w[len(ids) :] == 0))

    def test_review_flags_do_not_delete(self):
        edges = self.y[self.uid] | {(5, VALUE, 4), (2, COND, 3)}
        r = record(self.s, edges, None, "mock")
        self.assertEqual(len(r["review"]), 2)
        self.assertEqual(len(r["evidence"]), len(edges))

    def test_primary_delta(self):
        pred = {self.uid: set()}
        c = paired([self.s], self.y, pred, self.y)
        self.assertEqual(c["paired_document_delta_interval"], [1, 1])
        self.assertEqual(c["counts"]["gained"], 4)

    def test_sentence_held_out(self):
        tr = [dict(self.s)]
        self.assertEqual(valid_dev([dict(self.s, uid="new")], tr), [])
        self.assertEqual(masked("Width of 5.34 µm"), masked("width  of 8 µm"))

    def test_batch_coverage(self):
        lens = np.array([7, 3, 9, 16, 16, 3])
        b = list(batches(lens, 16))
        self.assertEqual(sorted(i for p in b for i in p), list(range(len(lens))))
        self.assertTrue(all(len(p) * max(lens[p]) <= 16 for p in b))
        with self.assertRaises(ValueError):
            list(batches(lens, 15))


if __name__ == "__main__":
    unittest.main()
