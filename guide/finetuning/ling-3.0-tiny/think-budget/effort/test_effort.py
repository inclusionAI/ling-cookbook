"""Standard-library tests. No GPUs or model files needed."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from allocate import allocate
from assemble import assemble
from evaluate import fixed_frontier, paired, replay
from observe import ARMS, P, digest, dump, number, observe, strategy
from policy import choose, decision


class ProtocolTest(unittest.TestCase):
    def test_plan_matches_question(self):
        from solve import validate_plan

        plan = dict(strategy="medium", question_sha256=digest(b"1+1"), **strategy("medium"))
        self.assertEqual(validate_plan("1+1 ", plan)[0], "medium")
        with self.assertRaises(ValueError):
            validate_plan("1+2", plan)
        with self.assertRaises(ValueError):
            validate_plan("1+1", dict(plan, max_tokens=96))

    def test_controls(self):
        specs = [strategy(a) for a in ARMS]
        self.assertEqual(
            [s["reasoning_effort"] for s in specs], [None, "low", "medium", "xhigh", None]
        )
        self.assertEqual(len({s["instruction"] for s in specs[:4]}), 1)
        self.assertEqual([s["max_tokens"] for s in specs], [1536] * 4 + [96])
        with self.assertRaises(ValueError):
            strategy("high")

    def test_exact_score(self):
        for text in ["$1,200.", "**1200**", "1200.00"]:
            self.assertEqual(number(text, "off"), 1200)
        self.assertEqual(number("−10", "low"), -10)
        self.assertEqual(number("x=9\n#### 12", "compact"), 12)
        for text in ["x=9", "1,2", "1 or 2", "NaN", "", "12/2"]:
            self.assertIsNone(number(text, "medium"))
        self.assertIsNone(number("9", "compact"))

    def test_reasoning_is_not_the_answer(self):
        tok = SimpleNamespace(decode=lambda ids, **kw: "".join(map(str, ids)))
        seq = SimpleNamespace(token_ids=[7, 8, 9, 42], finish_reason="stop")
        x = observe(seq, 9, "low", tok)
        self.assertEqual((x["thinking_tokens"], x["answer"]), (3, "42"))
        seq.finish_reason = "length"
        y = observe(seq, 99, "medium", tok)
        self.assertTrue(y["unclosed"])
        self.assertEqual((y["thinking_tokens"], y["answer"]), (4, ""))

    def test_pairs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(P, train=1):
            d = Path(tmp)
            q = {"id": "train-0", "split": "train", "question": "4+5?", "gold": "9"}
            src = d / "questions.jsonl"
            dump(src, [q])
            meta = {"protocol": P, "source": digest(src.read_bytes()), "parts": 1, "shard": 0}
            (d / "worker0.json").write_text(json.dumps(meta))
            path = d / "train-0-0000-fixture.jsonl"
            rows = [
                {
                    "id": q["id"],
                    "arm": a,
                    "answer": "9",
                    "prefill": 32,
                    "tokens": 8,
                    "finish": "stop",
                    "capped": False,
                    "unclosed": False,
                    "thinking_tokens": 4 if strategy(a)["enable_thinking"] else 0,
                }
                for a in ARMS
            ]
            dump(path, rows)
            self.assertEqual(assemble(d, "train")[0]["ok"], [True] * 4 + [False])
            for batch in (rows[:-1], rows + rows[:1], [dict(rows[0], tokens=9999)] + rows[1:]):
                dump(path, batch)
                with self.assertRaises(ValueError):
                    assemble(d, "train")
            dump(src, [dict(q, gold="8")])
            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                assemble(d, "train")


class PolicyTest(unittest.TestCase):
    p = (0.1, 0.89, 0.91, 0.97, 0.99)
    t = (3, 100, 300, 700, 82)

    def test_price_and_modes(self):
        decisions = [choose(self.p, self.t, x) for x in [0, 0.01, 0.1, 1]]
        self.assertEqual(decisions[0], 3)
        self.assertEqual(decisions[-1], 0)
        counts = [self.t[i] for i in decisions]
        self.assertEqual(counts, sorted(counts, reverse=True))
        plan = decision(self.p, self.t, 0.05, "extended")
        self.assertEqual(plan["strategy"], "compact")
        self.assertIsNone(plan["reasoning_effort"])
        self.assertFalse(plan["enable_thinking"])
        self.assertEqual(choose([0.9] * 5, self.t, 0), 0)

    def test_invalid_inputs(self):
        for x in (math.inf, -1, math.nan):
            with self.assertRaises(ValueError):
                choose(self.p, self.t, x)
        with self.assertRaises(ValueError):
            choose(self.p, [3, 100, 300, 700, 97])
        with self.assertRaises(ValueError):
            choose(self.p[:-1], self.t)

    def test_batch(self):
        batch = [{"p": self.p, "tokens": self.t}] * 4
        self.assertEqual(allocate(batch, 3), [0] * 4)
        self.assertEqual(allocate(batch, 700), [3] * 4)
        idx = allocate(batch, 52)
        self.assertEqual(idx.count(1), 2)
        self.assertLessEqual(sum(self.t[j] for j in idx), 52 * 4)
        with self.assertRaises(ValueError):
            allocate(batch, 2)

    def test_length_calibration(self):
        from policy import calibrate, cost_profile

        profile = cost_profile([{"tokens": [3, 50]}, {"tokens": [5, 150]}])
        self.assertEqual(calibrate([1, 1], profile), [3, 50])
        self.assertEqual(calibrate([8, 200], profile), [7, 175])

    def test_paired(self):
        q = {
            "ok": [True, False],
            "tokens": [5, 105],
            "thinking_tokens": [0, 100],
            "capped": [False] * 2,
            "unclosed": [False] * 2,
            "prefill": [9] * 2,
        }
        self.assertEqual(replay([q], [0], 0.05)["correct"], 1)
        ci = paired([q], [0], [1], 0.05, trials=100)["ci95"]
        self.assertEqual(ci["accuracy"], [1.0, 1.0])
        self.assertEqual(ci["tokens"], [-100.0, -100.0])
        self.assertAlmostEqual(ci["utility"][0], 1.05)
        self.assertEqual(
            fixed_frontier([{"tokens": 0, "ok": 0.5}, {"tokens": 20, "ok": 1.0}], 10), 0.75
        )


if __name__ == "__main__":
    unittest.main()
