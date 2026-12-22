import unittest
from dataclasses import replace
from recovery import Case, TOOLS, cases, evaluate


class RecoveryTest(unittest.TestCase):
    def test_split(self):
        seen, tools = set(), set()
        for split, n in zip(TOOLS, [1536, 128, 256]):
            rows = list(cases(split))
            prompts = {c.prompt() for c in rows}
            self.assertEqual(len(rows), n)
            self.assertEqual(len(prompts), n)
            self.assertFalse(seen & prompts)
            self.assertFalse(tools.intersection(TOOLS[split]))
            seen.update(prompts)
            tools.update(TOOLS[split])
            self.assertEqual({c.target() for c in rows}, set("ABCDE"))

    def test_counterfactual(self):
        first = Case("查车次", 1, 0, "timeout", True, 1, True)
        last = replace(first, remaining=0)
        missing = replace(first, fault="invalid", known=False)
        self.assertEqual(first.target(), "A")
        self.assertEqual(last.target(), "C")
        self.assertEqual(replace(last, backup=False).target(), "E")
        self.assertEqual(replace(first, fault="down").target(), "C")
        self.assertEqual(missing.target(), "D")
        self.assertEqual(replace(missing, known=True).target(), "B")

    def test_policy_ceiling(self):
        result, traces = evaluate("test", Case.target)
        self.assertEqual(len(traces), 64)
        self.assertEqual(result["timeout_success"], 48 / 64)
        self.assertEqual(result["recoverable_success"], 1)
        self.assertEqual(result["mean_calls"], 2.25)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["excess_retry_rate"], 0)

    def test_retry_loop(self):
        result, traces = evaluate("test", lambda _: "A")
        self.assertEqual(result["timeout_success"], 0.5)
        self.assertEqual(result["excess_retry_rate"], 0.5)
        self.assertTrue(all(t["calls"] == 2 for t in traces))

    def test_direct_switch(self):
        result, _ = evaluate("test", lambda _: "C")
        self.assertEqual(result["timeout_success"], 0.5)
        self.assertEqual(result["mean_calls"], 1.5)
        self.assertLess(result["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
