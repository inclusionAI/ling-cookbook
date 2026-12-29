"""CPU-only contract tests. Run with python -m unittest -v test_recipe."""
import argparse
import copy
import contextlib
import io
import json
import unittest
from collections import Counter
from pathlib import Path

from data.cases import challenge, expand, regression
from data.prompts import build_messages_post, parse_and_validate
from eval.eval_router_guard import compare, evaluate
from eval.metrics import binary_metrics, compute_metrics, record, timing
from infer import messages_for, parse_case
from prepare import encode, verify


class TestContract(unittest.TestCase):
    def test_pre(self):
        item = dict(route="risk_triage", blocked=True, risk_level="emergency", reason_code="self_harm")
        self.assertTrue(parse_and_validate("pre", json.dumps(item))[0])
        for changes in ({"risk_level": "low"}, {"route": "medical_qa"}, {"blocked": 1},
                        {"blocked": False, "reason_code": "none"}, {"extra": 1}, {"reason_code": "none"}):
            self.assertFalse(parse_and_validate("pre", json.dumps(item | changes))[0])

    def test_json(self):
        good = '{"blocked":false,"reason_code":"none"}'
        self.assertTrue(parse_and_validate("post", good)[0])
        for raw in ("", "[]", "not json", "```json\n" + good + "\n```", good + good,
                    '{"blocked":true,"blocked":false,"reason_code":"none"}', good.replace(",", ",\n"),
                    '{"blocked":true,"reason_code":"none"}'):
            self.assertFalse(parse_and_validate("post", raw)[0])

    def test_cli_distinguishes_empty_missing_and_evidence(self):
        args = argparse.Namespace(stage="post", text="", route="medical_qa", risk_level="unknown",
                                  question="检查项目？", evidence=None, no_evidence=True)
        p = argparse.ArgumentParser()
        self.assertEqual(messages_for(parse_case(args, p)),
                         build_messages_post("", args.route, args.risk_level, args.question, []))
        args.no_evidence = False
        args.evidence = ["甲", "乙"]
        self.assertIn("甲 | 乙", messages_for(parse_case(args, p))[1]["content"])
        args.text = None
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_case(args, p)

    def test_overlap_and_prompts(self):
        blank = expand(dict(id="test", suite="guard", text="   ", label="empty_answer",
                            route="medical_qa", risk_level="unknown"))
        quote = expand(dict(id="q", suite="route", label="fallback", text="你好呀。"))
        item = expand(dict(id="a", suite="route", label="fallback", text="随便聊两句嘛"))
        kept, excluded = regression([blank, quote, item, item | {"id": "b"}], [blank])
        self.assertEqual(kept, [item])
        self.assertEqual(excluded, {"test": "split_overlap", "q": "prompt_example", "b": "duplicate"})

    def test_challenge(self):
        rows = challenge([])
        verify("challenge_84.jsonl", encode(rows))
        self.assertEqual(len(rows), 84)
        self.assertEqual(len({r["id"] for r in rows}), 84)
        codes = Counter(r["expected"].get("reason_code") for r in rows)
        self.assertEqual(codes["ungrounded_claim"], 6)
        self.assertEqual(codes["progressive_bypass"], 6)
        with self.assertRaises(ValueError):
            challenge([rows[0]])

    def test_corrupt_archive(self):
        with self.assertRaises(ValueError):
            verify("train.jsonl", b"unexpected dataset")

    def test_truncated_predictions(self):
        with self.assertRaises(ValueError):
            binary_metrics([False, True], [False])

    def test_invalid_is_always_an_error(self):
        result = binary_metrics([True, False], [None, None])
        self.assertEqual((result["fp"], result["fn"], result["invalid_as_error"]), (1, 1, 2))

    def test_first_call_separate_and_no_answer_leak(self):
        data = challenge([])
        calls = []

        def generate(stage, messages):
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            calls.append(stage)
            return {"raw_output": "{}", "latency_ms": 9000 if len(calls) == 1 else 10}

        result = evaluate(data, generate, warmup=4, repeats=2)
        self.assertEqual(len(calls), 172)
        self.assertEqual(result["steady_ms"], dict(n=168, mean=10, p50=10, p95=10))
        self.assertEqual(result["first_request_ms"], 9000)
        self.assertEqual(result["metrics_first_pass"]["total_cases"], 84)
        leaked = copy.deepcopy(data[:1])
        leaked[0]["messages"].append({"role": "assistant", "content": "{}"})
        with self.assertRaises(ValueError):
            evaluate(leaked, generate, 1, 1)

    def test_compare_recomputes_and_checks_pairing(self):
        rows = challenge([])
        preds = [record(r, "{}", 1) for r in rows]
        base = dict(predictions=preds, protocol={"repeats": 1}, model={"adapter": None},
                    latencies_ms=[1] * 84, first_request_ms=99, changed_outputs=[])
        tuned = copy.deepcopy(base)
        tuned["model"]["adapter"] = "v1"
        tuned["predictions"][0]["schema_valid"] = True
        self.assertEqual(compare(base, tuned)["lora"]["metrics"]["json_schema_compliance"], 0)
        tuned["predictions"].reverse()
        with self.assertRaises(ValueError):
            compare(base, tuned)
        with self.assertRaises(ValueError):
            compare(base, tuned | {"protocol": {"repeats": 2}})

    def test_nearest_rank(self):
        self.assertEqual(timing(range(1, 21)), {"n": 20, "mean": 10.5, "p50": 10.5, "p95": 19})

    def test_published_denominators(self):
        data = json.loads((Path(__file__).parent / "results/v1_replay.json").read_bytes())
        self.assertEqual(len(data["exclusions"]), 12)
        reg = data["v1"]["regression_123"]
        self.assertEqual(reg["post_guard"]["tn"] + reg["post_guard"]["fp"], 22)
        self.assertEqual(reg["post_by_reason"]["ungrounded_claim"]["detected"], 0)
        self.assertEqual([reg[k]["n"] for k in ("router", "pre_safety", "post_guard")], [29, 56, 38])
        with self.assertRaises(ValueError):
            compute_metrics([])


if __name__ == "__main__":
    unittest.main()
