"""Offline regression tests. No package installation, model or account needed."""
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import sys
import types

import recipe
import unittest
from collections import Counter
from itertools import islice

from netops import (GROUPS, SCENES, call, cases, compact, episode, execute,
                    parse, summary, turn_score)
from recipe import encode


def replay(steps):
    steps = iter(steps)
    return lambda history: compact(next(steps))


class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.a, self.b = islice(cases("test"), 2)
        self.binding = self.a["state"]["lookup"]
        self.lookup = call("lookup", self.a["service"])
        self.status = call("status", self.binding["onu"])
        self.optics = call("optics", self.binding["onu"])
        self.peers = call("peers", self.binding["pon"])

    def test_held_out_and_replay(self):
        ids = set()
        for split, size in GROUPS.items():
            batch = list(cases(split))
            self.assertEqual(Counter(x["truth"] for x in batch), dict.fromkeys(SCENES, size))
            current = {x["service"] for x in batch}
            self.assertEqual(len(current), 4 * size)
            self.assertFalse(current & ids)
            ids |= current
            traces = [episode(c) for c in batch]
            self.assertEqual(summary(traces)["pair_success"], 1)
            self.assertEqual(summary(traces)["counts"]["calls"], size * 30)
            for a, b in zip(batch[::2], batch[1::2]):
                self.assertEqual(a["ticket"], b["ticket"])
                self.assertEqual(a["state"]["lookup"], b["state"]["lookup"])
                self.assertNotEqual(a["truth"], b["truth"])

    def test_counterfactual(self):
        path = [self.lookup, self.status, self.optics, self.peers, {"diagnosis": "drop"}]
        a = episode(self.a, replay(path))
        b = episode(self.b, replay(path))
        self.assertEqual(a["outcome"], "success")  # optics before peers is valid
        self.assertEqual(b["outcome"], "wrong_answer")
        self.assertEqual(summary([a, b])["pair_success"], 0)

    def test_unsupported_and_budget(self):
        self.assertEqual(episode(self.a, replay([{"diagnosis": "drop"}]))["outcome"], "unsupported")
        r = episode(self.a, replay([self.lookup] * 8))
        self.assertEqual(r["outcome"], "budget")
        self.assertEqual(r["counts"]["calls"], 7)
        self.assertEqual(r["counts"]["repeat"], 6)

    def test_parameter_validation(self):
        for bad in [self.optics, call("lookup", "different"), {"name": [], "arguments": {}},
                    {"name": "delete", "arguments": {}}, dict(self.lookup, extra=1), None]:
            self.assertIn("error", execute(self.a, bad, {}))
        self.assertIsNone(parse('{"name":"status","name":"lookup"}'))
        r = episode(self.a, replay([call("lookup", "unbound"), self.lookup, self.status,
                                    self.peers, self.optics, {"diagnosis": "drop"}]))
        self.assertEqual(r["outcome"], "success")
        self.assertEqual(r["counts"]["invalid_binding"], 1)

    def test_stale_alarm(self):
        power = next(c for c in cases("test") if c["truth"] == "power")
        power["state"]["alarms"]["cleared"] = ["BOARD_DOWN"]
        device = power["state"]["lookup"]
        r = episode(power, replay([call("lookup", power["service"]), call("status", device["onu"]),
                                   call("peers", device["pon"]), call("alarms", device["olt"]),
                                   {"diagnosis": "olt"}]))
        self.assertEqual(r["outcome"], "wrong_answer")

    def test_gold_prefix(self):
        r = episode(self.a)
        counts = turn_score(r, replay([self.lookup, call("status", "wrong"), self.peers, self.optics]))
        self.assertEqual(counts, {"turns": 4, "tool_correct": 4, "exact": 3})

    def test_policy_cannot_read_state(self):
        def policy(history):
            self.assertEqual([r["role"] for r in history], ["system", "user"])
            self.assertEqual(history[-1]["content"], self.a["ticket"])
            history[-1]["content"] = "mutated"
            return '{"diagnosis":"unknown"}'
        self.assertEqual(episode(self.a, policy)["messages"][1]["content"], self.a["ticket"])

    def test_resume_and_reporting_with_fake_outputs(self):
        # Exercise the two evaluation protocols and file handling without a GPU.
        fake = types.SimpleNamespace(set_seed=lambda n: None)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.dict(sys.modules, transformers=fake), patch.object(recipe, "RUN", Path(directory)), \
                patch.object(recipe, "load_model", return_value=(None, None)) as load, \
                patch.object(recipe, "generator", return_value=lambda _: "bad json"):
            recipe.evaluate(False, "dev", 1)
            recipe.evaluate(False, "dev", 1)
            self.assertEqual(load.call_count, 1)
            root = Path(directory) / "dev-1"
            metrics = recipe.load_json(root / "base/metrics.json")
            self.assertEqual(metrics["success"], 0)
            self.assertIsNone(metrics["argument_accuracy"])
            self.assertEqual(metrics["gold_prefix"]["turns"], 30)
            adapter = Path(directory) / "fake"
            adapter.mkdir()
            for filename in ("adapter_model.safetensors", "adapter_config.json"):
                (adapter / filename).touch()
            with patch.object(recipe, "adapter_path", return_value=adapter):
                recipe.evaluate(True, "dev", 1)
            recipe.report("dev", 1)
            self.assertIn("n/a", (root / "comparison.md").read_text())

    def test_teacher_no_redirects_and_request_limit(self):
        from teacher import Teacher
        conf = {"TEACHER_BASE_URL": "https://api.deepseek.com",
                "TEACHER_API_KEY": "dummy", "TEACHER_MODEL": "deepseek-flash"}
        with patch.dict("os.environ", conf), patch("teacher.http.client.HTTPSConnection") as connect:
            policy = Teacher(2)
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 302
            with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
                policy([])
            response.status = 200
            response.read.return_value = compact({"choices": [{"finish_reason": "stop",
                "message": {"content": compact(self.lookup)}}]})
            self.assertEqual(parse(policy([{"role": "tool", "content": "{}"}])), self.lookup)
            with self.assertRaisesRegex(RuntimeError, "cap reached"):
                policy([])
            self.assertEqual((conn.request.call_count, conn.close.call_count, policy.requests),
                             (2, 2, 2))
            self.assertEqual(conn.request.call_args.args, ("POST", "/chat/completions"))
            self.assertEqual(parse(conn.request.call_args.kwargs["body"])["messages"][0]["role"],
                             "user")

    def test_zenmux_chat_protocol(self):
        from teacher import Teacher
        conf = {"TEACHER_BASE_URL": "https://zenmux.ai/api/v1", "TEACHER_API_KEY": "dummy"}
        with patch.dict("os.environ", conf, clear=True), patch("teacher.http.client.HTTPSConnection") as connect:
            policy = Teacher(64)
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.return_value = compact({"choices": [{"finish_reason": "stop",
                "message": {"content": compact(self.lookup)}}]})
            for _ in range(64):
                policy([{"role": "user", "content": "JSON"}])
            with self.assertRaisesRegex(RuntimeError, "cap reached"):
                policy([])
            self.assertEqual(conn.request.call_count, 64)
            connect.assert_called_with("zenmux.ai", 443, timeout=60)
            self.assertEqual(conn.request.call_args.args, ("POST", "/api/v1/chat/completions"))
            payload = parse(conn.request.call_args.kwargs["body"])
            self.assertEqual(payload["model"], "deepseek/deepseek-v4.1-flash")
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            self.assertEqual(payload["reasoning"], {"enabled": False})
            self.assertNotIn("thinking", payload)

    def test_teacher_replay(self):
        from teacher import collect, mix
        actions = []
        population = list(islice(cases("train"), 8))
        for c in population:
            seq = [parse(m["content"]) for m in episode(c)["messages"]
                   if m["role"] == "assistant"]
            if c["truth"] == "drop":
                seq[2], seq[3] = seq[3], seq[2]
            if c["truth"] == "power":
                seq = [seq[-1]]
            actions.extend(seq)
        policy = replay(actions)
        policy.model = "mock"
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            output = Path(d) / "teacher.json"
            collect(policy, 1, output)
            rows, meta = mix(output)
            self.assertEqual((len(rows), meta["accepted"], meta["changed"]), (800, 7, 1))
            bundle = parse(output.read_text())
            bundle["actions"][0][0]["arguments"]["service"] = "fabricated"
            output.write_text(compact(bundle))
            with self.assertRaises(ValueError):
                mix(output)

    def test_assistant_only_mask(self):
        class ToyTokenizer:
            eos_token_id = ord("~")

            def encode(self, text, **kwargs):
                return list(map(ord, text))

            def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
                content = "".join(m["role"] + ":" + m["content"] + "~" for m in messages)
                return content + ("assistant:" if add_generation_prompt else "")
        messages = episode(self.a)["messages"]
        ids, labels = encode(ToyTokenizer(), messages)
        expected = "".join(m["content"] + "~" for m in messages if m["role"] == "assistant")
        self.assertEqual("".join(chr(t) for t in labels if t != -100), expected)
        self.assertEqual(len(ids), len(labels))


if __name__ == "__main__":
    unittest.main()
