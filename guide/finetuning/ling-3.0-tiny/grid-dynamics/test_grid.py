"""Small executable specification; no downloads, CUDA, conftest, or pytest."""

import hashlib
import json
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import copy_state, no_push, parse, score
from world import ACTIONS, SPLITS, Board, compact, examples, export, generate, step


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        self.b = Board(5, ((0, 1), (2, 3)))
        self.s = (1, 1, 2, 1)

    def test_motion(self):
        self.assertEqual(step(self.b, self.s, "D"), ((1, 2, 2, 1), "walk"))
        self.assertEqual(step(self.b, self.s, "U"), ((1, 0, 2, 1), "walk"))
        self.assertEqual(step(self.b, self.s, "R"), ((2, 1, 3, 1), "push"))
        self.assertEqual(step(self.b, self.s, "L"), (self.s, "wall_or_edge"))

    def test_wall_edge_and_blocked_push(self):
        for s, a, event in [
            ((1, 0, 1, 2), "U", "wall_or_edge"),
            ((3, 1, 4, 1), "R", "blocked_push"),
            ((2, 1, 2, 2), "D", "blocked_push"),
        ]:
            self.assertEqual(step(self.b, s, a), (s, event))

    def test_exhaustive_small_board(self):
        for s in product(range(self.b.n), repeat=4):
            if not self.b.valid(s):
                continue
            for a, (dx, dy) in ACTIONS.items():
                result, event = step(self.b, s, a)
                self.assertTrue(self.b.valid(result))
                moved = tuple(v - u for u, v in zip(s, result))
                self.assertIn(moved, [(0, 0, 0, 0), (dx, dy, 0, 0), (dx, dy, dx, dy)])
                if event == "push":
                    self.assertEqual(result[:2], s[2:])

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            step(self.b, self.s, "?")
        with self.assertRaises(ValueError):
            step(self.b, (1, 1, 1, 1), "R")

    def test_parse_not_repaired(self):
        self.assertEqual(parse(self.b, "[1, 1, 2, 1]"), self.s)
        for raw in [
            "x",
            "null",
            "[1,1,2]",
            "[1,1,2,1] done",
            "[1,1,1,1]",
            "[0,1,2,1]",
            "[1,1,5,1]",
            "[1.0,1,2,1]",
            "[true,1,2,1]",
        ]:
            with self.subTest(raw=raw):
                self.assertIsNone(parse(self.b, raw))

    def test_rotation_and_reflection(self):
        key = self.b.key()
        self.assertEqual(key, Board(5, ((4, 1), (2, 3))).key())
        self.assertEqual(key, Board(5, ((3, 0), (1, 2))).key())

    def test_disjoint_balanced_splits(self):
        sets = generate()
        self.assertEqual(sets, generate())
        all_keys, all_prompts = set(), set()
        for name, groups in sets.items():
            n, count = SPLITS[name]
            self.assertEqual(len(groups), 3 * count)
            keys = {b.key() for b, s, a in groups}
            self.assertEqual(len(keys), count)
            self.assertTrue(all_keys.isdisjoint(keys))
            all_keys |= keys
            for b, s, path in groups:
                self.assertEqual(b.n, n)
                self.assertEqual(len(path), 5)
                self.assertGreater(len({step(b, s, a)[0] for a in ACTIONS}), 1)
            for prompt, target in examples(groups):
                self.assertNotIn(compact(prompt), all_prompts)
                all_prompts.add(compact(prompt))
                obs = json.loads(prompt[1]["content"])
                self.assertEqual(set(obs), {"n", "walls", "state", "action"})
                self.assertEqual(len(json.loads(target)), 4)

    def test_export_does_not_overwrite(self):
        with TemporaryDirectory() as temp:
            d = Path(temp) / "dataset"
            export(d)
            with self.assertRaises(FileExistsError):
                export(d)
            for k, (_, count) in SPLITS.items():
                lines = (d / f"{k}.jsonl").read_text(encoding="utf8").splitlines()
                self.assertEqual(len(lines), count * 12)
                self.assertEqual(
                    json.loads(lines[0])["messages"][-1]["role"], "assistant"
                )

    def test_feedback_uses_prediction(self):
        calls = []

        def stationary(b, s, a):
            calls.append(s)
            return compact(s)

        r = score([(self.b, self.s, "DUDUD")], stationary)
        self.assertEqual(calls, [self.s] * 8)
        self.assertEqual(r["path5_em"], 0)

    def test_final_recovery_is_not_exact_path(self):
        path = [(self.b, self.s, "DULLL")]
        r = score(path, copy_state)
        self.assertEqual(r["path5_em"], 0)
        self.assertEqual(r["final5_em"], 1)

    def test_invalid_is_absorbing(self):
        calls = []

        def invalid(b, s, a):
            calls.append(a)
            return "invalid"

        r = score([(self.b, self.s, "UUDDU")], invalid)
        self.assertEqual(len(calls), 4)
        self.assertEqual(r["invalid"], 4)
        self.assertEqual((r["step_em"], r["path5_em"], r["final5_em"]), (0, 0, 0))

    def test_no_push_control_exposes_imbalance(self):
        r = score(generate()["dev"], no_push)
        self.assertAlmostEqual(r["step_em"], 11 / 12)
        self.assertEqual(r["macro_event_em"], 0.75)
        self.assertAlmostEqual(r["all_actions_em"], 2 / 3)
        self.assertEqual(r["events"]["push"]["em"], 0)


class EncodingTests(unittest.TestCase):
    class Tokenizer:
        eos_token_id = 156895

        def apply_chat_template(
            self, chat, *, tokenize, add_generation_prompt, enable_thinking
        ):
            if enable_thinking or not tokenize or not add_generation_prompt:
                raise ValueError("unexpected template flags")
            return [10, 11, 12]

        def encode(self, text, *, add_special_tokens):
            if add_special_tokens:
                raise ValueError("unexpected special tokens")
            return list(text.encode("ascii"))

    def test_assistant_only_and_eos(self):
        from ling import encode_train

        result = encode_train(self.Tokenizer(), [], "[2,1,3,1]")
        answer = list(b"[2,1,3,1]") + [156895]
        self.assertEqual(result["labels"], [-100] * 3 + answer)
        self.assertEqual(result["input_ids"], [10, 11, 12] + answer)
        self.assertEqual(result["attention_mask"], [1] * (len(answer) + 3))

    def test_no_silent_truncation(self):
        from ling import encode_train

        with self.assertRaises(ValueError):
            encode_train(self.Tokenizer(), [], "a" * 512)

    def test_mapping_format(self):
        from ling import encode_prompt

        class Wrapped(self.Tokenizer):
            def apply_chat_template(self, chat, **kwargs):
                return {"input_ids": super().apply_chat_template(chat, **kwargs)}

        self.assertEqual(encode_prompt(Wrapped(), []), [10, 11, 12])


class BatchTests(unittest.TestCase):
    def test_preserve_effective_batch(self):
        from ling import accumulation_for

        for n in [1, 2, 4, 8]:
            self.assertEqual(n * accumulation_for(n), 8)
        for n in [-1, 0, 3, 16]:
            with self.assertRaises(ValueError):
                accumulation_for(n)

    def test_only_remove_tokens_after_eos(self):
        from ling import decode_suffix

        class Tok:
            eos_token_id = 99

            @staticmethod
            def decode(ids, **kwargs):
                return str(ids)

        self.assertEqual(decode_suffix(Tok(), [3, 99, 9, 9]), "[3]")
        self.assertEqual(decode_suffix(Tok(), [3, 9]), "[3, 9]")
        self.assertEqual(decode_suffix(Tok(), [99, 9]), "[]")

    def test_batch_rollouts_replay_serial_order_and_scores(self):
        from ling import batched_predictions

        groups = generate()["dev"]

        def mixed(b, s, a):
            return "bad" if a == "L" else copy_state(b, s, a)

        for predictor in (
            copy_state,
            no_push,
            mixed,
            lambda *args: "invalid",
            lambda b, s, a: compact(step(b, s, a)[0]),
        ):
            serial = []

            def collect(b, s, a):
                value = predictor(b, s, a)
                serial.append(((b, s, a), value))
                return value

            expected = score(groups, collect)
            for n in [1, 7, 16, 72]:

                def batch(block):
                    self.assertLessEqual(len(block), n)
                    return [predictor(*x) for x in block]

                rows = list(batched_predictions(groups, batch, n))
                self.assertEqual(rows, serial)
                it = iter(rows)
                self.assertEqual(score(groups, lambda *args: next(it)[1]), expected)

    def test_wrong_prediction_count_fails(self):
        from ling import batched_predictions

        with self.assertRaises(ValueError):
            batched_predictions(generate()["dev"][:1], lambda block: [], 4)


class SnapshotTests(unittest.TestCase):
    def test_kda_requires_explicit_gate_arguments(self):
        from ling import check_kda_support

        def legacy(**kwargs):
            pass

        def chunk(*, safe_gate, lower_bound, **kwargs):
            pass

        def recurrent(*, lower_bound, **kwargs):
            pass

        check_kda_support(chunk, recurrent)
        for pair in [(legacy, recurrent), (recurrent, recurrent), (chunk, legacy)]:
            with self.subTest(pair=pair), self.assertRaisesRegex(RuntimeError, "KDA"):
                check_kda_support(*pair)

    def test_manifest(self):
        from ling import CONFIG

        expected = CONFIG["sha256"]
        shards = {name for name in expected if name.endswith(".safetensors")}
        self.assertEqual(
            shards, {f"model-{n:05d}-of-00032.safetensors" for n in range(32)}
        )
        for name in (
            "model.safetensors.index.json",
            "modeling_bailing_moe_v3.py",
            "tokenizer.json",
        ):
            self.assertIn(name, expected)
        for digest in expected.values():
            self.assertRegex(digest, r"^[a-f0-9]{64}$")

    def test_verify_all_shards_and_reject_injected_adapter(self):
        from ling import verify_snapshot

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "a.safetensors"
            data = b"\x00" * (4 * 1024 * 1024) + b"a"
            expected = {shard.name: hashlib.sha256(data).hexdigest()}
            with self.assertRaisesRegex(ValueError, "Missing"):
                verify_snapshot(root, expected)
            shard.write_bytes(data)
            verify_snapshot(root, expected)
            adapter = root / "adapter_config.json"
            adapter.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "adapter"):
                verify_snapshot(root, expected)
            adapter.unlink()
            shard.write_bytes(data[:-1] + b"b")
            with self.assertRaisesRegex(ValueError, "Wrong snapshot"):
                verify_snapshot(root, expected)
            (root / "model.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "unexpected"):
                verify_snapshot(root, expected)

    def test_eval_checks_adapter_before_base_weights(self):
        script = Path(__file__).with_name("ling.py")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter"
            adapter.mkdir()
            output = root / "out"
            args = [
                sys.executable,
                "-B",
                str(script),
                "eval",
                "--model",
                tmp,
                "--reviewed-local-code",
                "--split",
                "dev",
                "--adapter",
                str(adapter),
                "--output",
                str(output),
            ]
            weights = adapter / "adapter_model.safetensors"
            config = adapter / "adapter_config.json"
            for filename, content, error in [
                (weights, b"placeholder", config.name),
                (config, b"{}", "LoRA"),
                (config, b'{"peft_type":"LORA","revision":"other"}', "revision"),
                (config, b'{"peft_type":"LORA"}', "Missing or unexpected"),
                (weights, b"", weights.name),
            ]:
                with self.subTest(expected=error):
                    filename.write_bytes(content)
                    result = subprocess.run(
                        args, capture_output=True, text=True, timeout=10
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(error, result.stderr)
                    self.assertFalse(output.exists())

    def test_smoke_refuses_test_data_or_incomplete_snapshot(self):
        script = Path(__file__).with_name("ling.py")
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "out"
            args = [
                sys.executable,
                "-B",
                str(script),
                "smoke",
                "--model",
                tmp,
                "--output",
                str(output),
                "--reviewed-local-code",
            ]
            for extra, error in [
                (["--split", "test"], "Only eval"),
                (["--adapter", tmp], "Only eval"),
                ([], "Missing or unexpected"),
            ]:
                with self.subTest(extra=extra):
                    result = subprocess.run(
                        args + extra, capture_output=True, text=True, timeout=10
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(error, result.stderr)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
