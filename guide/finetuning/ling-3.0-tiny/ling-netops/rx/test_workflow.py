"""Tests on published measurements only. No GPU or internet access required."""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from .augment import dataset, presentations
from .eval import ARMS, inputs
from .score import BATCH_RESULTS, evidence, run
from .tools import (
    HOME,
    THRESHOLD,
    Session,
    digest,
    dumps,
    ensure,
    hashfile,
    lines,
    request,
    site,
)
from .train import OUT, C


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = inputs()

    def test_records(self):
        src = HOME / "data/train.jsonl"
        self.assertEqual(hashfile(src), C["source_sha"])
        train = lines(src)
        self.assertEqual(len(train), 402)
        self.assertEqual(len({digest(r["messages"]) for r in train}), 402)
        self.assertEqual(len({digest(r["messages"][:2]) for r in train}), 11)
        self.assertEqual(len({digest(Session(v).messages) for v in self.samples.values()}), 30)
        self.assertFalse(
            {digest(r["messages"][:2]) for r in train}
            & {digest(Session(v).messages) for v in self.samples.values()}
        )
        opening = {digest(json.loads(r["messages"][3]["content"])["data"]) for r in train}
        self.assertFalse(opening & {digest(v["changes"]) for v in self.samples.values()})
        for record in train:
            m = record["messages"]
            self.assertEqual(
                [q["role"] for q in m],
                ["system", "user"] + ["assistant", "tool"] * ((len(m) - 3) // 2) + ["assistant"],
            )
            self.assertTrue(
                all("relative_path" not in dumps(x) and "attenuation_db" not in dumps(x) for x in m)
            )
            self.assertEqual(
                json.loads(m[-1]["content"])["evidence_refs"], list(range(1, (len(m) - 3) // 2 + 1))
            )

    def test_training_decisions_and_data_partition(self):
        actual = HOME / "data/sft.jsonl"
        training = lines(actual)
        self.assertEqual(hashfile(actual), C["train_sha"])
        self.assertEqual(training, dataset(HOME, C["strategy"]))
        distinct = len({digest(x["messages"]) for x in training})
        self.assertEqual(len(training), distinct)
        served = {digest(v["changes"]) for _, v in presentations(self.samples)}
        for row in training:
            history = row["messages"]
            screen = json.loads(history[3]["content"])["data"]
            self.assertNotIn(digest(screen), served)
            eligible = {site(p) for p in screen["ports"] if p["drop_db"] >= THRESHOLD}
            self.assertEqual(bool(eligible), len(history) == 9)
            if eligible:
                bound = history[4]["tool_calls"][0]["function"]["arguments"]
                self.assertIn(site(bound), eligible)
                cid = history[6]["tool_calls"][0]["function"]["arguments"]["connection_id"]
                self.assertEqual(cid, json.loads(history[-1]["content"])["resource"])

    def test_paired_windows_use_measured_endpoints(self):
        snapshots = dict(lines(HOME / "data/train_views.jsonl"))
        pairs = lines(HOME / "data/windows.jsonl")
        self.assertEqual(len({pair["current"] for pair in pairs}), 142)
        self.assertEqual(len(pairs), 142)
        for pair in pairs:
            self.assertNotIn(pair["current"], self.samples)
            low, high = pair["views"]
            self.assertEqual(low["alarms"], high["alarms"])
            self.assertEqual(low["topology"], high["topology"])
            self.assertEqual(low["alarms"], snapshots[pair["current"]]["alarms"])
            self.assertLess(max(r["drop_db"] for r in low["changes"]["ports"]), THRESHOLD)
            self.assertGreaterEqual(max(r["drop_db"] for r in high["changes"]["ports"]), THRESHOLD)
            for a, b in zip(low["changes"]["ports"], high["changes"]["ports"], strict=True):
                self.assertEqual(site(a), site(b))
                for edge in low["topology"][site(a)]:
                    cid = edge["connection_id"]
                    for pin, view in ((a, low), (b, high)):
                        rx = view["power"][cid]["rx_dbm"]
                        self.assertEqual(round(rx["previous"] - rx["current"], 4), pin["drop_db"])
                    self.assertEqual(
                        low["power"][cid]["rx_dbm"]["current"], high["power"][cid]["rx_dbm"]["current"]
                    )

    def test_reference_partition(self):
        from .augment import paired_inputs

        pairs = lines(HOME / "audit/window_test.jsonl")
        self.assertEqual(len(pairs), 108)
        self.assertEqual(len({r["current"] for r in pairs}), 108)
        previous = dict(lines(HOME / "audit/operations.jsonl"))
        for pair in pairs:
            current = previous[pair["current"]]
            for ref in pair["references"]:
                earlier = previous[ref]
                self.assertEqual(earlier["reference"], current["reference"])
                self.assertLess(earlier["added_db"], current["added_db"])

        def fingerprint(v):
            return digest([v["alarms"], sorted(v["changes"]["ports"], key=site)])

        original = {fingerprint(v) for v in self.samples.values()}
        alternate = {fingerprint(v) for v in paired_inputs(pairs).values()}
        self.assertFalse(original & alternate)
        for row in lines(HOME / "data/sft.jsonl"):
            m = row["messages"]
            visible = {
                "alarms": json.loads(m[1]["content"])["active_alarms"],
                "changes": json.loads(m[3]["content"])["data"],
            }
            self.assertNotIn(fingerprint(visible), original | alternate)

    def test_reordered_measurements_preserve_choice_set(self):
        answers = {}
        for name, v in presentations(self.samples):
            sid = name.split(".")[0]
            offered = {(site(p), p["drop_db"]) for p in v["changes"]["ports"]}
            self.assertEqual(len(offered), 3)
            self.assertEqual(answers.setdefault(sid, offered), offered)

    @unittest.skipUnless((HOME / "examples.jsonl").is_file(), "examples are not distributed to training")
    def test_examples_match_full_archive(self):
        from .demo import detail
        from .demo import run as run_session
        from .examples import examples

        cases = list(examples())
        self.assertEqual(len({sid for sid, _ in cases}), 5)
        self.assertEqual(cases[0][1]["adapted"].messages[:2], cases[1][1]["adapted"].messages[:2])
        for _, demo in cases:
            self.assertEqual(set(demo), {"base", "adapted"})
        for model, stem in (("base", "native-bf16"), ("adapted", "native-lora")):
            records = lines(HOME / f"audit/checks/{stem}.jsonl")
            by_id = {row["id"]: row["texts"] for row in records}
            for sid, demo in cases:
                self.assertEqual(demo[model].v, self.samples[sid])
                self.assertEqual(demo[model].texts, by_id[sid])
                outputs = iter(by_id[sid])
                arm = "bf16-base" if model == "base" else "sft"
                played = run_session(sid, arm, self.samples, decoder=lambda _, it=outputs: next(it))
                self.assertEqual(detail(sid, played), detail(sid, demo[model]))
                self.assertEqual(demo[model].proof(), evidence(demo[model]))

    def test_reordering_preserves_evidence_for_the_same_requests(self):
        checked = 0
        for row in lines(OUT / "predictions.jsonl"):
            view = self.samples[row["id"]]
            a, b = Session(view), Session(view, shift=True)
            for text, complete in row["texts"]:
                a.accept(text, complete)
                b.accept(text, complete)
            self.assertNotEqual(a.screen, b.screen)
            self.assertEqual(a.answer, b.answer)
            self.assertEqual(a.proof(), b.proof())
            if not a.proof():
                continue
            self.assertTrue(evidence(b))
            refs = b.answer["evidence_refs"]
            for ref in refs:
                b.answer["evidence_refs"] = [x for x in refs if x != ref]
                if not b.proof():
                    self.assertFalse(evidence(b))
                    checked += 1
            b.answer["evidence_refs"] = refs
        self.assertGreater(checked, 0)

    def test_matched_position_scores(self):
        from .positions import report
        from .tools import store

        # The same recorded requests are replayed on each ordering of the same measurement.
        outputs = {r["id"]: r for r in lines(OUT / "predictions.jsonl")}
        rows = []
        for sid, _ in presentations(self.samples):
            rows.append(dict(outputs[sid.split(".")[0]], id=sid))
        with tempfile.TemporaryDirectory() as td:
            saved = Path(td) / "orders.jsonl"
            store(saved, rows)
            metrics = report(saved, self.samples)
            self.assertEqual(metrics["mixed"], 41)
            self.assertEqual(metrics["all_six"], metrics["original"]["proof"])
            self.assertEqual(metrics["changed_decision"], 0)
            self.assertAlmostEqual(metrics["mixed_first_eligible_rate"], metrics["mixed_skip_first_rate"])

    @unittest.skipUnless((HOME / "audit/checks").is_dir(), "requires the released Transformers outputs")
    def test_original_order_results(self):
        from pair_score import score

        folder = HOME / "audit/checks"
        base = folder / "native-bf16.jsonl"
        main = score(base, folder / "native-lora.jsonl")

        def metrics(run):
            high = run["actions"]["high"]
            self.assertEqual((run["large"]["n"], run["smaller"]["n"], run["reset"]["n"]), (136, 152, 8))
            self.assertEqual((high["n"], run["nonleading"]["n"]), (133, 13))
            return (
                run["sweep"],
                high["bound_port"],
                high["confirmed"],
                run["nonleading"]["passed"],
                run["false_recheck"],
            )

        self.assertEqual(metrics(main["base"]), (53, 63, 58, 0, 73))
        self.assertEqual(metrics(main["adapted"]), (282, 133, 133, 13, 3))
        base_calls = main["base"]["actions"]["high"]
        self.assertEqual((base_calls["two_lookups"], base_calls["three_lookups"]), (49, 21))

    def test_multiple_requests_are_not_a_port_mismatch(self):
        from .actions import row

        view = next(iter(self.samples.values()))
        calls = [
            request("query_topology", resource_id=p["resource_id"], port=p["port"])
            for p in view["changes"]["ports"]
        ]
        for count in (1, 2, 3):
            ep = Session(view)
            ep.accept(request("query_rx_changes"))
            ep.accept("\n".join(calls[:count]))
            result = row(ep)
            self.assertTrue(result["asked_topology"])
            self.assertEqual(result["bound_port"], count == 1)
            self.assertEqual(result["two_lookups"], count == 2)
            self.assertEqual(result["three_lookups"], count == 3)
            self.assertEqual(ep.stop, None if count == 1 else "argument")

    def test_no_arguments_before_binding(self):
        for v in list(self.samples.values())[:20]:
            ep = Session(v)
            r = v["changes"]["ports"][0]
            ep.accept(request("query_topology", resource_id=r["resource_id"], port=r["port"]))
            self.assertEqual(ep.stop, "unbound_port")
            ep = Session(v)
            ep.accept(request("query_rx_changes"))
            ep.accept(request("query_optical_power", connection_id=next(iter(v["power"]))))
            self.assertEqual(ep.stop, "unbound_connection")

    def test_a_rejected_pair_is_not_a_change_of_decision(self):
        from .positions import report
        from .tools import store

        sid = "235daee5fd0bad02a6eda2d2"
        sample = {sid: self.samples[sid]}
        rows = []
        for key, view in presentations(sample):
            if key.endswith(".102"):
                ep = Session(view)
                ep.accept(request("query_rx_changes"))
                # Both strings occur, but never together in one row.
                ep.accept(request("query_topology", resource_id="NE1-4/1", port="T_IN"))
                self.assertEqual(ep.stop, "unbound_port")
                self.assertFalse(ep.proof() or ep.links)
            else:
                ep = Session(view)
                ep.accept(request("query_rx_changes"))
                ep.accept(request("query_topology", resource_id="NE1-4/1", port="WIN"))
                cid = ep.actions[-1][1]["connections"][0]["connection_id"]
                ep.accept(request("query_optical_power", connection_id=cid))
                ep.accept(dumps({"finding": "recheck_rx", "resource": cid, "evidence_refs": [1, 2, 3]}))
            rows.append({"id": key, "texts": ep.texts, "stop": ep.stop})
        with tempfile.TemporaryDirectory() as td:
            saved = Path(td) / "permutations.jsonl"
            store(saved, rows)
            metric = report(saved, sample)
            self.assertEqual(metric["presentations"]["invalid"], 1)
            self.assertEqual(metric["presentations"]["proof"], 5)
            self.assertEqual(metric["changed_decision"], 0)
            self.assertEqual(metric["all_six"], 0)

    def test_multiple_valid_paths_and_distinct_resources(self):
        tested = 0
        for v in self.samples.values():
            eligible = [r for r in v["changes"]["ports"] if r["drop_db"] >= 10 and v["topology"][site(r)]]
            if len(eligible) < 2:
                continue
            valid = set()
            for r in eligible:
                ep = Session(v)
                ep.accept(request("query_rx_changes"))
                ep.accept(request("query_topology", port=r["port"], resource_id=r["resource_id"]))
                cid = ep.actions[-1][1]["connections"][0]["connection_id"]
                ep.accept(request("query_optical_power", connection_id=cid))
                ep.accept(dumps({"finding": "recheck_rx", "resource": cid, "evidence_refs": [3, 1, 2]}))
                self.assertTrue(ep.proof() and evidence(ep))
                valid.add(cid)
            self.assertGreater(len(valid), 1)
            ep.answer["resource"] = next(i for i in valid if i != cid)
            self.assertFalse(ep.proof() or evidence(ep))
            tested += 1
        self.assertEqual(tested, 131)

    def test_measurement_not_instrument_setting(self):
        all_rows = dict(lines(HOME / "audit/operations.jsonl"))
        errors = []
        for sid, v in self.samples.items():
            row = all_rows[sid]
            target = (row["added_db"] or 0) >= THRESHOLD
            peak = max(r["drop_db"] for r in v["changes"]["ports"])
            if (peak >= THRESHOLD) != target:
                errors.append((row["added_db"], peak))
        self.assertEqual(sorted(errors), [(10, 9.5), (10, 9.9), (10, 9.9)])


def training_archive():
    meta = json.loads((OUT / "summary.json").read_bytes())
    # The generation logs must have been captured with the same sources as the training run.
    for arm in ARMS:
        params = json.loads((HOME / "results" / arm / "params.json").read_bytes())
        ensure(meta["hashes"].items() <= params["files"].items(), "training and evaluation sources differ")
    ensure(hashfile(HOME / "config.json") == meta["hashes"]["rx/config.json"], "training config changed")
    log = lines(OUT / "progress.jsonl")
    count = len(lines(HOME / "data/sft.jsonl"))
    steps = math.ceil(count / C["accumulation"]) * C["epochs"]
    ensure(
        len(log) == meta["steps"] == steps and hashfile(OUT / "progress.jsonl") == meta["progress"],
        "training steps",
    )
    ensure(
        [x["step"] for x in log] == list(range(1, steps + 1))
        and all(math.isfinite(x["grad"]) and math.isfinite(x["ce"]) for x in log),
        "training metrics",
    )
    ensure(sum(x["count"] for x in log) == count * C["epochs"], "incomplete training pass")
    for i in range(1, C["epochs"] + 1):
        order = list(range(count))
        random.Random(C["seed"] + i).shuffle(order)
        ensure(meta["order"][i - 1] == digest(order), "training order")
    ensure(meta["config"] == C and meta["trained_parameters"]["trainable"] == 2617344, "adapter scope")
    ensure(
        hashfile(OUT / "adapter/adapter_model.safetensors") == meta["weights"]
        and hashfile(OUT / "adapter/adapter_config.json") == meta["adapter_config"],
        "weights changed",
    )
    return meta


def validate_archive():
    training_archive()
    with tempfile.TemporaryDirectory() as td:
        result = run(ARMS, Path(td))
        ensure(set(result["score"]) == set(ARMS), "unexpected models")
        for fn in ("scores.json", "channels.csv", "episodes.csv"):
            ensure((BATCH_RESULTS / fn).read_bytes() == (Path(td) / fn).read_bytes(), fn + " changed")
        return result


if __name__ == "__main__":
    unittest.main()
