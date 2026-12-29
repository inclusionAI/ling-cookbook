"""Repeat the three main treatments at two further seeds. Keep seed 42 as the primary result."""

import argparse
import gc
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit import link_stats
from corpus import VALUE, read, save, sha
from experiment import ARMS, register, reload_check, settings, unload
from ling import Guard, load_model, vram
from metrics import dataset, decode, lines
from scoring import publish_eval
from train import load_cache, train_one

EXTRA = (137, 2026)


def args_for(a, seed):
    return SimpleNamespace(**{**vars(a), "out": Path(a.out) / ("seed_" + str(seed))})


def locks(a):
    return {str(s): register(args_for(a, s).out) for s in EXTRA}


def fit(a, model, guard):
    train = load_cache(a.features, "train")
    val = load_cache(a.features, "validation")
    for seed in EXTRA:
        opt = args_for(a, seed)
        config = settings(opt)
        config["seed"] = seed
        print("Seed", seed, flush=True)
        full = {}
        for tag in ARMS:
            guard.watch(force=True)
            state = opt.out / tag / "complete.json"
            if not state.exists():
                ft = train_one(
                    model, guard, SimpleNamespace(**config, variant=tag, smoke=False), train, val
                )
                model = unload(ft)
                del ft
                gc.collect()
                save(state, dict(sha=sha(opt.out / tag / "adapter" / "adapter_model.safetensors")))
            if read(state)["sha"] != sha(opt.out / tag / "adapter" / "adapter_model.safetensors"):
                raise ValueError("Stale replica checkpoint")
            model, arr = reload_check(
                model, guard, opt, tag, "validation", np.load(opt.out / tag / "validation.npy")
            )
            full[tag] = arr
        publish_eval(a.data, a.features, "validation", opt.out, full)
        save(opt.out / "frozen.json", register(opt.out))
    save(Path(a.out) / "replica_frozen.json", locks(a))


def stats(a):
    out = Path(a.out)
    xs, refs = dataset(a.data, "test")
    tr, _ = dataset(a.data, "train")
    values = {}
    for seed in (42, *EXTRA):
        folder = out if seed == 42 else args_for(a, seed).out
        values[str(seed)] = {}
        for tag in ARMS:
            m = read(folder / ("test_" + tag + ".json"))
            p, issues = decode(xs, lines(folder / ("test_" + tag + ".jsonl")))
            if any(issues.values()):
                raise ValueError("Invalid edge")
            info = link_stats(xs, refs, p, tr)
            selection = read(folder / tag / "selection.json")
            values[str(seed)][tag] = dict(
                epoch=selection["epoch"],
                dev=selection["f1"],
                micro_f1=m["metrics"]["all"]["f1"],
                pv_f1=m["metrics"][VALUE]["f1"],
                pv_recall=m["metrics"][VALUE]["recall"],
                owner_exact=m["ambiguous_owner_exact"],
                competitive_fp=m["competing_owner_fp"],
                multi_exact=m["multi_pv_exact"],
                path_f1=info["paths"]["f1"],
            )
    combined = {}
    for tag in ARMS:
        block = {}
        for key in values["42"][tag]:
            if key == "epoch":
                continue
            a1 = [v[tag][key] for v in values.values()]
            block[key] = dict(
                mean=float(np.mean(a1)), sd=float(np.std(a1, ddof=1)), min=min(a1), max=max(a1)
            )
        combined[tag] = block
    save(out / "test_seeds.json", dict(per_seed=values, summary=combined))
    return combined


def test(a, model, guard):
    for seed in EXTRA:
        opt = args_for(a, seed)
        print("Seed", seed, flush=True)
        outputs = {}
        for tag in ARMS:
            guard.watch(force=True)
            model, arr = reload_check(model, guard, opt, tag, "test")
            outputs[tag] = arr
            np.save(opt.out / tag / "test.npy", arr)
        publish_eval(a.data, a.features, "test", opt.out, outputs)
    combined = stats(a)
    print("Replicas", {k: v["micro_f1"] for k, v in combined.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "test"])
    p.add_argument("--model", default="Ling-3.0-tiny")
    p.add_argument("--out", default="runs")
    p.add_argument("--data", default="data")
    p.add_argument("--features", default="features")
    a = p.parse_args()
    out = Path(a.out)
    if register(out) != read(out / "frozen.json"):
        raise ValueError("Missing main model freeze")
    if a.stage == "test" and locks(a) != read(out / "replica_frozen.json"):
        raise ValueError("Replica freeze mismatch")
    start = time.monotonic()
    guard = Guard()
    model = load_model(a.model, guard)
    (fit if a.stage == "fit" else test)(a, model, guard)
    save(
        out / ("replica_" + a.stage + "_runtime.json"),
        dict(last_session_s=round(time.monotonic() - start, 2), **vram()),
    )


if __name__ == "__main__":
    main()
