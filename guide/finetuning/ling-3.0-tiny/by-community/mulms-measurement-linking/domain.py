"""Additional leave-one-domain-out (LODO) evaluation. No domain metadata enters prompts."""

import argparse
import gc
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit import paired
from corpus import lines, read, save, sha, write
from experiment import register, reload_check, settings, unload
from ling import Guard, load_model, vram
from metrics import dataset, decode, prop_vocab, rows_of, score
from scoring import pairs, summary
from train import evaluate, load_cache, train_one


def folds(data):
    tr = lines(Path(data) / "train.input.jsonl")
    seen = {x["domain"] for x in tr}
    return sorted(seen)


def check(out, domains):
    for d in domains:
        conf = read(out / ("without_" + d) / "config.json")
        if (
            conf["excluded_domain"] != d
            or d in conf["training_domains"]
            or d in conf["selection_domains"]
        ):
            raise ValueError("Domain leakage")
    return register(out, ["without_" + d for d in domains])


def fit(a, model, guard, domains):
    out = Path(a.out)
    cfg = settings(a)
    train = load_cache(a.features, "train")
    dev = load_cache(a.features, "validation")
    for domain in domains:
        tag = "without_" + domain
        guard.watch(force=True)
        state = out / tag / "complete.json"
        if state.exists():
            if read(state)["sha"] != sha(out / tag / "adapter" / "adapter_model.safetensors"):
                raise ValueError("Stale fold checkpoint")
            print(tag, "already validated", flush=True)
            continue
        trained = train_one(
            model,
            guard,
            SimpleNamespace(**cfg, variant="tuned", omit=domain, smoke=False),
            train,
            dev,
        )
        model = unload(trained)
        del trained
        model, arr = reload_check(
            model, guard, a, tag, "validation", np.load(out / tag / "validation.npy")
        )
        save(state, {"sha": sha(out / tag / "adapter" / "adapter_model.safetensors")})
        gc.collect()
    save(out / "domain_frozen.json", check(out, domains))
    return model


def assess(a, model, guard, domains):
    from peft import PeftModel

    out = Path(a.out)
    xs, gold, order = pairs(a.data, "test", a.features)
    cache = load_cache(a.features, "test")
    raw = np.full((len(order), 2), np.nan, dtype=np.float32)
    count = np.zeros(len(order), dtype=np.int64)
    for domain in domains:
        tag = "without_" + domain
        ids = [u for u, (x, i, j, k) in enumerate(order) if x["domain"] == domain]
        if not ids:
            continue
        guard.watch(force=True)
        peft = PeftModel.from_pretrained(
            model, str((out / tag / "adapter").resolve()), local_files_only=True, is_trainable=False
        ).eval()
        raw[ids] = evaluate(model, guard, cache, indices=ids)
        count[ids] += 1
        model = unload(peft)
        del peft
        print("Held out", domain, len(ids), "queries", flush=True)
    if not (count == 1).all() or not np.isfinite(raw).all():
        raise ValueError("Incomplete out-of-domain assignment")
    (out / "lodo").mkdir(exist_ok=True)
    np.save(out / "lodo" / "test.npy", raw)
    pred, _ = summary(a.data, "test", a.features, raw, "lodo", out)
    plain, _ = decode(xs, lines(out / "test_tuned.jsonl"))
    grouped = {}
    for domain in domains:
        sub = [x for x in xs if x["domain"] == domain]
        if not sub:
            continue
        cfg = read(out / ("without_" + domain) / "config.json")
        grouped[domain] = dict(
            train_queries=cfg["selected"],
            selection_sentences=cfg["selection_n"],
            full=score(sub, gold, plain)["metrics"]["all"],
            held_out=score(sub, gold, pred)["metrics"]["all"],
        )
    save(
        out / "domain_comparison.json",
        dict(details=grouped, full_to_held_out=paired(xs, gold, plain, pred)),
    )
    return model


def light(a, domains):
    from baselines import logit

    out = Path(a.out)
    train, gt = dataset(a.data, "train")
    xs, gold = dataset(a.data, "test")
    pred = {}
    for domain in domains:
        dest = [x for x in xs if x["domain"] == domain]
        if not dest:
            continue
        source = [x for x in train if x["domain"] != domain]
        pred.update(logit(source, {x["uid"]: gt[x["uid"]] for x in source}, dest))
        print("Held-out CPU", domain, len(source), len(dest), flush=True)
    if len(pred) != len(xs):
        raise ValueError("Incomplete domain test predictions")
    save(out / "test_lodo_logit.json", score(xs, gold, pred, seen_props=prop_vocab(train)))
    write(out / "test_lodo_logit.jsonl", rows_of(xs, pred))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["fit", "test", "cpu"])
    a.add_argument("--data", default="data")
    a.add_argument("--features", default="features")
    a.add_argument("--model", default="Ling-3.0-tiny")
    a.add_argument("--out", default="runs")
    p = a.parse_args()
    t = time.monotonic()
    out = Path(p.out)
    domains = folds(p.data)
    if register(out) != read(out / "frozen.json"):
        raise RuntimeError("Need locked main models first")
    if p.stage != "fit" and check(out, domains) != read(out / "domain_frozen.json"):
        raise RuntimeError("Lock the domain folds before assessment")
    if p.stage == "cpu":
        light(p, domains)
        return
    guard = Guard()
    model = load_model(p.model, guard)
    (fit if p.stage == "fit" else assess)(p, model, guard, domains)
    save(
        out / ("domain_" + p.stage + "_runtime.json"),
        dict(last_session_s=round(time.monotonic() - t, 2), **vram()),
    )


if __name__ == "__main__":
    main()
