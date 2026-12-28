"""Additional CPU-only checks on the archived development trials and standard BF16 predictions."""

import hashlib
import json

from pair_score import replay, score

from .augment import dataset, paired_inputs, presentations
from .eval import inputs
from .positions import DEV_SERIES, detailed, development, report
from .score import read_episodes
from .tools import HOME, THRESHOLD, digest, dumps, ensure, hashfile, lines, site
from .train import OUT


def fingerprint(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update((dumps(row) + "\n").encode())
    return h.hexdigest()


def development_run(path, variant):
    method = "orders" if variant in ("weighted", "turn") else variant
    training = dataset(HOME, method, DEV_SERIES)
    views = development()[1]
    shown = dict(presentations(views))
    summary = json.loads((path / "summary.json").read_bytes())
    cfg = summary["config"]
    evaluation = json.loads((path / "params.json").read_bytes())
    ensure(cfg["train_sha"] == fingerprint(training), "training file changed")
    ensure(cfg["eval_sha"] == evaluation["views"] == fingerprint(shown.items()), "different orders")
    ensure(cfg.get("branch_weight", 1) == (12 if variant == "weighted" else 1), "wrong loss")
    ensure(cfg.get("turn_mix", 0) == (0.5 if variant == "turn" else 0), "wrong turn objective")
    ensure(evaluation["adapter"] == summary["weights"] and not evaluation["shift"], "wrong adapter")
    ensure(summary["progress"] == hashfile(path / "progress.jsonl"), "changed training trace")
    ensure(len(training) == summary["training"]["count"], "different exposure count")
    read_episodes(path, evaluation, shown)
    metrics = report(path / "predictions.jsonl", views)
    return dict(records=len(training), steps=summary["steps"], **metrics)


def study():
    root = HOME / "audit/development"
    for name in ("original", "repeat", "orders", "weighted", "turn", "fixed", "windows"):
        yield name, development_run(root / name, name)


def check_orders(path, reference):
    original = lines(reference)
    variants = lines(path)
    base = {r["id"]: r["texts"] for r in original}
    shown = {r["id"][:-4]: r["texts"] for r in variants if r["id"].endswith(".012")}
    ensure(shown == base, "original-order transcript mismatch")


def pair_check(path):
    pairs = lines(HOME / "audit/window_test.jsonl")
    views = paired_inputs(pairs)
    ensure(views == dict(lines(HOME / "data/paired_views.jsonl")), "different matched views")
    raw = replay(path, views)
    both = low = high = flips = 0
    for pair in pairs:
        x, y = pair["views"]

        def scope(v):
            return v["alarms"], v["changes"]["compared"], [site(p) for p in v["changes"]["ports"]]

        ensure(scope(x) == scope(y) and x["topology"] == y["topology"], "changed receiver list")
        for cid in x["power"]:
            ensure(
                x["power"][cid]["rx_dbm"]["current"] == y["power"][cid]["rx_dbm"]["current"],
                "current measurement changed",
            )
        a, b = [raw[digest([pair["current"], ref])[:24]] for ref in pair["references"]]
        ensure(a["peak"] < THRESHOLD <= b["peak"], "threshold not crossed")
        both += a["proof"] and b["proof"]
        low += a["proof"]
        high += b["proof"]
        flips += a["answer"] == "below_limit" and b["answer"] == "recheck_rx"
    return {
        "n": len(pairs),
        "supported_stop": low,
        "supported_recheck": high,
        "both": both,
        "correct_change": flips,
    }


def unbound_receivers(path, views):
    """Count rejected device/port combinations, separating cases with no threshold ambiguity."""
    failures = [r for r in lines(path) if r["stop"] == "unbound_port"]
    keys = [r["id"].split(".")[0] for r in failures]
    all_eligible = sum(all(p["drop_db"] >= THRESHOLD for p in views[sid]["changes"]["ports"]) for sid in keys)
    return {"presentations": len(keys), "observations": len(set(keys)), "all_eligible": all_eligible}


def standard():
    folder = HOME / "audit/checks"
    views = inputs()
    settings = dict(lines(HOME / "audit/operations.jsonl"))
    meta = json.loads((folder / "inference.json").read_bytes())
    ensure(meta["adapter"] == hashfile(OUT / "adapter/adapter_model.safetensors"), "wrong adapter")
    ensure(meta["script"] == hashfile(HOME.parent / "hf_inference.py"), "different generation code")
    ensure(meta["training"] == hashfile(HOME / "data/sft.jsonl"), "wrong training corpus")
    ensure(meta["paired"] == hashfile(HOME / "data/paired_views.jsonl"), "wrong paired input")
    ensure(meta["observations"] == hashfile(HOME / "data/views.jsonl"), "wrong observation set")
    for name, sha in meta["predictions"].items():
        ensure(hashfile(folder / name) == sha, "different transcripts")
    base = folder / "native-bf16.jsonl"
    original = folder / "native-lora.jsonl"
    orders = folder / "native-lora-orders.jsonl"
    check_orders(orders, original)
    return {
        "native-bf16": detailed(base, views, settings),
        "native-lora": {
            "pair": score(base, original),
            "errors": detailed(original, views, settings),
            "orders": report(orders, views),
            "controls": pair_check(folder / "native-lora-paired.jsonl"),
            "unbound": unbound_receivers(orders, views),
        },
    }


if __name__ == "__main__":
    for name, row in study():
        print(
            name,
            row["records"],
            row["steps"],
            row["original"]["proof"],
            row["all_six"],
            row["mixed_all_six"],
            row["must_skip_first"]["proof"],
        )
    print(dumps(standard()))
