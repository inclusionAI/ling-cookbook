"""Lock epoch and recipe choices using only train/validation artifacts."""

import argparse
import json
from pathlib import Path
from statistics import mean

from observe import P, digest, read
from policy import (
    PRICES,
    RECIPES,
    SEEDS,
    calibrate,
    choose,
    cost_profile,
    fingerprints,
    runs,
    utility,
)


def predictions(base, rows, split, name):
    preds = read(base / "predictions" / split / (name + ".jsonl"))
    if [r["id"] for r in preds] != [r["id"] for r in rows]:
        raise ValueError(f"Wrong prediction ID order for {name}")
    recipe, seed = name.split("-")
    profile = json.loads((base / "bundles" / recipe / seed / "cost_profile.json").read_text())
    for r in preds:
        r["tokens"] = calibrate(r["tokens"], profile)
    return preds


def choices(preds, price, mode="native"):
    return [choose(r["p"], r["tokens"], price, mode) for r in preds]


def lock(base, fit_profile=False):
    data = base / "data"
    profile = cost_profile(read(data / "train.jsonl"))
    rows = read(data / "val.jsonl")
    if len(rows) != P["val"] or any(r["split"] != "val" for r in rows):
        raise ValueError("Expected validation rows")
    source = {k: digest((data / (k + ".jsonl")).read_bytes()) for k in ("train", "val")}
    metrics = {}
    bundles = {}
    for recipe, seed, name in runs():
        path = base / "bundles" / recipe / str(seed)
        cfg = json.loads((path / "bundle.json").read_text())
        history = read(path / "history.jsonl")
        if (
            len(history) != cfg["epochs"]
            or cfg["selected"] != min(history, key=lambda x: x["score"])
            or any(cfg[k] != v for k, v in source.items())
            or cfg["protocol"] != P
            or (cfg["recipe"], cfg["seed"]) != (recipe, seed)
        ):
            raise ValueError(f"Inconsistent training artifacts for {name}")
        costs = path / "cost_profile.json"
        if fit_profile and not costs.exists():
            costs.write_text(json.dumps(profile, indent=2) + "\n")
        if json.loads(costs.read_text()) != profile:
            raise ValueError("Wrong cost calibration")
        bundles[name] = fingerprints(path)
        preds = predictions(base, rows, "val", name)
        values = []
        for price in PRICES:
            idx = choices(preds, price)
            values.append(
                mean(utility(q["ok"][j], q["tokens"][j], price) for q, j in zip(rows, idx))
            )
        metrics[name] = {
            "epoch": cfg["selected"]["epoch"],
            "utility": values,
            "parameters": cfg["head"] + cfg["lora"],
        }
    score = {r: mean(v for s in SEEDS for v in metrics[f"{r}-{s}"]["utility"]) for r in RECIPES}
    return {
        "recipe": max(score, key=score.get),
        "seed": P["seed"],
        "prices": list(PRICES),
        "mean_native_utility": score,
        "val": metrics,
        "bundles": bundles,
        "labels": source,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    args = p.parse_args()
    folder = args.root / "results"
    folder.mkdir(parents=True, exist_ok=True)
    result = lock(args.root, fit_profile=True)
    path = folder / "selection.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("Existing lock differs. Start a separate experiment.")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result["recipe"], result["mean_native_utility"])
