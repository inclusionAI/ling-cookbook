"""Reload saved weights and run full, question-only inference on one split."""

import argparse
import json
from pathlib import Path

import torch

from backbone import extract, load
from observe import P, dump, read
from policy import RECIPES, SEEDS, fingerprints
from tuning import restore


def run(args):
    name = f"{args.recipe}-{args.seed}"
    path = args.bundles / args.recipe / str(args.seed)
    if args.split == "test":
        lock = json.loads((args.results / "selection.json").read_text())
        if lock["bundles"][name] != fingerprints(path):
            raise ValueError("Weights changed after selection")
    rows = [q for q in read(args.data / "questions.jsonl") if q["split"] == args.split]
    if len(rows) != P[args.split]:
        raise ValueError("Incomplete question set")
    tok, net = load(args.model)
    net, head, info = restore(path, net)
    if (info["recipe"], info["seed"]) != (args.recipe, args.seed):
        raise ValueError("Wrong bundle")
    features = extract(tok, net, [q["question"] for q in rows])
    with torch.no_grad():
        p, t = head.predict(torch.stack([x[1] for x in features]).cuda())
    preds = [
        {"id": q["id"], "p": a, "tokens": b, "size": len(x[0])}
        for q, x, a, b in zip(rows, features, p.tolist(), t.tolist(), strict=True)
    ]
    if args.recipe == "head" and args.seed == P["seed"]:
        for r, x in zip(preds, features):
            r["raw"] = x[2].tolist()
    folder = args.predictions / args.split
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder / (name + ".jsonl"), preds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", choices=RECIPES, required=True)
    p.add_argument("--seed", type=int, default=P["seed"], choices=SEEDS)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--model", default=P["router"])
    for k in ("data", "bundles", "predictions", "results"):
        p.add_argument("--" + k, type=Path, default=Path(k))
    run(p.parse_args())
