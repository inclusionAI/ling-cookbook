"""Read local binary decisions as typed edges. Do not discard negative sentences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from corpus import TYPES, key, questions, read, save, sha, write
from metrics import compare, dataset, prop_vocab, rows_of, score, valid_dev


def pairs(path, split, features):
    folder = Path(features) / split
    info = read(folder / "info.json")
    if sha(Path(path) / (split + ".input.jsonl")) != info["input_sha"]:
        raise ValueError("Wrong inputs")
    xs, refs = dataset(path, split)
    order = list(questions(xs))
    if [key(*q) for q in order] != read(folder / "keys.json"):
        raise ValueError("Question order mismatch")
    return xs, refs, order


def labels(gold, order):
    return np.array([int((i, k, j) not in gold[x["uid"]]) for x, i, j, k in order], dtype=np.int64)


def predict(xs, order, logits):
    if logits.shape != (len(order), 2) or not np.isfinite(logits).all():
        raise ValueError("Incomplete model output")
    out = {x["uid"]: set() for x in xs}
    for (x, i, j, k), pos in zip(order, logits[:, 0] > logits[:, 1], strict=True):
        if pos:
            out[x["uid"]].add((i, k, j))
    return out


def summary(path, split, features, logits, name, out):
    folder = Path(out)
    xs, gold, order = pairs(path, split, features)
    train, _ = dataset(path, "train")
    known = prop_vocab(train)
    pred = predict(xs, order, logits)
    m = score(xs, gold, pred, seen_props=known)
    if split == "validation":
        dev = valid_dev(xs, train)
        m["selection"] = score(dev, gold, pred)["metrics"]["all"]
    m["classification_accuracy"] = float(
        ((logits[:, 0] <= logits[:, 1]) == labels(gold, order)).mean()
    )
    save(folder / f"{split}_{name}.json", m)
    write(folder / f"{split}_{name}.jsonl", rows_of(xs, pred))
    print(
        split,
        name,
        "all",
        m["metrics"]["all"]["f1"],
        "multi PV",
        m["metrics"]["multi:pv"]["f1"],
        flush=True,
    )
    return pred, m


def calibrate(path, features, split):
    # A threshold-only baseline captures prior shifts without updating an embedding or adapter.
    _, refs, order = pairs(path, "train", features)
    y = labels(refs, order)
    raw = np.load(Path(features) / "train" / "base.npy")
    margin = raw[:, 0] - raw[:, 1]
    thresholds = {}
    for k in TYPES:
        mask = np.array([p[-1] == k for p in order])
        a = margin[mask]
        b = y[mask] == 0

        def objective(t):
            keep = a > t
            return ((2.0 * sum(keep & b)) / (int(b.sum()) + int(keep.sum())), -abs(t))

        thresholds[k] = float(max(np.arange(-24, 24.01, 0.25), key=objective))
    xs, _, qs = pairs(path, split, features)
    pred = np.load(Path(features) / split / "base.npy").copy()
    pred[:, 0] -= np.array([thresholds[k] for x, i, j, k in qs])
    return pred, thresholds


def publish_eval(path, features, split, out, variants):
    folder = Path(out)
    raw = np.load(Path(features) / split / "base.npy")
    base, _ = summary(path, split, features, raw, "base", folder)
    calibrated, cut = calibrate(path, features, split)
    calibrated_pred, _ = summary(path, split, features, calibrated, "calibrated", folder)
    save(folder / "thresholds.json", cut)
    xs, refs = dataset(path, split)
    pred = {}
    for name, values in variants.items():
        pred[name], _ = summary(path, split, features, values, name, folder)
        save(folder / f"{split}_base-vs-{name}.json", compare(xs, refs, base, pred[name]))
    for name in pred:
        if name != "tuned" and "tuned" in pred:
            save(
                folder / f"{split}_{name}-vs-tuned.json",
                compare(xs, refs, pred[name], pred["tuned"]),
            )
    if "tuned" in pred:
        save(
            folder / f"{split}_calibrated-vs-tuned.json",
            compare(xs, refs, calibrated_pred, pred["tuned"]),
        )
    if "tuned" in pred and (folder / f"{split}_logit.jsonl").exists():
        from metrics import decode, lines

        light, _ = decode(xs, lines(folder / f"{split}_logit.jsonl"))
        save(folder / f"{split}_logit-vs-tuned.json", compare(xs, refs, light, pred["tuned"]))
