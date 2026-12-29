"""Non-neural checks. Fit a small relation-specific, text + layout logistic model on train."""

from __future__ import annotations

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
from corpus import TYPES, VALUE, M, P, V, questions, save, surface, write
from metrics import dataset, distance, prop_vocab, rows_of, score


def attrs(x, i, j, l):
    ents = x["entities"]
    s = x["text"]
    (a, b, _), (c, d, _) = ents[i], ents[j]
    gap = max(0, c - b, a - d)
    left, right = (b, c) if a < c else (d, a)
    middle = s[left:right].lower()
    z = {
        "constant": 1,
        "forward": int(a < c),
        "touch": int(gap < 2),
        "overlap": int(left > right),
        "log-gap": np.log1p(gap) / 3,
        "gap-in-sentence": gap / len(s),
        "paren": int("(" in middle or ")" in middle),
        "clause": int(bool(re.search(r"[,;:]|\band\b", middle))),
        "respectively": int("respectively" in s.lower()),
    }
    for label in (M, P, V):
        spans = [(u, w) for u, w, q in ents if q == label]
        z["between" + label] = min(3, sum(1 for u, w in spans if left <= u < right))
        z["count" + label] = min(5, len(spans)) / 3
    for p, q, tag in [(i, j, "h"), (j, i, "t")]:
        g, h, kind = ents[p]
        distances = sorted((abs(g - e[0]), m) for m, e in enumerate(ents) if e[2] == ents[q][2])
        z["nearest" + tag] = int(distances[0][1] == q)
        for name, value in [
            ("self", surface(x, p)),
            ("before", s[max(g - 24, 0) : g]),
            ("after", s[h : h + 24]),
        ]:
            words = re.findall(r"[a-z]+|\d+|[%°−()]", value.lower())
            if name == "before":
                words = words[-2:]
            if name == "after":
                words = words[:2]
            for word in words:
                if not word.isdigit():
                    z[tag + "_" + name + "_" + word] = 1
    for word in re.findall(r"[a-z]+|[=±/]", middle):
        z["mid_" + word] = 1
    return z


def vectorize(ds, keys):
    mat = np.zeros((len(ds), len(keys)), np.float64)
    for row, obj in enumerate(ds):
        for k, v in obj.items():
            if k in keys:
                mat[row, keys[k]] = v
    return mat


def fit(x, y, weight):
    # Fixed full-batch Adam. No validation- or test-derived feature vocabulary.
    w = np.zeros(x.shape[1])
    m = 0
    v = 0
    for iteration in range(1, 161):
        f = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        grad = x.T @ ((f - y) * weight) / weight.sum() + 0.0007 * w
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        w -= 0.055 * (m / (1 - 0.9**iteration)) / (np.sqrt(v / (1 - 0.999**iteration)) + 1e-8)
    return w


def logit(training, targets, eval_xs):
    output = {x["uid"]: set() for x in eval_xs}
    for label in TYPES:
        q = [(x, i, j) for x, i, j, k in questions(training) if k == label]
        ds = [attrs(x, i, j, label) for x, i, j in q]
        freq = Counter(k for row in ds for k in row)
        keys = {k: i for i, k in enumerate(sorted(k for k, v in freq.items() if v >= 10))}
        counts = Counter(x["uid"] for x, i, j in q)
        w = fit(
            vectorize(ds, keys),
            np.array([(i, label, j) in targets[x["uid"]] for x, i, j in q], dtype=float),
            np.array([counts[x["uid"]] ** -0.5 for x, i, j in q]),
        )
        predq = [(x, i, j) for x, i, j, k in questions(eval_xs) if k == label]
        test = vectorize([attrs(x, i, j, label) for x, i, j in predq], keys)
        for (x, i, j), pos in zip(predq, test @ w > 0, strict=True):
            if pos:
                output[x["uid"]].add((i, label, j))
    return output


def run(data, out, split):
    train, target = dataset(data, "train")
    xs, g = dataset(data, split)
    folder = Path(out)
    v = prop_vocab(train)
    near = distance(xs)
    diagnostic = score(xs, g, near)
    value_only = {k: diagnostic["metrics"][k] for k in (VALUE, "multi:pv", "not_nearest")}
    value_only.update(
        ambiguous_owner_exact=diagnostic["ambiguous_owner_exact"],
        competing_owner_fp=diagnostic["competing_owner_fp"],
    )
    save(folder / (split + "_nearest.json"), value_only)
    print(split, "nearest", value_only)
    if split == "train":
        return
    pred = logit(train, target, xs)
    report = score(xs, g, pred, seen_props=v)
    save(folder / (split + "_logit.json"), report)
    write(folder / (split + "_logit.jsonl"), rows_of(xs, pred))
    print("logistic", report["metrics"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data")
    a.add_argument("--out", default="runs")
    a.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    args = a.parse_args()
    run(args.data, args.out, args.split)
