"""Strict directed edges, document-level comparisons and mechanical evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from corpus import (
    COND,
    RESULT,
    TYPES,
    VALUE,
    P,
    V,
    candidates,
    difficulty,
    lines,
    save,
    signature,
    surface,
    write,
)


def dataset(path, split):
    root = Path(path)
    xs = lines(root / f"{split}.input.jsonl")
    ys = lines(root / f"{split}.gold.jsonl")
    if len(xs) != len(ys) or len(xs) != len({x["uid"] for x in xs}):
        raise ValueError("Sample count or ID mismatch")
    out = {}
    for x, y in zip(xs, ys, strict=True):
        if x["uid"] != y["uid"]:
            raise ValueError("Gold IDs are misaligned")
        out[x["uid"]] = {tuple(e) for e in y["edges"]}
    return xs, out


def proof(x, edge):
    a, k, b = edge
    if type(a) != int or type(b) != int or min(a, b) < 0 or max(a, b) >= len(x["entities"]):
        raise ValueError("Bad endpoint")
    if (x["entities"][a][2], x["entities"][b][2]) != TYPES[k]:
        raise ValueError("Bad direction")

    def mention(i):
        t, u, v = signature(x, i)
        return dict(kind=t, start=u, end=v, text=surface(x, i))

    return dict(
        doc=x["doc"],
        sentence_start=x["begin"],
        sentence_end=x["begin"] + len(x["text"]),
        head=mention(a),
        label=k,
        tail=mention(b),
    )


def decode(xs, rows):
    """Native system emits local 0-based IDs. Invalid triples count as FP.
    Unparseable whole-response text counts as empty + explicit failure.
    Traces are mandatory for every UID; a truncated file is not a completed run.
    """
    by_id = {r["uid"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != {x["uid"] for x in xs}:
        raise ValueError("Duplicate, missing or foreign prediction IDs")
    preds = {}
    issues = {}
    for x in xs:
        uid = x["uid"]
        obj = by_id[uid]
        bag = set()
        counts = Counter()
        try:
            obj = json.loads(obj["raw"]) if "raw" in obj else obj
            if not isinstance(obj, dict) or not isinstance(obj.get("edges"), list):
                raise ValueError
        except (ValueError, TypeError):
            obj = {"edges": []}
            counts["invalid_response"] += 1
        for edge in obj["edges"]:
            if not isinstance(edge, list) or len(edge) != 3:
                counts["invalid_edge"] += 1
                continue
            i, label, j = edge
            n = len(x["entities"])
            if not (
                type(i) == int
                and type(j) == int
                and 0 <= i < n
                and 0 <= j < n
                and isinstance(label, str)
                and label in TYPES
                and (x["entities"][i][2], x["entities"][j][2]) == TYPES[label]
            ):
                counts["invalid_edge"] += 1
                if isinstance(label, str) and label in TYPES:
                    counts["bad_" + label] += 1
                continue
            if tuple(edge) in bag:
                counts["duplicate"] += 1
            bag.add(tuple(edge))
        preds[uid] = bag
        issues[uid] = counts
    return preds, issues


def rows_of(xs, edges):
    return [dict(uid=x["uid"], edges=[list(r) for r in sorted(edges[x["uid"]])]) for x in xs]


def distance(xs):
    pred = {}
    for x in xs:
        es = x["entities"]
        props = [i for i, (_, _, t) in enumerate(es) if t == P]

        def pick(j):
            return min(props, key=lambda i: (abs(es[i][0] - es[j][0]), *es[i][:2], i))

        pred[x["uid"]] = {(pick(j), VALUE, j) for j, (_, _, t) in enumerate(es) if t == V}
    return pred


def rate(a, b):
    return round(a / b, 7) if b else None


def fstats(tp, fp, fn):
    return dict(
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        precision=rate(tp, tp + fp),
        recall=rate(tp, tp + fn),
        f1=rate(2 * tp, 2 * tp + fp + fn),
    )


def valid_dev(xs, training):
    prev = {x["text"] for x in training}
    return [x for x in xs if x["text"] not in prev]


def score(xs, gold, pred, problems=None, seen_props=None):
    groups = defaultdict(Counter)
    diag = Counter()
    perdoc = defaultdict(Counter)
    policies = (
        "all",
        RESULT,
        COND,
        VALUE,
        "multi:pv",
        "repeat",
        "both_roles",
        "not_nearest",
        "unseen_property",
    )

    def add(c, ref, hyp, bad=0):
        c.update(tp=len(ref & hyp), fp=len(hyp - ref) + bad, fn=len(ref - hyp), n=1)

    nearest = distance(xs)
    for x in xs:
        uid = x["uid"]
        ref = gold[uid]
        hyp = pred[uid]
        flags = problems[uid] if problems is not None else Counter()
        diag.update(flags)
        err = flags["invalid_edge"]
        add(groups["all"], ref, hyp, err)
        add(perdoc[x["doc"]], ref, hyp, err)
        if not err and not flags["invalid_response"] and ref == hyp:
            diag["exact"] += 1
        diff = difficulty(x)
        if diff["repeat"]:
            add(groups["repeat"], ref, hyp, err)
        if {COND, RESULT} <= {k for _, k, _ in ref}:
            add(groups["both_roles"], ref, hyp, err)
        if seen_props is not None:

            def unseen(e):
                return (
                    surface(x, e[0] if e[1] == VALUE else e[2]).strip().casefold() not in seen_props
                )

            ur = {e for e in ref if unseen(e)}
            up = {e for e in hyp if unseen(e)}
            if any(
                t == P and surface(x, i).strip().casefold() not in seen_props
                for i, (_, _, t) in enumerate(x["entities"])
            ):
                add(groups["unseen_property"], ur, up)
        for k in TYPES:
            g = {e for e in ref if e[1] == k}
            p = {e for e in hyp if e[1] == k}
            add(groups[k], g, p, flags["bad_" + k])
            if k == VALUE:
                if diff["multi"]:
                    add(groups["multi:pv"], g, p, flags["bad_" + k])
                    diag["multi_exact"] += int(g == p and not err and not flags["invalid_response"])
                if not g.issubset(nearest[uid]):
                    add(groups["not_nearest"], g, p, flags["bad_" + k])
        if not ref:
            diag["empty"] += 1
            diag["empty_fp"] += int(bool(hyp) or bool(err))
        linked = {(i, j) for i, k, j in ref}
        predicted = {(i, j) for i, k, j in hyp}
        by_val = defaultdict(set)
        for i, k, j in ref:
            if k == VALUE:
                by_val[j].add(i)
        by_prediction = defaultdict(set)
        for i, k, j in hyp:
            if k == VALUE:
                by_prediction[j].add(i)
            if k in (COND, RESULT) and (i, k, j) not in ref and (i, j) in linked:
                diag["role_swap"] += 1
        for i, j, k in candidates(x):
            if (i, j) in linked:
                continue
            diag["unlinked"] += 1
            diag["spurious"] += int((i, j) in predicted)
            if k == "pv" and j in by_val:
                diag["wrong_property_options"] += 1
                diag["wrong_property_links"] += int((i, j) in predicted)
        if sum(t == P for _, _, t in x["entities"]) > 1:
            for j, ids in by_val.items():
                diag["ambiguous_values"] += 1
                diag["exact_owner"] += int(by_prediction[j] == ids)

    def stats(c):
        return dict(n=c["n"], **fstats(c["tp"], c["fp"], c["fn"]))

    metrics = {g: stats(c) for g, c in groups.items() if g in policies}
    classfs = [metrics[k]["f1"] for k in TYPES if metrics[k]["f1"] is not None]
    return dict(
        metrics=metrics,
        macro_f1=round(sum(classfs) / len(classfs), 7) if classfs else None,
        exact_sentence=rate(diag["exact"], len(xs)),
        unlinked_fp=rate(diag["spurious"], diag["unlinked"]),
        competing_owner_fp=rate(diag["wrong_property_links"], diag["wrong_property_options"]),
        ambiguous_owner_exact=rate(diag["exact_owner"], diag["ambiguous_values"]),
        multi_pv_exact=rate(diag["multi_exact"], groups["multi:pv"]["n"]),
        counters=dict(diag),
        by_doc={k: stats(v) for k, v in sorted(perdoc.items())},
    )


def compare(xs, gold, base, tuned, seed=42):
    c = Counter()
    for x in xs:
        uid = x["uid"]
        r = gold[uid]
        p = base[uid]
        q = tuned[uid]
        c.update(
            both_correct=len(r & p & q),
            gained=len((r & q) - p),
            lost=len((r & p) - q),
            both_missed=len(r - (p | q)),
            removed_fp=len(p - q - r),
            new_fp=len(q - p - r),
            shared_fp=len(p & q - r),
        )
    ds = []
    for model in [base, tuned]:
        docs = score(xs, gold, model)["by_doc"]
        ds.append(np.array([[d[k] for k in ["tp", "fp", "fn"]] for d in docs.values()]))
    rng = np.random.default_rng(seed)
    ix = rng.integers(len(docs), size=(5000, len(docs)))

    def calc(d):
        tp, fp, fn = d[ix].sum(1).T
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    delta = calc(ds[1]) - calc(ds[0])
    return dict(
        counts=dict(c),
        paired_document_delta_interval=np.quantile(delta, [0.025, 0.975]).tolist(),
        resamples=len(ix),
        documents=len(docs),
        seed=seed,
    )


def prop_vocab(training):
    return {
        surface(x, i).strip().casefold()
        for x in training
        for i, (_, _, k) in enumerate(x["entities"])
        if k == P
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data")
    a.add_argument("--split", default="validation")
    a.add_argument("--pred", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--proof")
    arg = a.parse_args()
    xs, gold = dataset(arg.data, arg.split)
    training = lines(Path(arg.data) / "train.input.jsonl")
    pred, problems = decode(xs, lines(arg.pred))
    save(arg.out, score(xs, gold, pred, problems, prop_vocab(training)))
    if arg.proof:
        write(arg.proof, (proof(x, e) for x in xs for e in sorted(pred[x["uid"]])))
