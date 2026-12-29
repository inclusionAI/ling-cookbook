"""Independent source round trip, path metrics and paired document diagnostics.
Keep the private replay files local. Only aggregate JSON contains no sentence text.
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from corpus import (
    COND,
    RESULT,
    TYPES,
    VALUE,
    M,
    P,
    V,
    candidates,
    get_file,
    key,
    lines,
    read,
    save,
    signature,
    write,
)
from metrics import compare, dataset, decode, distance, fstats, proof, prop_vocab, rate, score
from scoring import calibrate, pairs, predict


def paths(edges):
    # Exact paths are scored as two joined facts, never added as an inferred direct edge.
    vby = defaultdict(set)
    for p, k, v in edges:
        if k == VALUE:
            vby[p].add(v)
    return {(m, k, p, v) for m, k, p in edges if k in (RESULT, COND) for v in vby[p]}


def masked(text):
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:[.,]\d+)*", "#", text.casefold())).strip()


def negative_pv(xs, refs, pred=None):
    """Disjoint diagnostic bins. This function never runs during model inference."""
    counts = Counter()
    hits = Counter()
    for x in xs:
        uid = x["uid"]
        gold = refs[uid]
        annotated = {j for i, label, j in gold if label == VALUE}
        by_prop = defaultdict(list)
        for i, label, j in gold:
            if label == VALUE:
                by_prop[i].append(x["entities"][j][:2])
        for i, j, kind in candidates(x):
            if kind != "pv" or (i, VALUE, j) in gold:
                continue
            a, b, _ = x["entities"][j]
            if j in annotated:
                reason = "competing_property"
            elif any(max(a, u) < min(b, v) for u, v in by_prop[i]):
                reason = "overlapping_value_same_property"
            else:
                reason = "other_unlinked"
            counts[reason] += 1
            if pred is not None and (i, VALUE, j) in pred[uid]:
                hits[reason] += 1
    if pred is None:
        return dict(counts)
    n_fp = sum(1 for x in xs for i, k, j in pred[x["uid"]] - refs[x["uid"]] if k == VALUE)
    if n_fp != sum(hits.values()):
        raise ValueError("PV false positives do not reconcile")
    return {
        k: dict(candidates=v, false_links=hits[k], fp_rate=rate(hits[k], v))
        for k, v in sorted(counts.items())
    }


def check_source(xs, raw, split):
    import pyarrow.parquet as pq

    rows = pq.read_table(
        get_file(raw, split),
        columns=["doc_id", "beginOffset", "endOffset", "sentence", "NER_labels"],
    ).to_pylist()
    lookup = {}
    for row in rows:
        uid = f"{row['doc_id']}:{row['beginOffset']}:{row['endOffset']}"
        if uid in lookup:
            raise ValueError("Ambiguous original sentence")
        lookup[uid] = row
    sources = {}
    for x in xs:
        row = lookup[x["uid"]]
        if (x["text"], x["begin"], x["doc"]) != (
            row["sentence"],
            row["beginOffset"],
            row["doc_id"],
        ) or x["begin"] + len(x["text"]) != row["endOffset"]:
            raise ValueError("Source text changed")
        src = row["NER_labels"]
        spans = {}
        for a, b, k, sid, term in zip(
            *(src[name] for name in ("begin", "end", "value", "id", "text")), strict=True
        ):
            if k not in (M, P, V):
                continue
            a, b = int(a), int(b)
            if x["text"][a:b] != term:
                raise ValueError("Original endpoint mismatch")
            span = (k, row["beginOffset"] + a, row["beginOffset"] + b)
            if span in spans:
                raise ValueError("Non-unique source mention")
            spans[span] = dict(text=term, source_id=sid)
        if set(spans) != {signature(x, i) for i in range(len(x["entities"]))}:
            raise ValueError("Candidate span mismatch")
        sources[x["uid"]] = spans
    return sources


def traced(x, evidence, sources):
    if (x["doc"], x["begin"], x["begin"] + len(x["text"])) != (
        evidence["doc"],
        evidence["sentence_start"],
        evidence["sentence_end"],
    ):
        raise ValueError("Source document or sentence mismatch")
    for name, kind in zip(("head", "tail"), TYPES[evidence["label"]], strict=True):
        m = evidence[name]
        src = sources[x["uid"]][(m["kind"], m["start"], m["end"])]
        if src["text"] != m["text"] or m["kind"] != kind:
            raise ValueError("Untraceable endpoint")
        m["source_id"] = src["source_id"]
    return evidence


def replay(folder, xs, order, pred, logits, source, gold=None):
    # Preserve negative as well as accepted decisions in the local replay log.
    if logits is not None:
        if predict(xs, order, logits) != pred:
            raise ValueError("Saved scores do not reproduce predictions")
    if len({key(*q) for q in order}) != len(order):
        raise ValueError("Duplicate decisions")

    def stream():
        for n, (x, i, j, l) in enumerate(order):
            uid = x["uid"]
            edge = (i, l, j)
            row = dict(
                uid=uid,
                edge=edge,
                accepted=edge in pred[uid],
                provenance=traced(x, proof(x, edge), source),
            )
            if logits is not None:
                row["decision_margin"] = float(logits[n, 0] - logits[n, 1])
            if gold is not None:
                row["annotated"] = edge in gold[uid]
            yield row

    write(folder, stream())
    # Read back from disk, catching incomplete runs and dropped records.
    saved = lines(folder)
    for row, (x, i, j, l) in zip(saved, order, strict=True):
        edge = (i, l, j)
        if (
            row["provenance"] != traced(x, proof(x, edge), source)
            or row["uid"] != x["uid"]
            or tuple(row["edge"]) != edge
        ):
            raise ValueError("Provenance mismatch")
        if row["accepted"] != (edge in pred[x["uid"]]):
            raise ValueError("Decision mismatch")
    return dict(
        decisions=len(saved),
        accepted=sum(r["accepted"] for r in saved),
        verified_endpoints=2 * len(saved),
        verified_accepted_endpoints=2 * sum(r["accepted"] for r in saved),
    )


def link_stats(xs, gold, pred, train):
    out = Counter()
    ps = Counter()
    nonadj = Counter()
    byrole = defaultdict(Counter)
    near = distance(xs)

    def add(c, a, b):
        c.update(tp=len(a & b), fp=len(b - a), fn=len(a - b))

    def r(c):
        return fstats(c["tp"], c["fp"], c["fn"])

    for x in xs:
        uid = x["uid"]
        ref = gold[uid]
        hyp = pred[uid]
        true, predicted = paths(ref), paths(hyp)
        if {M, P, V} <= {t for a, b, t in x["entities"]}:
            out["possible_path_sentences"] += 1
            out["annotated_path_sentences"] += bool(true)
            out["path_exact_with_gold"] += int(bool(true) and true == predicted)
            add(ps, true, predicted)
            for label in (COND, RESULT):
                add(
                    byrole[label],
                    {p for p in true if p[1] == label},
                    {p for p in predicted if p[1] == label},
                )
        add(
            nonadj,
            {e for e in ref - near[uid] if e[1] == VALUE},
            {e for e in hyp - near[uid] if e[1] == VALUE},
        )
        for e in hyp - ref:
            i, label, j = e
            if label == VALUE:
                if any(k == VALUE and t == j for h, k, t in ref):
                    out["fp_competing_property"] += 1
                else:
                    out["fp_value_no_gold_owner"] += 1
            elif any(k != VALUE and t == j and h == i for h, k, t in ref):
                out[
                    (
                        "fp_role_result_as_condition"
                        if label == COND
                        else "fp_role_condition_as_result"
                    )
                ] += 1
            else:
                out["fp_unlinked_event_pair"] += 1
        for e in ref - hyp:
            if e[1] == VALUE and e not in near[uid]:
                out["missed_non_nearest_pv"] += 1
            out["missed_" + e[1]] += 1
        for j, (_, _, t) in enumerate(x["entities"]):
            if t != V:
                continue
            owners = lambda edges: {i for i, k, v in edges if k == VALUE and v == j}
            g = owners(ref)
            p = owners(hyp)
            if not g:
                out["ownerless_values"] += 1
                out["ownerless_given_link"] += int(bool(p))
            if len(g) > 1:
                out["multiple_gold_owners"] += 1
                out["multiple_gold_owners_exact"] += int(g == p)
    if sum(v for k, v in out.items() if k.startswith("fp_")) != sum(
        len(pred[x["uid"]] - gold[x["uid"]]) for x in xs
    ):
        raise ValueError("Error taxonomy missed a false positive")
    prior = {masked(x["text"]) for x in train}
    rest = [x for x in xs if masked(x["text"]) not in prior]
    dedup = {x["text"]: x for x in reversed(xs)}
    return dict(
        counts=dict(out),
        negative_pv=negative_pv(xs, gold, pred),
        paths=r(ps),
        paths_by_role={k: r(c) for k, c in byrole.items()},
        exact_path_sentences_with_gold=rate(
            out["path_exact_with_gold"], out["annotated_path_sentences"]
        ),
        non_nearest_edges_only=r(nonadj),
        kept_after_numeric_mask=len(rest),
        numeric_mask_disjoint=score(rest, gold, pred)["metrics"].get("all"),
        unique_text_only=score(list(dedup.values()), gold, pred)["metrics"].get("all"),
    )


def paired(xs, gold, a, b):
    main = compare(xs, gold, a, b)
    arm = [score(xs, gold, p) for p in (a, b)]
    docs = sorted(arm[0]["by_doc"])

    def agg(entry, d):
        return fstats(
            *(sum(entry["by_doc"][i][k] for i in docs if i != d) for k in ("tp", "fp", "fn"))
        )["f1"]

    main["micro_f1_delta"] = round(
        arm[1]["metrics"]["all"]["f1"] - arm[0]["metrics"]["all"]["f1"], 7
    )
    main["by_doc_delta"] = {
        d: round(arm[1]["by_doc"][d]["f1"] - arm[0]["by_doc"][d]["f1"], 7) for d in docs
    }
    if len(docs) > 1:
        main["leave_one_paper_out_delta"] = {
            d: round(agg(arm[1], d) - agg(arm[0], d), 7) for d in docs
        }
    return main


def run(a):
    out = Path(a.out)
    f = Path(a.features)
    data = Path(a.data)
    if a.split == "test" and not (out / "frozen.json").is_file():
        raise ValueError("Run the validation freeze first")
    xs, refs, order = pairs(data, a.split, f)
    tr, _ = dataset(data, "train")
    source = check_source(xs, a.raw, a.split)
    folder = out / "traces"
    folder.mkdir(exist_ok=True)
    aggregates = {}
    predictions = {}
    for method in a.methods:
        logits = None
        if method == "base":
            logits = np.load(f / a.split / "base.npy")
        elif method == "calibrated":
            logits, _ = calibrate(data, f, a.split)
        elif method not in ("logit", "lodo_logit"):
            logits = np.load(out / method / (a.split + ".npy"))
        name = a.split + "_" + method
        pred, problems = decode(xs, lines(out / (name + ".jsonl")))
        if any(problems.values()):
            raise ValueError("Invalid edge from constrained decoder")
        reported = read(out / (name + ".json"))
        check = score(xs, refs, pred, seen_props=prop_vocab(tr))
        if not all(v == reported[k] for k, v in check.items()):
            raise ValueError("Stale metric file " + name)
        predictions[method] = pred
        recheck = replay(folder / (name + ".jsonl"), xs, order, pred, logits, source, refs)
        aggregates[method] = dict(provenance=recheck, **link_stats(xs, refs, pred, tr))
        print(
            method,
            "verified edges",
            recheck["accepted"],
            "path F1",
            aggregates[method]["paths"]["f1"],
            flush=True,
        )
    contrasts = {}
    for model in predictions:
        if model != "tuned" and "tuned" in predictions:
            contrasts[model + "_to_tuned"] = paired(
                xs, refs, predictions[model], predictions["tuned"]
            )
    if "random_drop" in predictions and "no_competitors" in predictions:
        contrasts["no_competitors_to_random_drop"] = paired(
            xs, refs, predictions["no_competitors"], predictions["random_drop"]
        )
    save(out / (a.split + "_audit.json"), dict(methods=aggregates, contrasts=contrasts))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", default="data")
    a.add_argument("--out", default="runs")
    a.add_argument("--raw", default="raw")
    a.add_argument("--features", default="features")
    a.add_argument("--split", choices=["validation", "test"], default="validation")
    a.add_argument(
        "--methods",
        nargs="+",
        default=["base", "calibrated", "logit", "tuned", "random_drop", "no_competitors"],
    )
    run(a.parse_args())
