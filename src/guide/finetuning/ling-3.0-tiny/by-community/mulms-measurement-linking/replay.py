"""Rescore saved binary predictions on the public benchmark. No model required."""

import argparse
import hashlib
from pathlib import Path

from audit import check_source, link_stats, paired, traced
from corpus import REV, key, lines, questions, read, save, sha, write
from metrics import dataset, decode, proof, prop_vocab, rows_of, score

STANDARD = (
    "base",
    "calibrated",
    "logit",
    "tuned",
    "random_drop",
    "no_competitors",
    "lodo",
    "lodo_logit",
)
FINAL = STANDARD + ("direct_base", "direct_tuned")
ROOT = Path(__file__).resolve().parent


def identity(data, order):
    keys = [key(*row) for row in order]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate question keys")
    return {
        "source_revision": REV,
        "input_sha256": sha(Path(data) / "test.input.jsonl"),
        "order_sha256": hashlib.sha256("\n".join(keys).encode("utf8")).hexdigest(),
        "count": len(keys),
    }


def encode_predictions(order, pred):
    return "".join("1" if (i, k, j) in pred[x["uid"]] else "0" for x, i, j, k in order)


def recover(xs, order, bits):
    if type(bits) is not str or len(bits) != len(order) or set(bits) - {"0", "1"}:
        raise ValueError("Expected one binary decision per candidate")
    pred = {x["uid"]: set() for x in xs}
    for ans, (x, i, j, k) in zip(bits, order, strict=True):
        if ans == "1":
            pred[x["uid"]].add((i, k, j))
    return pred


def export(data, runs, direct, destination):
    # Only decisions, no raw sentences, gold labels, features, prompts or source IDs.
    xs = lines(Path(data) / "test.input.jsonl")
    order = list(questions(xs))
    entries = {}
    for name in FINAL:
        path = Path(direct) if name.startswith("direct_") else Path(runs)
        original = name.removeprefix("direct_")
        pred, issues = decode(xs, lines(path / ("test_" + original + ".jsonl")))
        if any(issues.values()):
            raise ValueError("Bad predictions for " + name)
        bits = encode_predictions(order, pred)
        if recover(xs, order, bits) != pred:
            raise ValueError("Prediction round trip failed")
        entries[name] = bits
    save(destination, dict(identity=identity(data, order), decisions=entries))


def replay(a):
    xs, refs = dataset(a.data, "test")
    tr = lines(Path(a.data) / "train.input.jsonl")
    order = list(questions(xs))
    book = read(a.results / "decisions.json")
    if book["identity"] != identity(a.data, order) or set(book["decisions"]) != set(FINAL):
        raise ValueError("Use the fixed split, version and candidate order")
    if a.uid and a.uid not in refs:
        raise ValueError("No such test UID")
    if a.out and a.out.resolve() in (a.results.resolve(), a.data.resolve()):
        raise ValueError("Use a new folder for the reconstructed predictions")
    seen = prop_vocab(tr)
    direct = read(a.results / "test_direct.json")
    audit = read(a.results / "test_audit.json")
    variants = {}
    for name in FINAL:
        pred = recover(xs, order, book["decisions"][name])
        variants[name] = pred
        m = score(xs, refs, pred, seen_props=seen)
        diagnostics = link_stats(xs, refs, pred, tr)
        if name.startswith("direct_"):
            expected = direct[name.removeprefix("direct_")]
            info = expected["extra"]
        else:
            expected = read(a.results / ("test_" + name + ".json"))
            info = audit["methods"][name]
        if any(expected[k] != v for k, v in m.items()) or any(
            info[k] != v for k, v in diagnostics.items()
        ):
            raise ValueError("Reported statistics not reproduced for " + name)
        if a.out:
            write(a.out / ("test_" + name + ".jsonl"), rows_of(xs, pred))
            save(a.out / ("test_" + name + ".json"), m)
        all_edges = m["metrics"]["all"]
        print(
            f"{name:16s}  F1 {all_edges['f1']:.2%}   TP {all_edges['tp']:3d}"
            f"   FP {all_edges['fp']:3d}   FN {all_edges['fn']:3d}"
        )
    for pair, expected in audit["contrasts"].items():
        first, last = pair.split("_to_")
        if paired(xs, refs, variants[first], variants[last]) != expected:
            raise ValueError("Document comparison not reproduced for " + pair)
    if paired(xs, refs, variants["direct_base"], variants["direct_tuned"]) != direct["contrast"]:
        raise ValueError("Direct comparison not reproduced")
    for tag in ("base", "tuned"):
        diffs = sum(len(variants[tag][u] ^ variants["direct_" + tag][u]) for u in refs)
        if diffs != direct[tag]["cache_disagreements"]:
            raise ValueError("Direct inference differences do not match")
    print("All counts, subsets, ownership, paths and paired contrasts matched.")
    if a.uid:
        sources = check_source(xs, a.raw, "test")
        x = next(r for r in xs if r["uid"] == a.uid)
        print(x["uid"], x["text"])
        print("gold base tuned logit  /  relation and document offsets [start, end)")
        for _, i, j, k in questions([x]):
            edge = (i, k, j)
            row = traced(x, proof(x, edge), sources)
            tags = [
                " A  " if edge in result[x["uid"]] else " B  "
                for result in [refs, variants["base"], variants["tuned"], variants["logit"]]
            ]

            def span(obj):
                return f"{obj['text']} [{obj['start']}, {obj['end']})"

            print("".join(tags), k, span(row["head"]), "→", span(row["tail"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, help="Optional directory to reconstruct local predictions")
    p.add_argument("--uid", help="Show the public source and every prediction for this sentence")
    replay(p.parse_args())
