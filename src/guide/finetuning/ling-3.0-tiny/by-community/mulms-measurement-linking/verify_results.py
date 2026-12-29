"""Independent raw-Parquet re-count, using original document, mention IDs and directions.
This code deliberately does not import the preprocessing or scoring implementations.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ALLOWED = {
    "measuresProperty": ("MEASUREMENT", "PROPERTY"),
    "conditionProperty": ("MEASUREMENT", "PROPERTY"),
    "propertyValue": ("PROPERTY", "VALUE"),
}


def reference(file):
    lookup = {}
    positive = set()
    for obj in pq.read_table(file).to_pylist():
        row = obj["NER_labels"]
        tags = {}
        for i, key in enumerate(row["id"]):
            a, b = int(row["begin"][i]), int(row["end"][i])
            if obj["sentence"][a:b] != row["text"][i]:
                raise ValueError("Invalid original text")
            tags[key] = (a, b, row["value"][i])
        spans = {v: k for k, v in tags.items() if v[2] in {"PROPERTY", "VALUE", "MEASUREMENT"}}
        kinds = {t for a, b, t in spans}
        if "PROPERTY" not in kinds or not kinds.intersection({"VALUE", "MEASUREMENT"}):
            continue
        uid = f"{obj['doc_id']}:{obj['beginOffset']}:{obj['endOffset']}"
        if uid in lookup:
            raise ValueError("Repeated sentence key")
        lookup[uid] = (obj["sentence"], spans)
        rel = obj["relations"]
        for pos, key in enumerate(rel["label"]):
            head, tail = rel["ne_id_gov"][pos], rel["ne_id_dep"][pos]
            if ALLOWED.get(key) == (tags[head][2], tags[tail][2]):
                positive.add((uid, head, key, tail))
    return lookup, positive


def rows(path):
    result = {}
    with path.open(encoding="utf8") as handle:
        for line in handle:
            entry = json.loads(line)
            if entry["uid"] in result:
                raise ValueError("Duplicate row")
            result[entry["uid"]] = entry
    return result


def raw_keys(values, lookup, inputs):
    if lookup.keys() != values.keys() or inputs.keys() != lookup.keys():
        raise ValueError("Coverage failure")
    links = set()
    for uid, row in values.items():
        text, map_id = lookup[uid]
        x = inputs[uid]
        if x["text"] != text or set(map(tuple, x["entities"])) != set(map_id):
            raise ValueError("Mention set mismatch")
        for i, k, j in row["edges"]:
            n = len(x["entities"])
            if type(i) != int or type(j) != int or min(i, j) < 0 or max(i, j) >= n:
                raise ValueError("Invalid endpoint")
            h, t = tuple(x["entities"][i]), tuple(x["entities"][j])
            if ALLOWED.get(k) != (h[2], t[2]):
                raise ValueError("Unexpected direction")
            links.add((uid, map_id[h], k, map_id[t]))
    return links


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    a.add_argument("--methods", nargs="*", default=[])
    a.add_argument("--data", type=Path, default=Path("data"))
    a.add_argument("--raw", type=Path, default=Path("raw"))
    a.add_argument("--out", type=Path, default=Path("runs"))
    p = a.parse_args()
    lookup, positive = reference(p.raw / (p.split + ".parquet"))
    inputs = rows(p.data / (p.split + ".input.jsonl"))
    gold = raw_keys(rows(p.data / (p.split + ".gold.jsonl")), lookup, inputs)
    if gold != positive:
        raise ValueError("Generated labels differ from source Parquet")
    result = {
        "eligible": len(lookup),
        "source_gold_by_label": dict(Counter(e[2] for e in positive)),
        "methods": {},
    }
    for name in p.methods:
        prefix = p.out / (p.split + "_" + name)
        pred = raw_keys(rows(prefix.with_suffix(".jsonl")), lookup, inputs)
        metrics = json.loads(prefix.with_suffix(".json").read_text("utf8"))["metrics"]
        for label in ["all"] + list(ALLOWED):
            f = lambda edges: {e for e in edges if label == "all" or e[2] == label}
            g, h = f(positive), f(pred)
            key = {"tp": len(g & h), "fp": len(h - g), "fn": len(g - h)}
            if not all(metrics[label][k] == v for k, v in key.items()):
                raise ValueError(name + " " + label + " raw count mismatch")
            if label == "all":
                result["methods"][name] = key
    print(
        p.split,
        len(lookup),
        "sentences",
        len(positive),
        "original-ID gold links",
        len(p.methods),
        "verified outputs",
    )
    p.out.mkdir(exist_ok=True, parents=True)
    (p.out / (p.split + "_source_check.json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", "utf8"
    )


if __name__ == "__main__":
    main()
