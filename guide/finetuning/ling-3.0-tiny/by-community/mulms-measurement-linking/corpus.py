"""MuLMS typed mention pairs. Public inputs only. Character spans are [start, end)."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REV = "bc1c97d63b194e1102ff2e80f1b1bd7379148d6a"
BASE = f"https://huggingface.co/datasets/timo-pierre-schrader/MuLMS/resolve/{REV}/MuLMS_Corpus"
HASH = {
    "train": "802e019019c18e5543d9d96cb03f296a30f4ca8def35b368af1028430453add9",
    "validation": "7c94e244ed2c74cf1bae443b4346ab7f9ac1d6807896a5e7e52eb71be886e536",
    "test": "9ad56ac15c74faab3821a01e109abd462718d6d7dcb2dcdc748397dfc04eccf7",
}
M, P, V = "MEASUREMENT", "PROPERTY", "VALUE"
RESULT, COND, VALUE = "measuresProperty", "conditionProperty", "propertyValue"
TYPES = {RESULT: (M, P), COND: (M, P), VALUE: (P, V)}
OPTIONS = {"mp": (RESULT, COND), "pv": (VALUE,)}


def dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as fp:
        return [json.loads(s) for s in fp if s.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for row in rows:
            fp.write(dump(row) + "\n")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_file(raw, split, download=False):
    f = Path(raw) / f"{split}.parquet"
    if not f.exists() and download:
        f.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/{split}-00000-of-00001.parquet", timeout=60) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != HASH[split]:
            raise ValueError("Downloaded file failed SHA256")
        f.write_bytes(blob)
    if sha(f) != HASH[split]:
        raise ValueError(f"Unexpected revision of {f}")
    return f


def make_input(r):
    """Must never consult relation annotations, document topic, or IDs when building model text."""
    s = r["sentence"]
    a, b = r["beginOffset"], r["endOffset"]
    if b - a != len(s):
        raise ValueError("Sentence offset mismatch")
    n = r["NER_labels"]
    mentions = {}
    for key, kind, text, i, j in zip(
        *(n[k] for k in ["id", "value", "text", "begin", "end"]), strict=True
    ):
        i, j = int(i), int(j)
        if not (0 <= i < j <= len(s)) or s[i:j] != text or key in mentions:
            raise ValueError("Bad mention")
        mentions[key] = (i, j, kind)
    keep = sorted((span, key) for key, span in mentions.items() if span[2] in (M, P, V))
    if len({e for e, k in keep}) != len(keep):
        raise ValueError("Ambiguous repeated typed span")
    idx = {k: i for i, (ent, k) in enumerate(keep)}
    sample = dict(
        uid=f"{r['doc_id']}:{a}:{b}",
        doc=r["doc_id"],
        domain=r["category"],
        begin=a,
        text=s,
        entities=[list(e) for e, k in keep],
    )
    return sample, mentions, idx


def candidates(x):
    for i, (start, end, kind) in enumerate(x["entities"]):
        if kind not in (M, P):
            continue
        for j, (_, __, other) in enumerate(x["entities"]):
            if (kind, other) == (M, P):
                yield i, j, "mp"
            if (kind, other) == (P, V):
                yield i, j, "pv"


def surface(x, i):
    a, b, _ = x["entities"][i]
    return x["text"][a:b]


def signature(x, i):
    a, b, k = x["entities"][i]
    return k, x["begin"] + a, x["begin"] + b


def difficulty(x):
    kinds = Counter(t[2] for t in x["entities"])
    repeated = Counter((t[2], surface(x, i)) for i, t in enumerate(x["entities"]))
    return dict(
        multi=kinds[P] >= 2 and kinds[V] >= 2,
        repeat=any(n >= 2 for n in repeated.values()),
        mixed_candidates=kinds[M] > 0 and kinds[P] > 1,
    )


def cuts(x):
    yield "all"
    for name, ok in difficulty(x).items():
        if ok:
            yield name


def context(x, i, j):
    """Pair context computed only from visible typed spans and text; no annotation IDs."""
    spans = x["entities"]
    (a, b, h), (c, d, t) = spans[i], spans[j]
    name = {M: "event", P: "property", V: "value"}
    lo, hi = (b, c) if a <= c else (d, a)
    mid = x["text"][lo:hi]
    if len(mid) > 48:
        mid = mid[:24] + "…" + mid[-24:]
    count = Counter(kind for u, v, kind in spans if lo <= u and v <= hi)

    def nearest(source, target):
        start = spans[source][0]
        best = min((abs(start - u), u, v) for u, v, kind in spans if kind == spans[target][2])
        return "marked" if tuple(spans[target][:2]) == best[1:] else "other"

    nested = any(kind == t and u <= c and d <= v and v - u > d - c for u, v, kind in spans)
    layout = "overlap" if lo > hi else (name[h] + " first" if a < c else name[t] + " first")
    return (
        f'Pair: {name[h]} "{surface(x,i)}" -> {name[t]} "{surface(x,j)}".\n'
        f'Order: {layout}. Gap ({max(0,hi-lo)} chars): "{mid}". '
        f"Between: {count[M]} events, {count[P]} properties, {count[V]} values.\n"
        f"Nearest {name[h]} to {name[t]}: {nearest(j,i)}. "
        f"Nearest {name[t]} to {name[h]}: {nearest(i,j)}. "
        f'{name[t].title()} span: {"nested" if nested else "outer"}.'
    )


def prompt(x, i, j, label, mode="context"):
    # Event markers identify both ends even if one is nested in the other.
    tags = ("event", "property") if label != VALUE else ("property", "value")
    marks = defaultdict(list)
    for k, name in zip((i, j), tags):
        a, b, _ = x["entities"][k]
        marks[a].append((1, -b, name, "<" + name + ">"))
        marks[b].append((0, -a, "" if name == tags[1] else name, "</" + name + ">"))
    s = x["text"]
    text = "".join(
        "".join(v[-1] for v in sorted(marks.get(k, []))) + c for k, c in enumerate(s + " ")
    ).rstrip()
    if mode == "context":
        text += "\n" + context(x, i, j)
    elif mode != "plain":
        raise ValueError("Unknown prompt mode")
    q = {
        RESULT: "Is the marked <property> a quantity measured or reported as a result of this <event>?",
        COND: "Is the marked <property> a condition or setting under which this <event> occurs?",
        VALUE: "Does the marked <value> quantify the marked <property>? Check the attachment and units.",
    }[label]
    return [
        {
            "role": "system",
            "content": "Judge only the marked relation in this materials science sentence.",
        },
        {
            "role": "user",
            "content": text
            + "\n"
            + q
            + " Reply with A for yes or B for no, including insufficient evidence.",
        },
    ]


def questions(samples):
    for x in samples:
        for i, j, k in candidates(x):
            for label in OPTIONS[k]:
                yield x, i, j, label


def key(x, i, j, label):
    return f"{x['uid']}/{i}/{j}/{label}"


def prepare(raw, folder, download=False):
    import pyarrow.parquet as pq

    out = Path(folder)
    docs_seen = set()
    prev_text = set()
    prev_selected = set()
    audit = {}
    for split in HASH:
        source = get_file(raw, split, download)
        rows = pq.read_table(source).to_pylist()
        docs = {r["doc_id"] for r in rows}
        if docs_seen & docs:
            raise ValueError("Cross-split document overlap")
        docs_seen.update(docs)
        counts = Counter()
        ss = set()
        exact = set()
        chosen = set()
        inputs = []
        annotations = []
        anomalies = []
        for r in sorted(rows, key=lambda x: (x["doc_id"], x["beginOffset"])):
            x, mention, idx = make_input(r)
            uid = x["uid"]
            if uid in ss:
                raise ValueError("Nonunique sentence")
            ss.add(uid)
            exact.add(x["text"])
            counts["entities"] += len(mention)
            admissible = {(i, j): k for i, j, k in candidates(x)}
            rel = r["relations"]
            edges = set()
            bad = []
            seen = set()
            surf = set()
            for head, tail, k in zip(
                *(rel[v] for v in ["ne_id_gov", "ne_id_dep", "label"]), strict=True
            ):
                if head not in mention or tail not in mention:
                    raise ValueError("Unknown ID")
                if k not in TYPES:
                    continue
                counts["target_raw"] += 1
                h, t = mention[head], mention[tail]
                counts["typed_value_raw"] += int(k == VALUE and (h[2], t[2]) == TYPES[k])
                if (head, tail, k) in seen:
                    continue
                seen.add((head, tail, k))
                counts["target_unique"] += 1
                if (h[2], t[2]) != TYPES[k]:
                    bad.append([head, k, tail, h[2], t[2]])
                    counts["type_excluded"] += 1
                    continue
                i, j = idx[head], idx[tail]
                edges.add((i, k, j))
                if k == VALUE:
                    surf.add((surface(x, i), surface(x, j)))
            if bad:
                anomalies.append(dict(uid=uid, excluded=bad))
            counts["string_value_unique"] += len(surf)
            unique_pairs = {(i, j) for i, k, j in edges}
            counts["dual_role_pairs"] += len(edges) - len(unique_pairs)
            if not admissible:
                if edges:
                    raise ValueError("Candidates dropped a gold edge")
                continue
            for i, k, j in edges:
                if k not in OPTIONS[admissible[i, j]]:
                    raise ValueError("Direction mismatch")
                counts[k] += 1
            counts["edges"] += len(edges)
            counts["empty"] += int(not edges)
            counts["pairs"] += len(admissible)
            counts["eligible"] += 1
            counts["multi"] += int(difficulty(x)["multi"])
            counts["repeat"] += int(difficulty(x)["repeat"])
            counts["both_roles"] += int({COND, RESULT} <= {k for _, k, _ in edges})
            counts.update("candidates_" + v for v in admissible.values())
            counts["unlinked_pairs"] += len(admissible) - len(unique_pairs)
            counts["decision_slots"] += sum(len(OPTIONS[v]) for v in admissible.values())
            chosen.add(x["text"])
            inputs.append(x)
            annotations.append(
                dict(uid=uid, edges=[list(e) for e in sorted(edges)], original_ids=list(idx.keys()))
            )
        counts.update(
            documents=len(docs),
            sentences=len(rows),
            wrong_type_sentences=len(anomalies),
            duplicate_selected_sentences=len(inputs) - len(chosen),
            repeated_sentences_prior_splits=len(exact & prev_text),
            repeated_selected_prior_splits=len(chosen & prev_selected),
        )
        prev_text.update(exact)
        prev_selected.update(chosen)
        audit[split] = dict(sorted(counts.items()))
        write(out / (split + ".input.jsonl"), inputs)
        write(out / (split + ".gold.jsonl"), annotations)
        write(out / (split + ".quarantine.jsonl"), anomalies)
    save(out / "audit.json", audit)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="raw")
    p.add_argument("--out", default="data")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    print(json.dumps(prepare(args.raw, args.out, args.download), indent=2))
