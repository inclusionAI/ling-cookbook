"""Candidate audit and invariance of pair prompts to mention-list order. No scoring of test predictions."""

import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

from audit import masked, negative_pv
from corpus import (
    HASH,
    VALUE,
    V,
    candidates,
    dump,
    prompt,
    questions,
    save,
    sha,
    signature,
    surface,
)
from metrics import dataset
from train import sampling


def invariant(xs, seed=42, mode="context"):
    count = 0
    changed = 0
    similar = 0
    permuted = 0
    check = hashlib.sha256()
    rng = random.Random(seed)

    def table(x):
        out = {}
        for q in questions([x]):
            x, i, j, k = q
            anchor = (signature(x, i), k, signature(x, j))
            if anchor in out:
                raise ValueError("Indistinguishable pair")
            out[anchor] = (i, j, prompt(*q, mode=mode))
        return out

    for x in xs:
        perm = list(range(len(x["entities"])))
        rng.shuffle(perm)
        if perm == list(range(len(perm))):
            perm.reverse()
        permuted += int(perm != list(range(len(perm))))
        copy = dict(x, uid="unseen_id", doc="unknown", entities=[x["entities"][i] for i in perm])
        orig = table(x)
        new = table(copy)
        if set(orig) != set(new):
            raise ValueError("Candidate identity depends on local order")
        for k, v in orig.items():
            count += 1
            changed += int(v[:2] != new[k][:2])
            if v[2] != new[k][2]:
                raise ValueError("Prompt leakage from metadata")
            similar += 1
            check.update((dump([k, v[2]]) + "\n").encode("utf8"))
    return dict(
        seed=seed,
        sentences_shuffled=permuted,
        queries=count,
        local_pair_ids_changed=changed,
        identical_model_prompts=similar,
        sha256=check.hexdigest(),
    )


def owner_counts(xs, refs):
    dist = Counter()
    alts = Counter()
    empty = Counter()
    surface_loss = 0
    for x in xs:
        uid = x["uid"]
        edges = refs[uid]
        by_value = Counter(j for i, k, j in edges if k == VALUE)
        for j, (_, _, t) in enumerate(x["entities"]):
            if t == V:
                dist[by_value[j]] += 1
        for i, j, k in candidates(x):
            if k == "pv" and (i, VALUE, j) not in edges:
                if by_value[j]:
                    alts[uid] += 1
                else:
                    empty[uid] += 1
        distinct = {(surface(x, i), surface(x, j)) for i, k, j in edges if k == VALUE}
        surface_loss += int(len(distinct) < sum(by_value.values()))
    return dict(
        value_owner_count=dict(sorted(dist.items())),
        competitor_pv=sum(alts.values()),
        pv_with_unassigned_value=sum(empty.values()),
        sentences_with_competitors=len(alts),
        top_two_competitor_counts=[n for _, n in alts.most_common(2)],
        sentences_affected_by_string_merge=surface_loss,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--prompt-mode", choices=["plain", "context"], default="context")
    p.add_argument("--out", default="runs/checks.json")
    a = p.parse_args()
    report = {}
    text = set()
    template = set()
    domains = set()
    documents = set()
    for split in HASH:
        xs, refs = dataset(a.data, split)
        docs = {x["doc"] for x in xs}
        cats = {x["domain"] for x in xs}
        if docs & documents:
            raise ValueError("Document overlap")
        documents.update(docs)
        report[split] = dict(
            input_sha=sha(Path(a.data) / (split + ".input.jsonl")),
            gt_sha=sha(Path(a.data) / (split + ".gold.jsonl")),
            invariance=invariant(xs, mode=a.prompt_mode),
            ownership=owner_counts(xs, refs),
            negative_pv=negative_pv(xs, refs),
            prior_equal_samples=sum(x["text"] in text for x in xs),
            prior_equal_number_masked_samples=sum(masked(x["text"]) in template for x in xs),
            unseen_domains=sorted(cats - domains),
            domain_sentence_counts=dict(Counter(x["domain"] for x in xs)),
        )
        text.update(x["text"] for x in xs)
        template.update(masked(x["text"]) for x in xs)
        domains.update(cats)
        if split == "train":
            order = list(questions(xs))

            def is_hard(x, i, j, k):
                r = refs[x["uid"]]
                return (
                    k == VALUE
                    and (i, k, j) not in r
                    and any(b == VALUE and t == j for h, b, t in r)
                )

            hard = {k for k, r in enumerate(order) if is_hard(*r)}
            counts = {}
            for arm in ("tuned", "random_drop", "no_competitors"):
                keep, weights, n = sampling(refs, order, arm, 42)
                if n != len(hard):
                    raise ValueError("Inconsistent counts")
                counts[arm] = dict(
                    n=len(keep),
                    competitor_retained=len(hard & set(keep)),
                    positive_retained=sum(
                        int((i, k, j) in refs[x["uid"]]) for x, i, j, k in (order[t] for t in keep)
                    ),
                    competitor_weight_fraction=float(
                        weights[sorted(hard & set(keep))].sum() / weights[keep].sum()
                    ),
                )
            report[split]["arms"] = counts
        print(split, report[split]["invariance"], flush=True)
    save(a.out, report)


if __name__ == "__main__":
    main()
