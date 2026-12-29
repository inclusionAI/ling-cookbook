#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_dataset.py - Deterministic, zero-leakage dataset builder for Scientific Claim Verification
on official AllenAI SciFact (Wadden et al., EMNLP 2020).

Source:
  Official AllenAI SciFact release archive:
  https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz

Outputs (under --out-dir):
  - train.jsonl            : Gold SciFact train oracle pairs (connected-component split) + BM25 hard-negative NEI pairs
  - val.jsonl              : Disjoint SciFact train-split validation set (0 claim & 0 doc overlap with train)
  - test_scifact_dev.jsonl : Full official SciFact Dev benchmark (340 oracle pairs across 300 claims, untouched)
  - test_hard_neg_nei.jsonl: 150 BM25 hard-negative distractor NEI stress-test pairs (unseen docs only)
  - sample_train_10.jsonl  : First 10 train examples for quick inspection in the cookbook repo
  - dataset_stats.json     : Exact counts, class balance, zero-leakage audit, and SHA-256 checksums
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"

SYSTEM_PROMPT = (
    "You are a strict scientific claim verification engine. Given a scientific claim and a numbered "
    "abstract from a peer-reviewed paper, decide whether the abstract supports the claim, contradicts "
    "the claim, or does not provide enough information.\n"
    "Output ONLY a valid JSON object with two keys in this exact order:\n"
    '{"evidence_sentences": [<0-based sentence indices>], "verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO"}\n'
    "Rules:\n"
    "1. Cite only the minimal sentence indices (at most 3, sorted ascending) that directly entail or refute the claim.\n"
    '2. If the abstract does not clearly support or contradict the claim, output {"evidence_sentences": [], "verdict": "NOT_ENOUGH_INFO"}.\n'
    "3. Output raw JSON only, with no markdown fences or extra commentary."
)

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "which", "with", "this", "these", "those", "their", "into", "than", "then",
    "can", "may", "not", "but", "all", "also", "been", "between", "both", "during",
    "such", "more", "most", "other", "over", "some", "through", "under", "using",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def normalize_claim(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def format_user_prompt(claim: str, title: str, abstract: List[str]) -> str:
    numbered = "\n".join(f"[{idx}] {sent.strip()}" for idx, sent in enumerate(abstract))
    return f"Claim: {claim.strip()}\n\nTitle: {title.strip()}\nAbstract:\n{numbered}"


def format_target_json(verdict: str, evidence_sentences: List[int]) -> str:
    if verdict == "NOT_ENOUGH_INFO":
        ev = []
    else:
        ev = sorted(set(int(i) for i in evidence_sentences))
    return json.dumps({"evidence_sentences": ev, "verdict": verdict}, ensure_ascii=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_scifact_raw(raw_dir: Path) -> Path:
    data_dir = raw_dir / "data"
    expected = ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]
    if all((data_dir / name).exists() for name in expected):
        return data_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = raw_dir / "data.tar.gz"
    if not tgz_path.exists():
        print(f"[Download] Fetching official AllenAI SciFact from {SCIFACT_URL} ...")
        urllib.request.urlretrieve(SCIFACT_URL, tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(raw_dir)
    assert all((data_dir / name).exists() for name in expected), "SciFact archive missing expected files"
    return data_dir


def load_corpus(path: Path) -> Dict[int, Dict[str, Any]]:
    corpus: Dict[int, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            corpus[int(row["doc_id"])] = row
    return corpus


def load_claims(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def extract_oracle_pairs(
    claims: List[Dict[str, Any]],
    corpus: Dict[int, Dict[str, Any]],
    split_tag: str,
) -> List[Dict[str, Any]]:
    """
    Convert SciFact claims into oracle (claim, abstract) verification examples.
    Each cited document becomes one example with exact ground-truth verdict and all valid rationale sets.
    """
    examples: List[Dict[str, Any]] = []
    for row in claims:
        claim_id = int(row["id"])
        claim = row["claim"].strip()
        ev_map = row.get("evidence", {}) or {}
        cited = [int(d) for d in row.get("cited_doc_ids", [])]
        doc_ids = list(dict.fromkeys([int(k) for k in ev_map.keys()] + cited))

        for doc_id in doc_ids:
            doc = corpus[doc_id]
            title = doc.get("title", "").strip()
            abstract = [s.strip() for s in doc["abstract"]]
            num_sents = len(abstract)

            if str(doc_id) in ev_map and ev_map[str(doc_id)]:
                rationale_entries = ev_map[str(doc_id)]
                labels = {entry["label"] for entry in rationale_entries}
                assert len(labels) == 1, f"Mixed labels for claim={claim_id}, doc={doc_id}: {labels}"
                verdict = next(iter(labels))
                gold_rationales = [
                    sorted(set(int(s) for s in entry["sentences"] if 0 <= int(s) < num_sents))
                    for entry in rationale_entries
                ]
                gold_rationales = [r for r in gold_rationales if r]
                # Canonical training target: shortest valid rationale (tie-break by earliest sentence index)
                canonical = min(gold_rationales, key=lambda r: (len(r), r))
                # Cap canonical target at 3 sentences per official SciFact abstract_rationalized rule
                canonical = canonical[:3]
            else:
                verdict = "NOT_ENOUGH_INFO"
                gold_rationales = []
                canonical = []

            user_content = format_user_prompt(claim, title, abstract)
            assistant_content = format_target_json(verdict, canonical)
            examples.append(
                {
                    "id": f"{split_tag}_c{claim_id}_d{doc_id}",
                    "claim_id": claim_id,
                    "doc_id": doc_id,
                    "source": "scifact_oracle",
                    "claim": claim,
                    "title": title,
                    "abstract": abstract,
                    "num_sentences": num_sents,
                    "gold_verdict": verdict,
                    "canonical_evidence": canonical,
                    "gold_rationales": gold_rationales,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": assistant_content},
                    ],
                }
            )
    return examples


def connected_component_split(
    pairs: List[Dict[str, Any]],
    val_ratio: float = 0.12,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split training pairs into (train, val) along (claim_id, doc_id) bipartite connected components
    so train and val share ZERO claim_ids AND ZERO doc_ids.
    """
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for p in pairs:
        c_node = f"c:{p['claim_id']}"
        d_node = f"d:{p['doc_id']}"
        parent.setdefault(c_node, c_node)
        parent.setdefault(d_node, d_node)
        union(c_node, d_node)

    comp_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        comp_map[find(f"c:{p['claim_id']}")].append(p)

    components = sorted(comp_map.values(), key=lambda items: min(x["claim_id"] for x in items))
    rng = random.Random(seed)
    rng.shuffle(components)

    target_val = int(round(len(pairs) * val_ratio))
    val_pairs: List[Dict[str, Any]] = []
    train_pairs: List[Dict[str, Any]] = []

    # Greedily select small-to-medium components into val to match target_val cleanly
    for comp in components:
        if len(val_pairs) < target_val and (len(val_pairs) + len(comp) <= target_val + 8):
            val_pairs.extend(comp)
        else:
            train_pairs.extend(comp)

    return train_pairs, val_pairs


class PurePythonBM25:
    """Lightweight deterministic BM25 over SciFact corpus for hard-negative NEI retrieval."""

    def __init__(self, corpus: Dict[int, Dict[str, Any]], allowed_doc_ids: Set[int], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = sorted(allowed_doc_ids)
        self.doc_tfs: Dict[int, Counter] = {}
        self.doc_lens: Dict[int, int] = {}
        self.postings: Dict[str, List[int]] = defaultdict(list)

        total_len = 0
        for doc_id in self.doc_ids:
            doc = corpus[doc_id]
            text = doc.get("title", "") + " " + " ".join(doc["abstract"])
            toks = tokenize(text)
            tf = Counter(toks)
            self.doc_tfs[doc_id] = tf
            self.doc_lens[doc_id] = len(toks)
            total_len += len(toks)
            for term in tf:
                self.postings[term].append(doc_id)

        self.n_docs = len(self.doc_ids)
        self.avgdl = total_len / max(self.n_docs, 1)
        self.idf = {
            term: math.log((self.n_docs - len(docs) + 0.5) / (len(docs) + 0.5) + 1.0)
            for term, docs in self.postings.items()
        }

    def top1_excluding(self, query: str, exclude_docs: Set[int]) -> int | None:
        q_terms = set(tokenize(query))
        scores: Dict[int, float] = defaultdict(float)
        for term in q_terms:
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for doc_id in self.postings[term]:
                if doc_id in exclude_docs:
                    continue
                tf = self.doc_tfs[doc_id][term]
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1.0)) / denom
        if not scores:
            return None
        return max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def build_hard_negatives(
    source_pairs: List[Dict[str, Any]],
    corpus: Dict[int, Dict[str, Any]],
    bm25: PurePythonBM25,
    max_count: int,
    split_tag: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Create topically similar BM25 hard-negative NEI pairs for SUPPORT/CONTRADICT claims,
    drawing strictly from bm25's allowed pool (zero leakage across splits).
    """
    claim_to_docs: Dict[int, Set[int]] = defaultdict(set)
    claim_to_text: Dict[int, str] = {}
    for p in source_pairs:
        claim_to_docs[p["claim_id"]].add(p["doc_id"])
        if p["gold_verdict"] in ("SUPPORT", "CONTRADICT"):
            claim_to_text[p["claim_id"]] = p["claim"]

    cand_claim_ids = sorted(claim_to_text.keys())
    rng = random.Random(seed)
    rng.shuffle(cand_claim_ids)

    hard_negs: List[Dict[str, Any]] = []
    for cid in cand_claim_ids:
        if len(hard_negs) >= max_count:
            break
        claim = claim_to_text[cid]
        neg_doc_id = bm25.top1_excluding(claim, exclude_docs=claim_to_docs[cid])
        if neg_doc_id is None:
            continue
        doc = corpus[neg_doc_id]
        title = doc.get("title", "").strip()
        abstract = [s.strip() for s in doc["abstract"]]
        user_content = format_user_prompt(claim, title, abstract)
        assistant_content = format_target_json("NOT_ENOUGH_INFO", [])
        hard_negs.append(
            {
                "id": f"{split_tag}_hn_c{cid}_d{neg_doc_id}",
                "claim_id": cid,
                "doc_id": neg_doc_id,
                "source": "bm25_hard_negative",
                "claim": claim,
                "title": title,
                "abstract": abstract,
                "num_sentences": len(abstract),
                "gold_verdict": "NOT_ENOUGH_INFO",
                "canonical_evidence": [],
                "gold_rationales": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            }
        )
    return hard_negs


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage SciFact claim verification datasets.")
    ap.add_argument("--raw-dir", type=str, required=True, help="Directory to cache/extract official SciFact tarball.")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for JSONL splits and stats.")
    ap.add_argument("--val-ratio", type=float, default=0.12)
    ap.add_argument("--train-hard-negs", type=int, default=120)
    ap.add_argument("--val-hard-negs", type=int, default=16)
    ap.add_argument("--test-hard-negs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_data_dir = ensure_scifact_raw(Path(args.raw_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(raw_data_dir / "corpus.jsonl")
    raw_train_claims = load_claims(raw_data_dir / "claims_train.jsonl")
    dev_claims = load_claims(raw_data_dir / "claims_dev.jsonl")

    # Decontaminate exact normalized claim-text overlaps between raw SciFact train and dev
    dev_norm_claims = {normalize_claim(c["claim"]) for c in dev_claims}
    decontaminated_ids: List[int] = []
    train_claims: List[Dict[str, Any]] = []
    for c in raw_train_claims:
        if normalize_claim(c["claim"]) in dev_norm_claims:
            decontaminated_ids.append(int(c["id"]))
        else:
            train_claims.append(c)

    all_train_oracle = extract_oracle_pairs(train_claims, corpus, split_tag="tr")
    dev_oracle = extract_oracle_pairs(dev_claims, corpus, split_tag="dev")

    train_oracle, val_oracle = connected_component_split(
        all_train_oracle, val_ratio=args.val_ratio, seed=args.seed
    )

    train_oracle_docs = {p["doc_id"] for p in train_oracle}
    val_oracle_docs = {p["doc_id"] for p in val_oracle}
    dev_oracle_docs = {p["doc_id"] for p in dev_oracle}

    # Partition remaining corpus documents into 3 strictly disjoint pools for BM25 hard negatives
    used_docs = train_oracle_docs | val_oracle_docs | dev_oracle_docs
    unused_docs = sorted(set(corpus.keys()) - used_docs)
    rng = random.Random(args.seed)
    rng.shuffle(unused_docs)

    n_unused = len(unused_docs)
    pool_train_hn = set(unused_docs[: int(n_unused * 0.60)])
    pool_val_hn = set(unused_docs[int(n_unused * 0.60) : int(n_unused * 0.75)])
    pool_test_hn = set(unused_docs[int(n_unused * 0.75) :])

    bm25_train = PurePythonBM25(corpus, pool_train_hn)
    bm25_val = PurePythonBM25(corpus, pool_val_hn)
    bm25_test = PurePythonBM25(corpus, pool_test_hn)

    train_hn = build_hard_negatives(
        train_oracle, corpus, bm25_train, max_count=args.train_hard_negs, split_tag="tr", seed=args.seed
    )
    val_hn = build_hard_negatives(
        val_oracle, corpus, bm25_val, max_count=args.val_hard_negs, split_tag="val", seed=args.seed + 1
    )
    test_hn = build_hard_negatives(
        dev_oracle, corpus, bm25_test, max_count=args.test_hard_negs, split_tag="dev", seed=args.seed + 2
    )

    train_rows = train_oracle + train_hn
    val_rows = val_oracle + val_hn
    rng_shuffle = random.Random(args.seed)
    rng_shuffle.shuffle(train_rows)
    rng_shuffle.shuffle(val_rows)

    # Annotate official SciFact Dev rows with whether doc_id was unseen during training/validation
    trainval_docs = {p["doc_id"] for p in train_rows} | {p["doc_id"] for p in val_rows}
    for r in dev_oracle:
        r["is_unseen_doc"] = r["doc_id"] not in trainval_docs
    for r in test_hn:
        r["is_unseen_doc"] = True

    # === Strict Zero-Leakage Assertions ===
    train_cids = {r["claim_id"] for r in train_rows}
    val_cids = {r["claim_id"] for r in val_rows}
    dev_cids = {r["claim_id"] for r in dev_oracle}
    train_ctexts = {normalize_claim(r["claim"]) for r in train_rows}
    val_ctexts = {normalize_claim(r["claim"]) for r in val_rows}
    dev_ctexts = {normalize_claim(r["claim"]) for r in dev_oracle}
    train_docs = {r["doc_id"] for r in train_rows}
    val_docs = {r["doc_id"] for r in val_rows}
    test_hn_docs = {r["doc_id"] for r in test_hn}

    assert len(train_cids & val_cids) == 0, "Claim ID leakage between train and val!"
    assert len(train_cids & dev_cids) == 0, "Claim ID leakage between train and dev!"
    assert len(val_cids & dev_cids) == 0, "Claim ID leakage between val and dev!"
    assert len(train_ctexts & dev_ctexts) == 0, "Claim text leakage between train and dev!"
    assert len(train_ctexts & val_ctexts) == 0, "Claim text leakage between train and val!"
    assert len(train_docs & val_docs) == 0, "Doc ID leakage between train and val!"
    assert len(test_hn_docs & (train_docs | val_docs | dev_oracle_docs)) == 0, "Hard-neg test doc leakage!"

    files = {
        "train.jsonl": train_rows,
        "val.jsonl": val_rows,
        "test_scifact_dev.jsonl": dev_oracle,
        "test_hard_neg_nei.jsonl": test_hn,
        "sample_train_10.jsonl": train_rows[:10],
    }
    checksums: Dict[str, str] = {}
    for fname, rows in files.items():
        fpath = out_dir / fname
        write_jsonl(fpath, rows)
        checksums[fname] = sha256_file(fpath)

    def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "count": len(rows),
            "unique_claims": len({r["claim_id"] for r in rows}),
            "unique_docs": len({r["doc_id"] for r in rows}),
            "verdicts": dict(Counter(r["gold_verdict"] for r in rows)),
            "sources": dict(Counter(r["source"] for r in rows)),
        }

    unseen_dev_rows = [r for r in dev_oracle if r["is_unseen_doc"]]
    stats = {
        "benchmark": "AllenAI SciFact (Wadden et al., EMNLP 2020)",
        "source_url": SCIFACT_URL,
        "seed": args.seed,
        "splits": {
            "train": summarize(train_rows),
            "val": summarize(val_rows),
            "test_scifact_dev": {
                **summarize(dev_oracle),
                "unseen_doc_pairs": len(unseen_dev_rows),
                "unseen_doc_verdicts": dict(Counter(r["gold_verdict"] for r in unseen_dev_rows)),
            },
            "test_hard_neg_nei": summarize(test_hn),
        },
        "zero_leakage_audit": {
            "decontaminated_raw_train_claim_ids": sorted(decontaminated_ids),
            "train_vs_val_claim_id_overlap": 0,
            "train_vs_val_doc_id_overlap": 0,
            "train_vs_dev_claim_id_overlap": 0,
            "train_vs_dev_claim_text_overlap": 0,
            "test_hard_neg_vs_trainval_doc_overlap": 0,
        },
        "sha256": checksums,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
