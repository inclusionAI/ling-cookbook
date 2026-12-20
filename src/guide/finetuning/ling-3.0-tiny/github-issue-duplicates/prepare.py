"""Build issue-ranking examples offline with Python 3.10+ and the standard library.

--input accepts UTF-8 JSONL, one public, already de-identified issue per line:
{"repo":"org/project","number":1,"created_at":"2025-01-01T00:00:00Z",
 "title":"Example","body":"","duplicate_of":null}
duplicate_of is the number of a confirmed earlier issue in the same repository.
Use exclude=true for reserved issues, flagged=true for unresolved suspected
duplicates and eligible=false for links used only to follow redirects.
"""

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ("train", "validation", "test")
LETTERS = "ABCDE"


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def clean(value):
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(
        r"(?im)^.*(?:duplicate of|dupe of|closed as duplicate|重复于).*$", " ", value
    )
    value = re.sub(
        r"(?i)\b(?:password|token|secret|api[_-]?key|authorization)\s*[:=].*",
        " ",
        value,
    )
    value = re.sub(
        r"(?i)https?://\S+|[\w.+-]*@[\w.-]+|#\d+\b|[a-z0-9_+/=-]{48,}", " ", value
    )
    value = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", " ", value)
    return " ".join(value.split())


def fingerprint(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def tokens(text):
    return re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]", text.casefold())


def load(rows):
    docs = {}
    for row in rows:
        repo, number = row["repo"], int(row["number"])
        key = repo, number
        if key in docs:
            raise ValueError(f"Repeated issue ID: {key}")
        time = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
        if not time.tzinfo:
            raise ValueError("created_at must include a UTC offset")
        title, body = clean(row["title"])[:110], clean(row.get("body") or "")[:85]
        text = (title + "\n" + body).strip()
        parent = row.get("duplicate_of")
        reviewed = row.get("reviewed_unique", False)
        if reviewed and (reviewed is not True or parent or row.get("flagged")):
            raise ValueError("A reviewed new issue must have no duplicate link or flag")
        docs[key] = {
            "reviewed": reviewed,
            "time": time.astimezone(timezone.utc),
            "text": text,
            "fp": fingerprint(text),
            "words": tokens(title + " " + text),
            "parent": (repo, int(parent)) if parent else None,
            "eligible": row.get("eligible", True),
            "exclude": row.get("exclude", False)
            or not title
            or (row.get("flagged", False) and not parent),
        }
    return docs


def groups(docs):
    """Merge duplicate chains. Drop broken chains and ambiguous copies across roots."""
    roots, blocked = {}, set()
    copies = defaultdict(set)
    for key, doc in docs.items():
        root = key
        while parent := docs[root]["parent"]:
            if parent not in docs or docs[parent]["time"] >= docs[root]["time"]:
                blocked.add(root)
                break
            root = parent
        roots[key] = root
        if doc["exclude"]:
            blocked.add(root)
        copies[doc["fp"]].add(root)
    for owners in copies.values():
        if len(owners) > 1:
            blocked.update(owners)
    return {key: root for key, root in roots.items() if root not in blocked}


def partition(docs, roots, holdout, seed, development=False):
    """Time-split queries, retaining a cluster only in its newest partition."""
    queries = defaultdict(list)
    for key, root in roots.items():
        if (key != root or docs[key]["reviewed"]) and docs[key]["eligible"]:
            queries[key[0]].append(key)
    owner, examples = {}, defaultdict(list)
    for repo, keys in sorted(queries.items()):
        keys.sort(key=lambda k: (docs[k]["time"], k))
        fractions = (0.75,) if development else (0.70, 0.85)
        cuts = [docs[keys[int(len(keys) * p)]]["time"] for p in fractions]
        seen = set()
        for key in reversed(keys):
            d = docs[key]
            name = (
                "holdout"
                if repo in holdout
                else SPLITS[sum(d["time"] >= c for c in cuts)]
            )
            if owner.setdefault(roots[key], name) != name or d["fp"] in seen:
                continue
            seen.add(d["fp"])
            examples[repo, name].append(key)
    pools = defaultdict(list)
    for root in sorted(set(roots.values())):
        repo = root[0]
        # Unlinked distractors also belong to exactly one partition.
        bucket = (
            int(hashlib.sha256(f"{seed}:{repo}:{root[1]}".encode()).hexdigest(), 16)
            % 100
        )
        default = SPLITS[
            int(bucket >= 75) if development else (bucket >= 70) + (bucket >= 85)
        ]
        name = "holdout" if repo in holdout else owner.get(root, default)
        pools[repo, name].append(root)
    return examples, pools


def scored_retrieve(docs, pool, queries):
    """BM25 with doubled titles. Update document frequencies as time advances."""
    pool = sorted(pool, key=lambda k: (docs[k]["time"], k))
    postings, lengths = defaultdict(list), {}
    total = 0
    for key in sorted(queries, key=lambda k: (docs[k]["time"], k)):
        while len(lengths) < len(pool):
            k = pool[len(lengths)]
            if docs[k]["time"] >= docs[key]["time"]:
                break
            words = docs[k]["words"]
            lengths[k] = len(words)
            total += len(words)
            for word, freq in Counter(words).items():
                postings[word].append((k, freq))
        if len(lengths) < 5 or not total:
            continue
        avg = total / len(lengths)
        scores = Counter()
        query_idf = 0.0
        for word in sorted(set(docs[key]["words"])):
            hits = postings.get(word, ())
            idf = math.log((len(lengths) + 1) / (len(hits) + 0.5))
            query_idf += idf
            for k, freq in hits:
                scores[k] += (
                    idf * freq * 2.5 / (freq + 1.5 * (0.25 + 0.75 * lengths[k] / avg))
                )
        if len(scores) >= 5:
            ranked = sorted(scores, key=lambda k: (-scores[k], k))[:6]
            # A sixth, possibly zero-scoring, issue supports a removal control.
            if len(ranked) == 5 and len(lengths) > 5:
                ranked.append(min(k for k in lengths if k not in scores))
            yield key, ranked, {k: scores[k] for k in ranked}, query_idf


def retrieve(docs, pool, queries):
    for key, ranked, _, _ in scored_retrieve(docs, pool, queries):
        yield key, ranked[:5], ranked[5] if len(ranked) > 5 else None


def build(rows, holdout=(), seed=42, *, with_scores=False, development=False):
    docs = load(rows)
    roots = groups(docs)
    examples, pools = partition(docs, roots, holdout, seed, development)
    result = {split: [] for split in SPLITS}
    rng = random.Random(seed)
    for (repo, split), queries in sorted(examples.items()):
        for key, ranked, scores, idf in scored_retrieve(
            docs, pools[repo, split], queries
        ):
            top = ranked[:5]
            extra = ranked[5] if len(ranked) > 5 else None
            # A reviewed new issue is a root itself. Only earlier rows are retrieved.
            rank = top.index(roots[key]) + 1 if roots[key] in top else None
            candidates = top.copy()
            rng.shuffle(candidates)
            label = LETTERS[candidates.index(roots[key])] if rank else "N"
            result.setdefault(split, []).append(
                {
                    "id": f"{repo}#{key[1]}",
                    "repo": repo,
                    "query": docs[key]["text"],
                    "candidates": [docs[k]["text"] for k in candidates],
                    "label": label,
                    "query_id": key[1],
                    "gold_id": None if docs[key]["reviewed"] else roots[key][1],
                    "candidate_ids": [k[1] for k in candidates],
                    "extra_candidate": docs[extra]["text"] if extra else None,
                    "extra_candidate_id": extra[1] if extra else None,
                    "bm25_rank": rank,
                    "bm25_top1": LETTERS[candidates.index(top[0])],
                }
            )
            sample = result[split][-1]
            if docs[key]["reviewed"]:
                sample["reviewed_unique"] = True
            if with_scores:
                sample.update(
                    bm25_scores=[scores[k] for k in candidates],
                    query_idf=idf,
                    extra_score=scores[extra] if extra else None,
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Issue JSONL file")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--holdout-repo",
        action="append",
        default=[],
        help="Reserve a repository for holdout.jsonl. May be repeated.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--with-scores", action="store_true", help="Keep BM25 features for fusion"
    )
    parser.add_argument(
        "--development",
        action="store_true",
        help="Use 75/25 train/validation for additional repositories",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("--input must be a JSONL file")
    splits = build(
        jsonl(args.input),
        args.holdout_repo,
        args.seed,
        with_scores=args.with_scores,
        development=args.development,
    )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, samples in splits.items():
        print(
            name,
            len(samples),
            dict(sorted(Counter(r["label"] for r in samples).items())),
        )
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for sample in samples:
                print(json.dumps(sample, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
