"""Build auditable, conversation-disjoint ADD/SKIP decisions from LoCoMo."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from itertools import combinations

from retrieve import CRITIC_CACHE, CRITIC_SPLITS, K, MODEL, REVISION, ROOT, SHA, load_source, memories

SPEC = ROOT / "critic"
OUT = ROOT / "data/critic"
SEED = 20261218
INSTRUCTION = (
    "判断是否把候选记忆加入本轮回答所用的记忆集合。只根据问题、已选记忆和候选判断。"
    "候选提供尚未覆盖且有助作答的事实或有效线索时选 ADD，即使只能回答一部分。"
    "仅重复已有答案、只与主题相关、人物或事件不符时选 SKIP。"
    "会话时间只用于解析相对日期。提问时间时，只有事件描述而无时间线索不算增益。不要回答原问题，"
    '只输出 {"decision":"ADD"} 或 {"decision":"SKIP"}。'
)


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_tsv(name):
    with (SPEC / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def parse_facts(row):
    # Only explicitly checked memories are eligible. Unmarked observations are unknown.
    facts = defaultdict(set)
    for token in row["facts"].split():
        name, ids = token.split("=")
        for i in map(int, ids.split(",")):
            facts[i].add(name)
    for i in map(int, row["no_gain"].split(",")):
        require(i not in facts, f"Contradictory labels: {row['question_id']} / {i}")
        facts[i] = set()
    return dict(facts)


def build():
    src = load_source()
    split_for = {c: s for s, convs in CRITIC_SPLITS.items() for c in convs}
    require(len(split_for) == sum(map(len, CRITIC_SPLITS.values())), "Duplicate conversation")
    banks = {c: memories(src[c]) for c in split_for}
    cache = json.loads(CRITIC_CACHE.read_text("utf-8"))
    require([cache[k] for k in ("sha256", "model", "revision", "k")] ==
            [SHA, MODEL, REVISION, K], "Unexpected retrieval cache")
    variants = defaultdict(list)
    if (SPEC / "contexts.tsv").is_file():
        for item in read_tsv("contexts.tsv"):
            variants[item["question_id"]].append(item)

    records = {}
    pairs = []
    seen_q = set()
    for rule in read_tsv("facts.tsv"):
        qid = rule["question_id"]
        require(qid not in seen_q, f"Repeated question: {qid}")
        seen_q.add(qid)
        cid, index = qid.split("/")
        split = split_for[cid]
        qa = src[cid]["qa"][int(index)]
        require(int(qa["category"]) != 5, qid)
        rank = {i: j for j, (i, _) in enumerate(cache["ranks"][qid], 1)}
        facts = parse_facts(rule)
        require(len(rank) == K and facts.keys() <= rank.keys(), f"Check Top-K for {qid}")
        rng = random.Random(f"{SEED}/{qid}")
        pos = sorted((i for i in facts if facts[i]), key=rank.get)
        neg = sorted((i for i in facts if not facts[i]), key=rank.get)
        require(len(neg) >= 3, qid)
        bank = banks[cid]

        def memory(n):
            return dict(time=bank[n]["time"], text=bank[n]["text"])

        def add(n, chosen=(), *, rewrite=None, covered=False):
            # The synthetic context is a shorter retelling of n, never a second candidate.
            if rewrite is None:
                require(n not in chosen and len(set(chosen)) == len(chosen), qid)
                order = sorted(chosen, key=lambda i: digest(f"{qid}/{i}"))
                selected = [memory(i) for i in order]
                have = set().union(*(facts[i] for i in order))
                kind = "retrieved"
            else:
                require(not chosen and split == "train" and facts[n], qid)
                order = []
                selected = [dict(time=bank[n]["time"], text=rewrite)]
                have = facts[n] if covered else set()
                kind = "rewritten_context"
            gain = facts[n] - have
            decision = "ADD" if gain else "SKIP"
            reason = ("irrelevant" if not facts[n] else "redundant" if not gain else
                      "partial_overlap" if gain != facts[n] else "complement" if have else "new")
            user = dict(query=qa["question"].strip(), selected_memories=selected,
                        candidate_memory=memory(n))
            require(user["candidate_memory"] not in selected, f"Identical candidate: {qid}")
            uid = digest(compact(user))[:16]
            row = dict(id=uid, split=split, question_id=qid, category=qa["category"],
                       input=user, decision=decision, reason=reason, origin=kind,
                       candidate_id=n, candidate_rank=rank[n], candidate_refs=bank[n]["refs"],
                       selected_ids=order, selected_refs=[bank[i]["refs"] for i in order],
                       covered_facts=sorted(have), candidate_facts=sorted(facts[n]),
                       added_facts=sorted(gain))
            if rewrite is not None:
                row["rewrite_of"] = n
            require(records.setdefault(uid, row) == row, f"Duplicate with different metadata: {qid}")
            return uid

        def pair(left, right, mode):
            a, b = records[left], records[right]
            require(left != right and a["candidate_id"] == b["candidate_id"], qid)
            require((a["decision"] != b["decision"]) == (mode == "flip"), qid)
            pairs.append(dict(split=split, question_id=qid, mode=mode, origin=a["origin"],
                              left=left, right=right))

        for candidate in pos:
            target = facts[candidate]
            other = [n for n in pos if n != candidate]
            covers = [n for n in other if target <= facts[n]]
            contributes = [n for n in other if target - facts[n]]
            rng.shuffle(contributes)
            # Prefer a useful but incomplete context to a completely unrelated one.
            control = contributes[0] if contributes else rng.choice(neg)
            extra = rng.choice([i for i in neg if i != control])
            add(candidate)
            one = add(candidate, [control])
            two = add(candidate, [control, extra])
            pair(one, two, "stable")
            if covers:
                cover = rng.choice(covers)
                pair(one, add(candidate, [cover]), "flip")
                pair(two, add(candidate, [cover, extra]), "flip")
            if len(contributes) >= 2:
                add(candidate, contributes[:2])
            # Two partial memories can jointly make a richer candidate redundant.
            for x, y in combinations(contributes, 2):
                if target <= facts[x] | facts[y]:
                    pair(add(candidate, [x, extra]), add(candidate, [x, y]), "flip")
                    break

        # Select hard negatives by rank. Do not treat every non-gold ID as a negative.
        if not pos:
            for n in neg:
                add(n)
        nneg = min(2, len(pos)) if pos else 1
        for candidate in neg[:nneg]:
            others = [n for n in neg if n != candidate]
            first = rng.choice(pos if pos and rng.random() < 0.65 else others)
            extra = rng.choice([n for n in others if n != first])
            add(candidate)
            if len(pos) >= 2:
                add(candidate, rng.sample(pos, 2))
            pair(add(candidate, [first]), add(candidate, [first, extra]), "stable")

        for item in variants.pop(qid, []):
            n = int(item["observation"])
            require(n in pos and item["missing"] and item["covered"], qid)
            pair(add(n, rewrite=item["missing"]),
                 add(n, rewrite=item["covered"], covered=True), "flip")

    require(not variants, "Unmatched context rewrite")
    return records, pairs


def as_chat(r):
    return {"messages": [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": compact(r["input"])},
        {"role": "assistant", "content": compact({"decision": r["decision"]})},
    ]}


def jsonl(items):
    return "".join(compact(x) + "\n" for x in items)


def assemble(records, pairs):
    package = {}
    summary = dict(seed=SEED, source_sha256=SHA, embedder=MODEL, revision=REVISION, k=K, splits={})
    for split, convs in CRITIC_SPLITS.items():
        rows = [r for r in records.values() if r["split"] == split]
        random.Random(f"{SEED}/{split}").shuffle(rows)
        edges = [p for p in pairs if p["split"] == split]
        report = dict(
            conversations=convs, questions=len({r["question_id"] for r in rows}),
            examples=len(rows), labels=Counter(r["decision"] for r in rows),
            reasons=Counter(r["reason"] for r in rows), origin=Counter(r["origin"] for r in rows),
            pairs=Counter(p["mode"] for p in edges),
            flip_questions=len({p["question_id"] for p in edges if p["mode"] == "flip"}),
            context_lengths=Counter(len(r["input"]["selected_memories"]) for r in rows))
        package[split + ".jsonl"] = jsonl(map(as_chat, rows))
        report["sha256"] = digest(package[split + ".jsonl"])
        summary["splits"][split] = report
        for i, row in enumerate(rows, 1):
            row["line"] = i
    audit = sorted(records.values(), key=lambda r: (r["split"], r["line"]))
    metadata = {"audit.jsonl": jsonl(audit), "pairs.jsonl": jsonl(pairs),
                "stats.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n"}
    return package, metadata, summary


def main():
    records, pairs = build()
    package, metadata, summary = assemble(records, pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    for file, content in {**package, **metadata}.items():
        (OUT / file).write_bytes(content.encode("utf-8"))
    notice = (SPEC / "NOTICE.txt").read_text("utf-8")
    linked = {p[side] for p in pairs for side in ("left", "right")}
    data = {"records": {k: records[k] for k in sorted(linked)}, "pairs": pairs}
    template = (SPEC / "preview.html.in").read_text("utf-8")
    html = template.replace("/*PAYLOAD*/null", compact(data).replace("<", "\\u003c"))
    (OUT / "preview.html").write_text(html, encoding="utf-8")
    with zipfile.ZipFile(OUT / "memorycritic-sft.zip", "w") as z:
        for name, content in {**package, "NOTICE.txt": notice}.items():
            z.writestr(zipfile.ZipInfo(name), content.encode("utf-8"), zipfile.ZIP_DEFLATED)
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
