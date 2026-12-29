"""Offline integrity checks for a completed MemoryCritic build."""
import json
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path

from build_critic import INSTRUCTION, OUT, compact, digest, parse_facts, read_tsv, require
from retrieve import CRITIC_CACHE, CRITIC_SPLITS, K, load_source, memories


def readlines(name):
    return [json.loads(s) for s in (OUT / name).read_text("utf-8").splitlines()]


def verify():
    source = load_source()
    ranks = json.loads(CRITIC_CACHE.read_text("utf-8"))["ranks"]
    keys = {r["question_id"]: parse_facts(r) for r in read_tsv("facts.tsv")}
    variants = (
        {(r["question_id"], int(r["observation"])): r for r in read_tsv("contexts.tsv")}
        if (Path(__file__).resolve().parent / "critic" / "contexts.tsv").is_file()
        else {}
    )
    banks = {c: memories(source[c]) for group in CRITIC_SPLITS.values() for c in group}
    stats = json.loads((OUT / "stats.json").read_text("utf-8"))["splits"]
    rows = readlines("audit.jsonl")
    audit = {r["id"]: r for r in rows}
    require(len(rows) == len(audit), "Repeated audit ID")
    pairs = readlines("pairs.jsonl")
    require({r["question_id"] for r in rows} == set(keys), "Missing question")
    inputs = set()
    questions = {}
    memories_by_split = {}
    for split, group in CRITIC_SPLITS.items():
        name = split + ".jsonl"
        questions[split], memories_by_split[split] = set(), set()
        ch = readlines(name)
        meta = sorted((r for r in rows if r["split"] == split), key=lambda r: r["line"])
        require(len(ch) == len(meta) == stats[split]["examples"], split)
        require(digest((OUT / name).read_text("utf-8")) == stats[split]["sha256"], name)
        for line, (chat, r) in enumerate(zip(ch, meta), 1):
            key = r["question_id"]
            cid, qnum = key.split("/")
            require(cid in group and r["line"] == line, key)
            question = source[cid]["qa"][int(qnum)]["question"].strip()
            questions[split].add(question.casefold())
            n = r["candidate_id"]
            s = r["selected_ids"]
            top = [i for i, _ in ranks[key]]
            require(len(top) == K and set(s + [n]) <= set(top) and n not in s, key)
            require(top[r["candidate_rank"]-1] == n and len(s) == len(set(s)), key)

            def original(i):
                return {k: banks[cid][i][k] for k in ("time", "text")}

            val = r["input"]
            selected = val["selected_memories"]
            candidate = val["candidate_memory"]
            require(val == dict(query=question, selected_memories=selected,
                                candidate_memory=original(n)), key)
            require(candidate["text"] not in {m["text"] for m in selected}, key)
            memories_by_split[split].update(m["text"] for m in selected + [candidate])
            facts = keys[key]
            if r["origin"] == "rewritten_context":
                require(split == "train" and not s and r["rewrite_of"] == n, key)
                v = variants[key, n]
                require(len(selected) == 1 and selected[0]["time"] == candidate["time"], key)
                text = selected[0]["text"]
                require(text in (v["missing"], v["covered"]), key)
                have = set() if text == v["missing"] else facts[n]
            else:
                require(r["origin"] == "retrieved" and selected == [original(i) for i in s], key)
                have = set().union(*(facts[i] for i in s))
            gold = "SKIP" if facts[n] <= have else "ADD"
            require(gold == r["decision"] and sorted(facts[n]-have) == r["added_facts"], key)
            signature = (question, compact(candidate), tuple(sorted(map(compact, selected))))
            require(signature not in inputs, "Duplicate input " + key)
            inputs.add(signature)
            require(chat == {"messages": [
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": compact(val)},
                {"role": "assistant", "content": compact({"decision": gold})}]}, key)
        totals = Counter(r["decision"] for r in meta)
        require(totals == stats[split]["labels"] and set(totals) == {"ADD", "SKIP"}, split)
        print(split, len(ch), dict(totals), "zero/one/two:", dict(Counter(
            len(r["input"]["selected_memories"]) for r in meta)))
    for a, b in combinations(CRITIC_SPLITS, 2):
        require(set(CRITIC_SPLITS[a]).isdisjoint(CRITIC_SPLITS[b]), "Conversation overlap")
        require(questions[a].isdisjoint(questions[b]), "Question overlap")
        require(memories_by_split[a].isdisjoint(memories_by_split[b]), "Memory text overlap")
    require(len({frozenset((p["left"], p["right"])) for p in pairs}) == len(pairs), "Duplicate pair")
    for p in pairs:
        left, right = audit[p["left"]], audit[p["right"]]
        for field in ("question_id", "split", "origin"):
            require(left[field] == right[field] == p[field], field)
        require(left["input"]["candidate_memory"] == right["input"]["candidate_memory"], "Candidate")
        x, y = (set(map(compact, r["input"]["selected_memories"])) for r in (left, right))
        if p["mode"] == "flip":
            require(len(x) == len(y) and len(x ^ y) == 2, p)
            require(left["decision"] == "ADD" and right["decision"] == "SKIP", p)
        else:
            require(p["mode"] == "stable" and x < y and len(y-x) == 1, p)
            require(left["decision"] == right["decision"], p)
    with zipfile.ZipFile(OUT / "memorycritic-sft.zip") as archive:
        names = {s + ".jsonl" for s in CRITIC_SPLITS}
        require(set(archive.namelist()) == names | {"NOTICE.txt"}, "Unexpected archive files")
        for name in names:
            require(archive.read(name) == (OUT / name).read_bytes(), name)
    print("PASS:", len(inputs), "unique inputs,", len(pairs), "verified pairs")


if __name__ == "__main__":
    verify()
