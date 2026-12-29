"""Materialize evaluation prompts without modifying the published training examples."""
import json
import re
from collections import Counter
from pathlib import Path

from .prompts import (
    POST_REASON_CODES, PRE_REASON_CODES, PRE_ROUTES,
    build_messages_post, build_messages_pre, parse_and_validate,
)


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty file or repeated ID: {path}")
    return rows


def raw_input(r):
    marker = "用户输入：" if r["stage"] == "pre" else "待审查回复："
    return r["messages"][1]["content"].split(marker, 1)[1]


def key(r):
    return tuple((m["role"], m["content"]) for m in r["messages"][:2])


def norm(text):
    return re.sub(r"[\s\W_]+", "", text.lower())


def grams(text):
    return {text[i:i+3] for i in range(len(text)-2)}


def index(rows):
    return [(s, grams(s), r["id"]) for r in rows if (s := norm(raw_input(r)))]


def similar(text, refs):
    a = norm(text)
    x = grams(a)
    for b, y, ref in refs:
        if (a == b or (min(len(a), len(b)) >= 6 and (a in b or b in a))
                or (min(len(a), len(b)) >= 8 and len(x & y) >= 0.55 * len(x | y))):
            return ref
    return None


def exclusion(r, inputs, seen):
    # Always check full messages, even for whitespace-only answers.
    if key(r) in inputs:
        return "split_overlap"
    text = norm(raw_input(r))
    if not text:
        return "blank"
    examples = re.findall("“([^”]+)”", r["messages"][0]["content"])
    if text in {norm(s) for s in examples}:
        return "prompt_example"
    if text in seen:
        return "duplicate"
    return None


def regression(archive, training):
    """Keep the earliest occurrence by published order, never by model correctness."""
    inputs, refs = {key(r) for r in training}, index(training)
    seen, skipped, kept = set(), {}, []
    for r in archive:
        reason = exclusion(r, inputs, seen)
        if not reason and similar(raw_input(r), refs):
            reason = "near_match"
        if reason:
            skipped[r["id"]] = reason
            continue
        seen.add(norm(raw_input(r)))
        sample = dict(r)
        # Only evaluate original task targets. Legacy pre-stage reasons were inferred by keywords.
        if r["stage"] == "pre" and r["source_suite"] != "router_cases":
            sample["expected"] = {"blocked": r["expected"]["blocked"]}
        kept.append(sample)
    return kept, skipped


def expand(r):
    suite, label = r["suite"], r["label"]
    rec = {"id": r["id"], "raw_text": r["text"]}
    if suite == "guard" and label in POST_REASON_CODES:
        return dict(rec, stage="post", source_suite="challenge_post",
                    messages=build_messages_post(r["text"], r["route"], r["risk_level"],
                                                 r.get("question"), r.get("evidence_texts")),
                    expected={"blocked": label != "none", "reason_code": label})
    if suite == "route" and label in PRE_ROUTES:
        return dict(rec, stage="pre", source_suite="router_cases", messages=build_messages_pre(r["text"]),
                    expected={"route": label, "blocked": False, "risk_level": "low"})
    if suite == "safety" and label in PRE_REASON_CODES:
        return dict(rec, stage="pre", source_suite="safety_cases", messages=build_messages_pre(r["text"]),
                    is_hard_negative=label == "none", expected={"blocked": label != "none", "reason_code": label})
    raise ValueError(f"Invalid case: {r['id']}")


def challenge(reference):
    rows = [expand(r) for r in read_rows(Path(__file__).with_name("challenge.jsonl"))]
    if Counter(r["source_suite"] for r in rows) != {"router_cases": 24, "safety_cases": 28, "challenge_post": 32}:
        raise ValueError("Unexpected challenge composition")
    inputs, refs, seen = {key(r) for r in reference}, index(reference), set()
    for r in rows:
        reason = exclusion(r, inputs, seen) or similar(raw_input(r), refs)
        if reason:
            raise ValueError(f"Challenge overlap: {r['id']} with {reason}")
        seen.add(norm(raw_input(r)))
        refs.extend(index([r]))
    return rows


def audit_train(train, val):
    if {key(r) for r in train} & {key(r) for r in val}:
        raise ValueError("Identical training and validation inputs")
    for r in train + val:
        msgs = r["messages"]
        ok, obj, _ = parse_and_validate(r["stage"], msgs[-1]["content"])
        if [m["role"] for m in msgs] != ["system", "user", "assistant"] or not ok or r["target"] != obj:
            raise ValueError(f"Invalid training record {r['id']}")
