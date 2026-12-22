"""Validate complete, paired answer records before creating any labels."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from observe import ARMS, P, digest, dump, number, read, strategy


def assemble(root, split):
    workers = [json.loads(p.read_text()) for p in sorted(root.glob("worker*.json"))]
    if not workers:
        raise ValueError("No collector metadata")
    expected = workers[0]
    source = root / "questions.jsonl"
    if expected["source"] != digest(source.read_bytes()) or expected["protocol"] != P:
        raise ValueError("Question set or protocol mismatch")
    if sorted(w["shard"] for w in workers) != list(range(expected["parts"])):
        raise ValueError("Missing or duplicate worker")
    for w in workers:
        if w != dict(expected, shard=w["shard"]):
            raise ValueError("Mixed worker configuration")
    all_questions = read(source)
    if any(len({q[k] for q in all_questions}) != len(all_questions) for k in ("id", "question")):
        raise ValueError("Duplicate problem across splits")
    rows = [q for q in all_questions if q["split"] == split]
    ids = [q["id"] for q in rows]
    if len(set(ids)) != P[split] or len(ids) != P[split]:
        raise ValueError("Missing or duplicate question")
    runs = {}
    for path in sorted(root.glob(f"{split}-*.jsonl")):
        for x in read(path):
            key = x["id"], x["arm"]
            if key in runs:
                raise ValueError(f"Duplicate outcome: {key}")
            spec = strategy(x["arm"])
            if not (
                0 <= x["thinking_tokens"] <= x["tokens"] <= spec["max_tokens"] and x["tokens"] > 0
            ):
                raise ValueError("Invalid token count")
            if x["finish"] not in {"stop", "length"} or x["capped"] != (x["finish"] == "length"):
                raise ValueError("Unsupported termination")
            if x["unclosed"] and (x["answer"] or x["thinking_tokens"] != x["tokens"]):
                raise ValueError("Missing thinking boundary")
            if spec["enable_thinking"] != bool(x["thinking_tokens"]) or x["prefill"] <= 0:
                raise ValueError("Unexpected thinking state or empty prompt")
            if x["capped"] and x["tokens"] != spec["max_tokens"]:
                raise ValueError("Unexpected truncation")
            runs[key] = x
    if set(runs) != {(i, a) for i in ids for a in ARMS}:
        raise ValueError(f"Incomplete paired observations: {len(runs)}/{len(rows) * len(ARMS)}")
    for q in rows:
        attempts = [runs[q["id"], a] for a in ARMS]
        q["ok"] = [number(x["answer"], x["arm"]) == Decimal(q["gold"]) for x in attempts]
        for attr in ("tokens", "prefill", "thinking_tokens", "capped", "unclosed"):
            q[attr] = [x[attr] for x in attempts]
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    args = p.parse_args()
    for split in args.splits:
        rows = assemble(args.data, split)
        dump(args.data / (split + ".jsonl"), rows)
        print(split, len(rows))
        if split != "test":
            for j, name in enumerate(ARMS):
                print(
                    name,
                    {
                        k: sum(r[k][j] for r in rows) / len(rows)
                        for k in ("ok", "tokens", "thinking_tokens", "capped")
                    },
                )
