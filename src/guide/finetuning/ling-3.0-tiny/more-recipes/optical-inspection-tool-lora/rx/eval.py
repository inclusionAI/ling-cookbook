"""Run actual model queries, or verify all generated token prefixes from the cache."""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from recipe.model_files import REVISION, verify

from .tools import (
    CAP,
    HOME,
    LIMIT,
    TOOLS,
    Session,
    digest,
    dumps,
    ensure,
    hashfile,
    lines,
    store,
)
from .train import OUT, C

ARMS = ("bf16-base", "nf4-base", "sft", "reorder")


def inputs():
    fn = HOME / "data/views.jsonl"
    ensure(hashfile(fn) == C["eval_sha"], "changed observations")
    result = dict(lines(fn))
    ensure(len(result) == C["eval_count"], "incorrect observation count")
    return result


def identity(arm):
    ensure(arm in ARMS, "unknown run")
    weight = None
    if arm in ("sft", "reorder"):
        record = json.loads((OUT / "summary.json").read_bytes())
        weight = hashfile(OUT / "adapter/adapter_model.safetensors")
        ensure(
            record["config"] == C
            and record["weights"] == weight
            and record["adapter_config"] == hashfile(OUT / "adapter/adapter_config.json"),
            "different SFT",
        )
    return {
        "arm": arm,
        "revision": REVISION,
        "adapter": weight,
        "nf4": arm != "bf16-base",
        "shift": arm == "reorder",
        "tools": digest(TOOLS),
        "budget": CAP,
        "limit": LIMIT,
        "views": C["eval_sha"],
        "files": {
            f: hashfile(HOME.parent / f)
            for f in (
                "rx/config.json",
                "rx/tools.py",
                "rx/eval.py",
                "rx/train.py",
                "recipe/decode.py",
                "recipe/model_files.py",
                "recipe/experts.py",
                "recipe/runtime.py",
                "configs/hf_files.json",
            )
        },
    }


def encode(tok, ep):
    seq = tok.apply_chat_template(
        ep.messages, tools=TOOLS, enable_thinking=False, add_generation_prompt=True, tokenize=True
    )
    ensure(len(seq) + LIMIT < C["max_len"], "context length exceeded")
    return seq


def blocks(records):
    a = 0
    while a < len(records):
        b = a + 1
        while (
            b < len(records)
            and b - a < C["batch"]
            and ((records[b][0] + 63) // 64) * 64 * (b - a + 1) <= C["tokens_per_batch"]
        ):
            b += 1
        yield records[a:b]
        a = b


def evaluate(arm, mode):
    from transformers import AutoTokenizer

    root = Path(os.environ["LING_HOME"])
    if mode == "generate":
        verify(root)
    tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    config = identity(arm)
    out = HOME / "results" / arm
    if mode == "verify":
        ensure(
            all((out / n).is_file() for n in ("params.json", "generations.jsonl", "predictions.jsonl")),
            "incomplete archive",
        )
    store(out / "params.json", [config])
    cache = out / "generations.jsonl"
    saved = lines(cache) if cache.exists() else []
    net = None

    def generate(tokens):
        nonlocal net
        import torch
        from recipe.decode import generate as greedy
        from recipe.runtime import load_model

        if net is None:
            torch.set_num_threads(2)
            ensure(torch.cuda.mem_get_info()[0] // 2**20 >= 20000, "GPU busy")
            with torch.no_grad():
                net, _, params = load_model(
                    str(root), adapter=OUT / "adapter" if config["adapter"] else None, nf4=config["nf4"]
                )
            print("loaded", arm, params, flush=True)
        return greedy(net, tok, tokens, limit=LIMIT)

    eps = {sid: Session(v, config["shift"]) for sid, v in inputs().items()}
    start = time.monotonic()
    seen = {}
    opening = None
    for turn in range(CAP + 1):
        pending = defaultdict(list)
        for sid, ep in eps.items():
            if not ep.stop:
                pending[digest(ep.messages)].append(sid)
        if not pending:
            break
        records = []
        for context, members in pending.items():
            sample = eps[members[0]]
            ensure(
                context not in seen and all(eps[s].messages == sample.messages for s in members),
                "ambiguous context",
            )
            seq = encode(tok, sample)
            records.append((len(seq), digest(seq), seq, context, members))
        records.sort(key=lambda r: r[:2])
        ensure(len({r[1] for r in records}) == len(records), "token alias")
        if turn == 0:
            opening = digest([[r[1], r[4]] for r in records])
            print("start", arm, len(eps), len(records), opening, flush=True)
        for block in blocks(records):
            prefix = saved[len(seen) : len(seen) + len(block)]
            if len(prefix) < len(block):
                ensure(mode == "generate", "missing responses")
                answers = generate([r[2] for r in block])
                results = [[r[3], r[1], text, bool(ok)] for r, (text, ok) in zip(block, answers, strict=True)]
                ensure(results[: len(prefix)] == prefix, "different partial batch")
                with cache.open("a", encoding="utf8", newline="\n") as f:
                    for row in results[len(prefix) :]:
                        print(dumps(row), file=f)
            else:
                results = prefix
            for r, (key, h, text, ok) in zip(block, results, strict=True):
                ensure(h == r[1] and key == r[3], "modified prefix or tokenizer")
                seen[key] = (text, ok)
                for sid in r[4]:
                    eps[sid].accept(text, ok)
            if mode == "generate" and len(seen) % 48 < len(block):
                print("progress", arm, turn, len(seen), round(time.monotonic() - start, 2), flush=True)
        print("round", turn, len(seen), flush=True)
    ensure(len(seen) >= len(saved) and all(ep.stop for ep in eps.values()), "unfinished workload")
    rows = [{"id": sid, "texts": e.texts, "stop": e.stop} for sid, e in eps.items()]
    store(out / "predictions.jsonl", rows)
    if mode == "verify":
        item = {
            "opening": opening,
            "sessions": len(eps),
            "unique": len(seen),
            "turns": sum(len(r["texts"]) for r in rows),
            "config": hashfile(out / "params.json"),
            "raw": hashfile(cache),
            "predictions": hashfile(out / "predictions.jsonl"),
        }
        store(out / "verified.json", [item])
    print("complete", arm, mode, len(seen), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--mode", choices=("generate", "verify"), default="generate")
    args = p.parse_args()
    evaluate(args.arm, args.mode)
