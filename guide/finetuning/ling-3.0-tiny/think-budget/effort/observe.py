"""Paired offline rollout collection. No model reasoning text is persisted."""

import argparse
import hashlib
import json
import random
import re
import time
from decimal import Decimal
from pathlib import Path

P = json.loads(Path(__file__).with_name("protocol.json").read_text())
ARMS = P["efforts"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return [json.loads(line) for line in Path(p).read_text(encoding="utf8").splitlines()]


def dump(p, rows):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode("utf8"))
    tmp.replace(p)


def prepare(snapshot):
    import pyarrow.parquet as pq

    rng = random.Random(P["seed"])
    result = []
    for split in ("train", "test"):
        rows = pq.read_table(next((Path(snapshot) / "main").glob(split + "-*.parquet"))).to_pylist()
        order = list(range(len(rows)))
        rng.shuffle(order)
        start, end = (
            (0, P["train"] + P["val"])
            if split == "train"
            else (P["skip_test"], P["skip_test"] + P["test"])
        )
        for j, i in enumerate(order[start:end]):
            q = rows[i]["question"].strip()
            gold = rows[i]["answer"].split("####")[-1].strip().replace(",", "")
            result.append(
                {
                    "id": f"{split}-{i}",
                    "question": q,
                    "gold": str(Decimal(gold)),
                    "split": "val" if split == "train" and j >= P["train"] else split,
                }
            )
    assert (
        len(result)
        == len({r["question"] for r in result})
        == sum(P[k] for k in ("train", "val", "test"))
    )
    return result


def strategy(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    thinking = arm not in ("off", "compact")
    return {
        "enable_thinking": thinking,
        "reasoning_effort": arm if thinking else None,
        "max_tokens": P["compact_cap"] if arm == "compact" else P["cap"],
        "instruction": P["compact_instruction"] if arm == "compact" else P["instruction"],
    }


def prompt(tok, q, arm):
    s = strategy(arm)
    kw = {"enable_thinking": s["enable_thinking"]}
    if s["enable_thinking"]:
        kw["reasoning_effort"] = arm
    return tok.apply_chat_template(
        [{"role": "user", "content": q + "\n" + s["instruction"]}],
        tokenize=False,
        add_generation_prompt=True,
        **kw,
    )


def check_template(tok):
    variants = [prompt(tok, "1+1?", a) for a in ARMS[:4]]
    if len(set(variants)) != 4 or any(not x.rstrip().endswith("<think>") for x in variants[1:]):
        raise RuntimeError("Model template failed the four-effort control check")
    if not variants[0].rstrip().endswith("</think>"):
        raise RuntimeError("Thinking could not be disabled")
    return [digest(x.encode()) for x in variants]


def number(text, arm):
    if arm == "compact":
        if "####" not in text:
            return None
        text = text.rsplit("####", 1)[1]
    text = text.strip().replace("−", "-").replace("**", "")
    m = re.fullmatch(r"\$?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\.?%?", text)
    return Decimal(m[1].replace(",", "")) if m else None


def observe(seq, close, arm, tok):
    ids = list(seq.token_ids)
    split = ids.index(close) + 1 if close in ids else 0
    missing_end = strategy(arm)["enable_thinking"] and not split
    if missing_end:
        split = len(ids)
    text = tok.decode(ids[split:], skip_special_tokens=True).strip()
    return {
        "tokens": len(ids),
        "thinking_tokens": split,
        "answer": text,
        "unclosed": missing_end,
        "capped": seq.finish_reason == "length",
        "finish": seq.finish_reason,
    }


def run(args):
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=96,
        seed=P["seed"],
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    tok = engine.get_tokenizer()
    checks = check_template(tok)
    (close,) = tok.encode("</think>", add_special_tokens=False)
    root = args.out
    source = root / "questions.jsonl"
    meta = {
        "template": checks,
        "protocol": P,
        "source": digest(source.read_bytes()),
        "tp": args.tp,
        "parts": args.parts,
        "shard": args.shard,
        "model": Path(args.model).name,
    }
    name = root / f"worker{args.shard}.json"
    if name.exists() and json.loads(name.read_text()) != meta:
        raise RuntimeError("Incompatible resume. Choose a fresh output folder.")
    name.write_text(json.dumps(meta, indent=2))
    for split in args.splits:
        data = [r for r in read(source) if r["split"] == split][args.shard :: args.parts]
        for i in range(0, len(data), P["batch"]):
            batch = data[i : i + P["batch"]]
            for arm in ARMS:
                file = root / f"{split}-{args.shard}-{i:04}-{arm}.jsonl"
                if file.exists():
                    assert [r["id"] for r in read(file)] == [r["id"] for r in batch]
                    continue
                params = SamplingParams(temperature=0, max_tokens=strategy(arm)["max_tokens"])
                inputs = [prompt(tok, r["question"], arm) for r in batch]
                start = time.perf_counter()
                gens = engine.generate(inputs, params, use_tqdm=False)
                elapsed = time.perf_counter() - start
                rows = []
                for r, ans in zip(batch, gens, strict=True):
                    x = observe(ans.outputs[0], close, arm, tok)
                    rows.append(dict(id=r["id"], arm=arm, prefill=len(ans.prompt_token_ids), **x))
                dump(file, rows)
                print(
                    "DONE",
                    file.name,
                    len(rows),
                    round(elapsed, 2),
                    sum(x["tokens"] for x in rows),
                    sum(x["capped"] for x in rows),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", type=Path)
    p.add_argument("--model", default=P["model"])
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"]
    )
    a = p.parse_args()
    assert 0 <= a.shard < a.parts
    a.out.mkdir(parents=True, exist_ok=True)
    if a.prepare:
        dump(a.out / "questions.jsonl", prepare(a.prepare))
    else:
        run(a)
