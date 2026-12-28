"""Fine-tune the official Ling checkpoint only on the measured inspection histories."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import time
from pathlib import Path

from recipe.model_files import REVISION, verify

from .tools import HOME, TOOLS, digest, dumps, ensure, hashfile, lines, parse, store

C = json.loads((HOME / "config.json").read_bytes())
OUT = HOME / "results/sft"


def encode(tok, m):
    def render(history, generation=False):
        return tok.apply_chat_template(
            history, tools=TOOLS, enable_thinking=False, tokenize=False, add_generation_prompt=generation
        )

    def tokens(s):
        return tok.encode(s, add_special_tokens=False)

    text = render(m)
    ids = tokens(text)
    ensure(len(ids) <= C["max_len"], "truncation")
    labels = [-100] * len(ids)
    decision = None
    for i in range(2, len(m), 2):
        ensure(m[i]["role"] == "assistant", "bad supervision")
        before = render(m[:i], True)
        end = render(m[: i + 1])
        left, right = tokens(before), tokens(end)
        a, b = len(left), len(right)
        ensure(
            end.startswith(before)
            and text.startswith(end)
            and ids[:a] == left
            and ids[:b] == right
            and tok.eos_token_id in ids[a:b],
            "prefix or EOS changed",
        )
        ensure(
            left
            == tok.apply_chat_template(
                m[:i], tools=TOOLS, enable_thinking=False, add_generation_prompt=True, tokenize=True
            ),
            "inference mismatch",
        )
        act, y = parse(end[len(before) :].strip().removesuffix("<|role_end|>").strip())
        if i == len(m) - 1:
            ensure(not act and y == json.loads(m[i]["content"]), "incorrect final serialization")
        else:
            ensure(not y and act == m[i]["tool_calls"][0]["function"], "incorrect tool serialization")
        if i == 4:
            # First generated token after seeing the list. Its class selects continue or stop.
            begin = sum(y != -100 for y in labels)
            decision = (begin, begin + b - a)
            expected = "<tool_call>" if act else "{"
            got = tok.decode([ids[a]], clean_up_tokenization_spaces=False).strip()
            ensure(got and (got.startswith(expected) or expected.startswith(got)), "branch token")
        labels[a:b] = ids[a:b]
    ensure(decision is not None, "missing list decision")
    return ids, labels, decision


def prepare(tok):
    fn = HOME / "data/sft.jsonl"
    ensure(C["branch_weight"] >= 1 and 0 <= C["turn_mix"] < 1, "invalid loss weights")
    ensure(C["branch_weight"] == 1 or C["turn_mix"] == 0, "use only one auxiliary objective")
    ensure(hashfile(fn) == C["train_sha"] and C["revision"] == REVISION, "wrong training files")
    records = lines(fn)
    ds = [encode(tok, r["messages"]) for r in records]
    stats = {
        "count": len(records),
        "turns": sum(len(r["messages"][2::2]) for r in records),
        "model_tokens": sum(sum(v != -100 for v in a) for _, a, _ in ds),
        "tokens": sum(len(x) for x, _, _ in ds),
        "longest": max(len(x) for x, _, _ in ds),
        "encoded": digest([(ids, labels) for ids, labels, _ in ds]),
        "branches": digest([i for _, _, i in ds]),
        "template": digest(tok.chat_template),
    }
    print("training data", stats, flush=True)
    return ds, stats


def train(check=False):
    import numpy as np
    import torch
    from recipe.runtime import load_model, loss
    from transformers import AutoTokenizer

    root = Path(os.environ["LING_HOME"])
    verify(root)
    tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    ds, stats = prepare(tok)
    if check:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ensure(not any(OUT.iterdir()), "use an empty run directory")
    ensure(torch.cuda.mem_get_info()[0] // 2**20 >= 20000, "GPU busy")
    seed = C["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model, _, meta = load_model(str(root), train=True, nf4=True)
    cfg = model.peft_config["default"]
    ensure(cfg.r == C["rank"] and cfg.lora_alpha == C["lora_alpha"], "wrong adapter")
    params = [p for p in model.parameters() if p.requires_grad]
    ensure(
        params and all(".lora_" in n for n, p in model.named_parameters() if p.requires_grad),
        "trainable base",
    )
    raw = hashlib.sha256()
    for p in params:
        raw.update(p.detach().float().cpu().numpy().tobytes())
    opt = torch.optim.AdamW(params, lr=C["lr"], betas=(0.9, 0.95), weight_decay=C["weight_decay"], fused=True)
    acc = C["accumulation"]
    total = math.ceil(len(ds) / acc) * C["epochs"]
    warm = max(1, round(total * C["warmup"]))

    def multiplier(i):
        if i < warm:
            return (i + 1) / warm
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    step = 0
    orders = []
    with (OUT / "progress.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for epoch in range(1, C["epochs"] + 1):
            order = list(range(len(ds)))
            random.Random(seed + epoch).shuffle(order)
            orders.append(digest(order))
            for j in range(0, len(ds), acc):
                group = order[j : j + acc]
                opt.zero_grad(set_to_none=True)
                value = torch.zeros((), device="cuda")
                for idx in group:
                    ids, labels, decision = ds[idx]
                    pad = -len(ids) % 64
                    x = torch.tensor([ids + [0] * pad], device="cuda", dtype=torch.long)
                    y = torch.tensor([labels + [-100] * pad], device="cuda", dtype=torch.long)
                    ce = loss(model, x, y, decision, C["branch_weight"], C["turn_mix"]) / len(group)
                    ce.backward()
                    value += ce.detach()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                lr = schedule.get_last_lr()[0]
                opt.step()
                schedule.step()
                step += 1
                row = {
                    "epoch": epoch,
                    "step": step,
                    "count": len(group),
                    "ce": round(value.item(), 6),
                    "grad": round(float(norm), 6),
                    "lr": lr,
                    "elapsed": round(time.monotonic() - start, 2),
                    "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20),
                }
                print(dumps(row), file=f, flush=True)
                if step == 1 or step % 10 == 0 or step == total:
                    print(dumps(row), flush=True)
    ensure(step == total, "training incomplete")
    cfg.base_model_name_or_path = C["base"]
    model.save_pretrained(OUT / "adapter", safe_serialization=True, save_embedding_layers=False)
    item = {
        "config": C,
        "training": stats,
        "base": REVISION,
        "initial": raw.hexdigest(),
        "order": orders,
        "steps": step,
        "gpu": torch.cuda.get_device_name(),
        "trained_parameters": meta,
        "time_s": round(time.monotonic() - start, 2),
        "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": int(torch.cuda.max_memory_reserved() / 2**20),
        "weights": hashfile(OUT / "adapter/adapter_model.safetensors"),
        "adapter_config": hashfile(OUT / "adapter/adapter_config.json"),
        "progress": hashfile(OUT / "progress.jsonl"),
        "hashes": {
            p: hashfile(HOME.parent / p)
            for p in (
                "rx/tools.py",
                "rx/train.py",
                "rx/config.json",
                "recipe/runtime.py",
                "recipe/experts.py",
                "recipe/model_files.py",
                "configs/hf_files.json",
            )
        },
        "dependencies": {
            k: importlib.metadata.version(k)
            for k in (
                "torch",
                "transformers",
                "peft",
                "bitsandbytes",
                "fla-core",
                "flash-linear-attention",
                "triton",
                "safetensors",
            )
        },
    }
    store(OUT / "summary.json", [item])
    print("trained", step, item["time_s"], item["weights"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    train(p.parse_args().check)
