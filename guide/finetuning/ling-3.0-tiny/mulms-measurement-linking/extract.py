"""Compute frozen-prefix caches and unadapted class logits, without access to labels."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from corpus import read, save, sha
from ling import Guard, identity, load_model, projection_last, tail, vram


def batches(lens, limit):
    slots = []
    for i in np.argsort(lens, kind="stable"):
        n = int(lens[i])
        if n > limit:
            raise ValueError("Token budget below single example length")
        if slots and (len(slots) + 1) * n > limit:
            yield slots
            slots = []
        slots.append(int(i))
    if slots:
        yield slots


def get_inputs(tokens, indices, pad):
    import torch

    lens, ids, offsets = tokens
    x = np.full((len(indices), max(lens[indices])), pad, dtype=np.int64)
    for n, k in enumerate(indices):
        x[n, : lens[k]] = ids[offsets[k] : offsets[k + 1]]
    return torch.tensor(x, device="cuda"), [int(lens[i]) for i in indices]


def tokens(folder):
    obj = np.load(folder / "tokens.npz")
    return obj["lens"], obj["ids"], np.r_[0, obj["lens"].cumsum()]


def run_split(model, guard, folder, budget, probe=False):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    start = time.monotonic()
    tk = tokens(folder)
    info = read(folder / "info.json")
    if info["class_ids"] != [32, 33]:
        raise ValueError("Unexpected class tokens")
    n = info["count"]
    runs = list(batches(tk[0], budget))
    cache = folder / "sequence"
    cache.mkdir(exist_ok=True)
    spec = dict(
        **identity(),
        prompt=info["prompt_sha"],
        batch_tokens=budget,
        count=n,
        representation="decoder23_input_bf16_packed_v1",
        code=sha(Path(__file__).with_name("ling.py")),
        tokens_sha=sha(folder / "tokens.npz"),
    )
    if any(cache.glob("*.safetensors")) and (
        not (cache / "config.json").is_file() or read(cache / "config.json") != spec
    ):
        raise RuntimeError("Different runtime or prompts; start with a clean cache path")
    save(cache / "config.json", spec)
    completed = 0
    first = True
    print("Split", folder.name, "prompts", n, "batches", len(runs), flush=True)
    for part, idx in enumerate(runs):
        path = cache / f"{part:05}.safetensors"
        if path.is_file():
            completed += len(idx)
            continue
        guard.watch()
        x, l = get_inputs(tk, idx, model.config.pad_token_id)
        stored = {}

        def capture(layer, args):
            # Store the entire input to the last block, omitting suffix padding.
            mask = (
                torch.arange(x.shape[1], device=x.device)[None, :]
                < torch.as_tensor(l, device=x.device)[:, None]
            )
            stored["sequence"] = args[0][mask].detach().contiguous()

        handle = model.model.layers[-1].register_forward_pre_hook(capture)
        try:
            buf = projection_last(model, x, l)
        finally:
            handle.remove()
        buf.update(stored)
        buf["lengths"] = torch.as_tensor(l)
        if first:
            guard.watch(force=True)
            with torch.no_grad():
                for fg in (False, True):
                    b = tail(model, buf["residual"], buf["pre_dense"], fg)
                    err = (b - buf["logits"]).abs().max().item()
                    print("suffix replay", fg, err, flush=True)
                    if err > 0.25:
                        raise ValueError("Suffix replay failed")
            print(
                "First batch",
                x.shape,
                vram(),
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
            first = False
        buf["idx"] = torch.as_tensor(idx)
        out = {k: v.cpu().contiguous() for k, v in buf.items()}
        save_file(out, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
        completed += len(idx)
        if part % 10 == 0 or part + 1 == len(runs):
            print(
                folder.name,
                part + 1,
                "/",
                len(runs),
                completed,
                "/",
                n,
                round(time.monotonic() - start, 1),
                "s",
                vram(),
                flush=True,
            )
        if probe:
            return
    blocks = []
    checks = []
    for j in range(len(runs)):
        path = cache / f"{j:05}.safetensors"
        with safe_open(str(path), framework="pt", device="cpu") as obj:
            blocks.append(
                {k: obj.get_tensor(k).clone() for k in ("idx", "residual", "pre_dense", "logits")}
            )
        checks.append(sha(path))
    order = torch.cat([t["idx"] for t in blocks])
    if not torch.equal(order.sort().values, torch.arange(n)):
        raise RuntimeError("Incomplete cache")
    full = {
        k: torch.cat([t[k] for t in blocks])[order.argsort()]
        for k in ["residual", "pre_dense", "logits"]
    }
    save_file(full, str(folder / "full.safetensors.tmp"))
    os.replace(folder / "full.safetensors.tmp", folder / "full.safetensors")
    np.save(folder / "base.npy", full["logits"].numpy())
    save(
        folder / "runtime.json",
        {
            **spec,
            **vram(),
            "batches": len(runs),
            "part_sha256": checks,
            "cache_sha": sha(folder / "full.safetensors"),
            "last_session_sec": round(time.monotonic() - start, 2),
        },
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--features", default="features")
    a.add_argument("--splits", nargs="+", default=["validation", "train"])
    a.add_argument("--budget", type=int, default=3072)
    a.add_argument("--probe", action="store_true")
    args = a.parse_args()
    guard = Guard()
    model = load_model(args.model, guard)
    for split in args.splits:
        run_split(model, guard, Path(args.features) / split, args.budget, args.probe)
        if args.probe:
            break
