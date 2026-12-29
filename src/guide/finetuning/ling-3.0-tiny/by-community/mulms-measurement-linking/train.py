"""One-token constrained supervision with a frozen-prefix cache and full-path checks."""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from attention import TARGETS, adapt, last_query, load_sequence, packed
from corpus import VALUE, read, save, sha
from ling import Guard, attach, identity, load_model, tail, vram
from metrics import score, valid_dev
from scoring import labels, pairs, predict, publish_eval


def load_cache(root, split):
    from safetensors.torch import load_file

    folder = Path(root) / split
    spec = read(folder / "runtime.json")
    if any(spec[k] != v for k, v in identity().items()):
        raise ValueError("Cache/runtime mismatch")
    if spec["prompt"] != read(folder / "info.json")["prompt_sha"]:
        raise ValueError("Cache/input mismatch")
    if spec["code"] != sha(Path(__file__).with_name("ling.py")):
        raise ValueError("Cache/model implementation mismatch")
    if spec["cache_sha"] != sha(folder / "full.safetensors"):
        raise ValueError("Corrupt cache")
    data = load_file(str(folder / "full.safetensors"), device="cpu")
    if data["logits"].shape != (spec["count"], 2):
        raise ValueError("Bad cache size")
    data["folder"] = folder
    data["signature"] = sha(folder / "runtime.json")
    return data


def decisions(net, cache, indices, grad):
    if hasattr(net.model.layers[-1].attention.q_a_proj, "lora_A"):
        seq = load_sequence(cache["folder"], cache["signature"])
        x, lens = packed(seq, indices)
        return last_query(net, x, lens, grad)
    a = cache["residual"][indices].to("cuda")
    b = cache["pre_dense"][indices].to("cuda")
    return tail(net, a, b, grad)


def evaluate(net, guard, cache, batch=48, indices=None):
    import torch

    net.eval()
    outputs = []
    if indices is None:
        indices = np.arange(len(cache["logits"]))
    else:
        indices = np.asarray(indices, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(indices), batch):
            guard.watch()
            outputs.append(decisions(net, cache, indices[start : start + batch], False).cpu())
    return torch.cat(outputs).numpy()


def sampling(ref, order, treatment, seed):
    # Negative alternatives to an annotated owner of the very same value.
    owners = {(uid, j) for uid, edges in ref.items() for i, k, j in edges if k == VALUE}
    n = len(order)
    keep = np.ones(n, bool)
    neg = []
    hard = []
    weights = np.ones(n)
    count = Counter((x["uid"], k) for x, i, j, k in order)
    for u, (x, i, j, k) in enumerate(order):
        uid = x["uid"]
        weights[u] = count[uid, k] ** (-0.5)
        if k == VALUE and (i, k, j) not in ref[uid]:
            neg.append(u)
            if (uid, j) in owners:
                hard.append(u)
    if treatment == "no_competitors":
        keep[hard] = False
    elif treatment == "random_drop":
        keep[np.random.default_rng(seed).choice(neg, len(hard), replace=False)] = False
    elif treatment != "tuned":
        raise ValueError(treatment)
    weights /= weights[keep].mean()
    return np.nonzero(keep)[0], weights.astype(np.float32), len(hard)


def supervised(ref, order, treatment, seed, omit=None):
    # The cache contains no labels. In a domain fold, construct targets only for in-fold rows.
    allowed = np.array(
        [u for u, (x, i, j, k) in enumerate(order) if omit is None or x["domain"] != omit],
        dtype=np.int64,
    )
    if not len(allowed):
        raise ValueError("No training examples in this fold")
    part = [order[i] for i in allowed]
    refs = {x["uid"]: ref[x["uid"]] for x, i, j, k in part}
    keep, w, competition = sampling(refs, part, treatment, seed)
    yy = np.full(len(order), -1, np.int64)
    weight = np.zeros(len(order), np.float32)
    yy[allowed] = labels(refs, part)
    weight[allowed] = w
    return allowed[keep], weight, competition, yy


def normalise_adapter(folder):
    # Export only the two adapter files. Keep the default training card local.
    f = folder / "adapter_config.json"
    cfg = read(f)
    cfg["base_model_name_or_path"] = "inclusionAI/Ling-3.0-tiny"
    cfg["revision"] = identity()["revision"]
    save(f, cfg)


def train_one(net, guard, args, train, val):
    import torch

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    ds, ref, order = pairs(args.data, "train", args.features)
    vx, vr, vo = pairs(args.data, "validation", args.features)
    omit = getattr(args, "omit", None)
    dev = valid_dev([x for x in vx if x["domain"] != omit], [x for x in ds if x["domain"] != omit])
    if not dev:
        raise ValueError("Empty validation fold")
    selected, weights, competing, yy = supervised(ref, order, args.variant, args.seed, omit)
    rng = np.random.default_rng(args.seed)
    if args.smoke:
        # Balanced mini-batch for checking the training loop only.
        ids = np.concatenate(
            [rng.choice(np.flatnonzero(yy == v), 12, replace=False) for v in [0, 1]]
        )
        selected = ids
    tag = "smoke" if args.smoke else ("without_" + omit if omit else args.variant)
    if getattr(args, "matched_dense", False):
        if args.smoke or omit or getattr(args, "mode", None) != "dense" or args.variant != "tuned":
            raise ValueError("The matched target control must use all examples")
        tag = "dense_control"
    run = Path(args.out) / tag
    run.mkdir(exist_ok=True, parents=True)
    conf = {
        "seed": args.seed,
        "batch": args.batch,
        "lr": args.lr,
        "epochs": args.epochs,
        "rank": args.rank,
        "alpha": 2 * args.rank,
        "dropout": args.dropout,
        "variant": tag,
        "selected": int(len(selected)),
        "possible_competitor_negatives": competing,
        "objective": "A/B cross entropy, per-sentence per-relation inverse sqrt frequency",
        "validation_selection": "strict micro F1, removing exact train-text collisions, earliest tie",
        "training_gold_sha": sha(Path(args.data) / "train.gold.jsonl"),
        "train_prompt": read(Path(args.features) / "train/info.json")["prompt_sha"],
        "selection_n": len(dev),
        "excluded_domain": omit,
        "training_domains": sorted({order[i][0]["domain"] for i in selected}),
        "selection_domains": sorted({x["domain"] for x in dev}),
        **identity(),
    }
    mode = getattr(args, "mode", "mla")
    if mode not in ("dense", "mla"):
        raise ValueError("Unknown adaptation target")
    conf["mode"] = mode
    style = [
        read(Path(args.features) / s / "info.json").get("prompt_mode", "plain")
        for s in ("train", "validation")
    ]
    if style[0] != style[1]:
        raise ValueError("Use the same prompt mode for training and validation")
    conf["prompt_mode"] = style[0]
    if mode == "mla":
        conf["target"] = TARGETS
    conf["train_script_sha"] = sha(__file__)
    conf["attention_sha"] = sha(Path(__file__).with_name("attention.py"))
    print(conf, flush=True)
    if (run / "config.json").exists() and read(run / "config.json") != conf:
        raise ValueError("Changed run configuration")
    save(run / "config.json", conf)
    adapter = adapt if mode == "mla" else attach
    model, params = adapter(net, args.rank, 2 * args.rank, args.dropout)
    model.eval()
    with torch.no_grad():
        # Compare the trainable suffix against the full untouched decoder on the same inputs.
        probe = selected[: min(24, len(selected))]
        original = train["logits"][probe].numpy()
        diff = float(abs(decisions(net, train, probe, True).cpu().numpy() - original).max())
        print("initial train-path logit difference", diff, flush=True)
        if diff > 0.25:
            raise ValueError("Unfaithful cache replay")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = 18 if args.smoke else math.ceil(len(selected) / args.batch) * args.epochs
    warmup = max(1, round(0.06 * total))
    best = -1.0
    step = 0
    history = []
    begun = time.perf_counter()
    checkpoint = run / "resume.pt"
    if checkpoint.exists() and not args.smoke:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for p, weight in zip(params, state["params"], strict=True):
                p.copy_(weight.to(p.device))
        step = state["step"]
        best = state["best"]
        history = state["history"]
        optimizer.load_state_dict(state["opt"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        print("Resumed at", step)

    def snapshot():
        temp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                step=step,
                best=best,
                history=history,
                params=[p.detach().cpu() for p in params],
                opt=optimizer.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
            temp,
        )
        os.replace(temp, checkpoint)

    book = []
    for epoch in range(1 if args.smoke else args.epochs):
        order_ids = rng.permutation(selected)
        batches = (
            [order_ids] * 18
            if args.smoke
            else [order_ids[u : u + args.batch] for u in range(0, len(order_ids), args.batch)]
        )
        if not args.smoke and len(history) > epoch:
            continue
        model.train()
        for j, idx in enumerate(batches):
            if not args.smoke and epoch * len(batches) + j < step:
                continue
            guard.watch()
            optimizer.zero_grad(set_to_none=True)
            t = min(1.0, (step + 1) / warmup) * (
                0.2
                + 0.8
                * 0.5
                * (1 + math.cos(math.pi * max(step - warmup, 0) / max(1, total - warmup)))
            )
            for group in optimizer.param_groups:
                group["lr"] = args.lr * t
            result = decisions(net, train, idx, True)
            loss_vector = torch.nn.functional.cross_entropy(
                result, torch.as_tensor(yy[idx], device="cuda"), reduction="none"
            )
            loss = (
                loss_vector.mean()
                if args.smoke
                else (loss_vector * torch.as_tensor(weights[idx], device="cuda")).mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            if step == 0 and not norm > 0:
                raise RuntimeError("No gradient through the MoE suffix")
            optimizer.step()
            step += 1
            book.append([step, float(loss.detach()), norm, args.lr * t])
            if step % 20 == 0 or step == 1 or args.smoke:
                print(
                    tag,
                    "step",
                    step,
                    "/",
                    total,
                    "loss",
                    round(book[-1][1], 5),
                    "grad",
                    round(norm, 4),
                    "elapsed",
                    round(time.perf_counter() - begun, 2),
                    vram(),
                    flush=True,
                )
            if not args.smoke and step % 40 == 0:
                snapshot()
        if args.smoke:
            stat = dict(rows=selected.tolist(), loss_curve=book, initial_cache_error=diff, **vram())
            save(run / "report.json", stat)
            break
        logits = evaluate(net, guard, val)
        pred = predict(vx, vo, logits)
        stats = score(dev, vr, pred)["metrics"]
        item = dict(epoch=epoch + 1, step=step, **stats["all"])
        item["pv_f1"] = stats[VALUE]["f1"]
        history.append(item)
        print("Selection", item, flush=True)
        if item["f1"] > best:
            best = item["f1"]
            target = run / "adapter"
            model.save_pretrained(str(target), safe_serialization=True, save_embedding_layers=False)
            normalise_adapter(target)
            np.save(run / "validation.npy", logits)
            save(run / "selection.json", item)
        save(
            run / "report.json",
            dict(
                history=history,
                initial_cache_error=diff,
                latest_session_trace=book,
                wall_s=round(time.perf_counter() - begun, 2),
                trainable=sum(p.numel() for p in params),
                **vram(),
            ),
        )
        snapshot()
    if not args.smoke and not omit:
        values = np.load(run / "validation.npy")
        publish_eval(args.data, args.features, "validation", args.out, {tag: values})
    print(tag, "complete", vram(), flush=True)
    return model


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--data", default="data")
    a.add_argument("--features", default="features")
    a.add_argument("--out", default="runs")
    a.add_argument("--variant", choices=["tuned", "random_drop", "no_competitors"], default="tuned")
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--mode", choices=["dense", "mla"], default="mla")
    a.add_argument("--epochs", type=int, default=5)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--rank", type=int, default=8)
    a.add_argument("--dropout", type=float, default=0.05)
    a.add_argument("--lr", type=float, default=0.00045)
    a.add_argument("--smoke", action="store_true")
    args = a.parse_args()
    guard = Guard()
    train = load_cache(args.features, "train")
    val = load_cache(args.features, "validation")
    model = load_model(args.model, guard)
    train_one(model, guard, args, train, val)


if __name__ == "__main__":
    main()
