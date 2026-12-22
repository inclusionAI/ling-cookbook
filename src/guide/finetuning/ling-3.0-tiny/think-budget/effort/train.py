"""Same paired supervision for the frozen backbone and three LoRA configurations."""

import argparse
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from backbone import PREFIX, load
from observe import P, digest, dump, read
from policy import PRICES, RECIPES, choose, utility
from tuning import ValueHead, adapt, last_block, save_bundle


def cache(root, split, rows):
    cache = torch.load(root / (split + ".pt"), weights_only=True, map_location="cpu")
    if (
        cache["ids"] != [r["id"] for r in rows]
        or cache.get("questions") != [digest(r["question"].encode()) for r in rows]
        or len(rows) != P[split]
        or cache["template"] != digest(PREFIX.encode())
    ):
        raise ValueError(f"Rebuild the {split} feature cache")
    return cache["features"]


def data(root, name):
    rows = read(root / (name + ".jsonl"))
    f = cache(root, name, rows)
    labels = [
        torch.tensor([r[k] for r in rows], dtype=torch.float, device="cuda")
        for k in ("ok", "tokens")
    ]
    hidden = torch.stack([x[1] for x in f]).float().cuda()
    return f, hidden, *labels


def forward(core, features, hidden, idx):
    if core is None:
        return hidden[idx]
    return last_block(core, [features[i] for i in idx])


@torch.no_grad()
def validate(core, head, val, bs):
    f, hidden, ok, counts = val
    if core is not None:
        core.eval()
    head.eval()
    x = torch.cat(
        [
            forward(core, f, hidden, list(range(i, min(i + bs, len(f)))))
            for i in range(0, len(f), bs)
        ]
    )
    p, t = head.predict(x)
    brier = (p - ok).square().mean().item()
    cost = ((t - counts) / head.token_std).square().mean().item()
    perf = []
    for price in PRICES:
        idx = [choose(a, b, price) for a, b in zip(p.tolist(), t.tolist())]
        u = utility(ok, counts, price)[torch.arange(len(idx)), idx]
        perf.append(u.mean().item())
    return {"brier": brier, "cost_mse": cost, "score": brier + 0.03 * cost, "utility": perf}


def run(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    f, hidden, ok, counts = data(args.data, "train")
    val = data(args.data, "val")
    path = args.out / args.recipe / str(args.seed)
    net = core = None
    lora = []
    if args.recipe != "head":
        _, net = load(args.model)
        net = adapt(net, args.recipe)
        core = net.get_base_model().model
        core.eval()
        lora = [p for p in net.parameters() if p.requires_grad]
        with torch.no_grad():
            y = last_block(core, f[:24])
            sim = F.cosine_similarity(y, hidden[:24]).min().item()
            if sim < 0.999:
                raise ValueError(f"Cached prefix failed parity test {sim}")
    else:
        sim = 1.0
    torch.manual_seed(args.seed)
    head = ValueHead(hidden.size(1)).cuda()
    head.initialize(hidden, ok, counts)
    trainable = list(head.parameters()) + lora
    opt = torch.optim.AdamW(
        [{"params": head.parameters(), "lr": 0.001}, {"params": lora, "lr": 0.0003}],
        weight_decay=0.05,
    )
    info = {
        "recipe": args.recipe,
        "seed": args.seed,
        "batch": args.batch,
        "epochs": args.epochs,
        "head": sum(p.numel() for p in head.parameters()),
        "lora": sum(p.numel() for p in lora),
        "minimum_cosine": sim,
        "train": digest((args.data / "train.jsonl").read_bytes()),
        "val": digest((args.data / "val.jsonl").read_bytes()),
    }
    print(info, flush=True)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(f)))
        random.shuffle(order)
        head.train()
        if core is not None:
            # Ling's eval-only sparse dispatch is no_grad. Use differentiable dispatch here.
            core.layers[-1].train()
        total = 0
        for start in range(0, len(f), args.batch):
            idx = order[start : start + args.batch]
            x = forward(core, f, hidden, idx)
            logits, cost = head(x)
            target = (counts[idx] - head.token_mean) / head.token_std
            loss = F.binary_cross_entropy_with_logits(logits, ok[idx]) + 0.15 * F.mse_loss(
                cost, target
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(idx)
        metrics = validate(core, head, val, args.batch)
        record = dict(epoch=epoch, loss=total / len(f), **metrics)
        history.append(record)
        print(record, flush=True)
        if metrics["score"] < best:
            best = metrics["score"]
            if net is not None:
                norms = {
                    k: v.detach().norm().item() for k, v in net.named_parameters() if "lora_B." in k
                }
                if any(v <= 0 for v in norms.values()):
                    raise ValueError("An adapter remained at initialization")
                info["lora_B_norms"] = norms
            save_bundle(path, net, head, dict(info, selected=record))
        dump(path / "history.jsonl", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=P["router"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("bundles"))
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--seed", type=int, default=P["seed"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    run(parser.parse_args())
