"""Train a listwise linear ranker, then a separate binary acceptance model."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from fusion import (
    calibrate,
    candidates,
    category,
    controls,
    gate_features,
    propose,
    rank_scores,
)
from metrics import SLOTS
from pairs import check_splits
from score_fusion import adapter_id, read_cache, signature
from selector import load_rows

L2 = 0.025


def fit(x, y, device, *, weights=None):
    """Fit regularized cross entropy on five scores, or binary loss on one winner."""
    import torch
    import torch.nn.functional as F

    ranking = weights is None
    if not x or len(x) != len(y) or (not ranking and set(y) != {0, 1}):
        raise ValueError("Missing or degenerate fitting data")
    features = torch.tensor(x, device=device, dtype=torch.float64)
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite training feature")
    target = torch.tensor(
        y, device=device, dtype=torch.long if ranking else torch.float64
    )
    flat = features.flatten(0, -2)
    mean = flat.mean(0)
    scale = flat.std(0, unbiased=False).clamp(min=1e-6)
    z = (features - mean) / scale
    params = torch.zeros(
        z.size(-1) + 1, device=device, dtype=z.dtype, requires_grad=True
    )
    if not ranking:
        w = torch.tensor(weights, device=device, dtype=z.dtype)
        w = w / w.sum()
    opt = torch.optim.LBFGS([params], max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = z @ params[:-1] + params[-1]
        if ranking:
            loss = F.cross_entropy(logits, target)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, target, weight=w, reduction="sum"
            )
        loss = loss + 0.5 * L2 * params[:-1].square().sum()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        return loss

    opt.step(closure)
    loss = closure().item()
    # Fold standardization into the exported coefficients for pure-Python replay.
    coef = params.detach()[:-1] / scale
    return {
        "weights": coef.tolist(),
        "bias": float(params.detach()[-1] - mean @ coef),
        "n": len(y),
        "loss": loss,
    }


def fold(row):
    root = row.get("gold_id") or row["query_id"]
    name = f"{row['repo']}#{root}"
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5


def fit_ranker(samples, device, exclude=None):
    hits = [(r, v) for r, v in samples if category(r) == "hit" and fold(r) != exclude]
    return fit(
        [candidates(r, v) for r, v in hits],
        [SLOTS.index(r["label"]) for r, v in hits],
        device,
    )


def fit_models(samples, mode, device, *, compact=False):
    model = {"mode": mode}
    if mode == "fusion":
        out_of_fold = [fit_ranker(samples, device, i) for i in range(5)]
        model["ranker"] = fit_ranker(samples, device)
    x, y, weights = [], [], []
    for r, v in samples:
        ranker = out_of_fold[fold(r)] if mode == "fusion" else None
        scores = rank_scores(r, v, mode, ranker)
        # No tied proposal can pass the inference-time guard.
        if scores.count(max(scores)) > 1:
            continue
        i = scores.index(max(scores))
        x.append(gate_features(r, v, mode, scores, i, compact=compact))
        y.append(int(r["label"] == SLOTS[i]))
        weights.append(0.5 if category(r) == "removed" else 1.0)
    model["gate"] = fit(x, y, device, weights=weights)
    model["gate"]["positives"] = sum(y)
    if compact:
        model["compact"] = True
    return model


def dataset(data, cache_dir, name, digest):
    rows = load_rows(data / (name + ".jsonl"))
    saved = read_cache(cache_dir / (name + ".json"), rows, digest)
    return list(zip(rows, saved["main"], strict=True)) + list(
        zip(controls(rows), saved["controls"], strict=True)
    )


def calibrated(model, validation):
    proposals = [propose(r, v, model) for r, v in validation]
    fit = calibrate([r for r, _ in validation], proposals)
    return dict(model, threshold=fit["threshold"], validation=fit)


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(args):
    import torch

    if args.output.exists():
        raise FileExistsError("Choose a new output path")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU")
    start = time.perf_counter()
    ids = {
        "base": "base",
        "round1": adapter_id(args.first),
        "round2": adapter_id(args.second),
    }
    splits = ("train", "multi_train", "validation", "multi_validation")
    groups = [load_rows(args.data / (name + ".jsonl")) for name in splits]
    check_splits(groups)
    output = {
        "source": ids,
        "l2": L2,
        "splits": {name: digest_file(args.data / (name + ".jsonl")) for name in splits},
        "models": {},
    }
    models = output["models"]
    base = json.loads((args.cache / "base/scorer.json").read_text())["base"]
    output["scorers"] = {}
    for variant, digest in ids.items():
        scorer = json.loads((args.cache / variant / "scorer.json").read_text())
        adapter = {"base": None, "round1": args.first, "round2": args.second}[variant]
        if scorer != signature(base, adapter):
            raise ValueError(f"Scorer configuration changed for {variant}")
        output["scorers"][variant] = scorer
        train, extra, val, more_val = [
            dataset(args.data, args.cache / variant, split, digest) for split in splits
        ]
        training = train + extra
        validation = val + more_val
        modes = [(variant, "lm")]
        if variant == "round2":
            modes += [("bm25", "bm25"), ("fusion", "fusion")]
        for name, mode in modes:
            single = {"mode": mode}
            learned = fit_models(training, mode, args.device)
            if mode == "fusion":
                single["ranker"] = learned["ranker"]
            for suffix, model in [("_threshold", single), ("", learned)]:
                key = name + suffix
                model["source"] = variant if mode != "bm25" else None
                models[key] = calibrated(model, validation)
                print(key, models[key]["validation"], flush=True)
            if mode == "fusion":
                compact = fit_models(training, "fusion", args.device, compact=True)
                compact["source"] = "round2"
                models["fusion_compact"] = calibrated(compact, validation)
    output["selected"] = max(
        ("fusion", "fusion_compact"),
        key=lambda key: models[key]["validation"]["utility"],
    )
    print(
        "Compact",
        models["fusion_compact"]["validation"],
        "selected",
        output["selected"],
    )
    output["device"] = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    output["elapsed_s"] = time.perf_counter() - start
    if not math.isfinite(output["elapsed_s"]):
        raise ValueError("Invalid elapsed time")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "cache", "first", "second", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    train(parser.parse_args())
