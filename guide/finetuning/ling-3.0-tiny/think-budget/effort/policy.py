"""Shared decision rule used during validation, serving and CPU replay."""

import math
from statistics import mean

from observe import ARMS, P, digest, strategy

PRICES = (0.0, 0.01, 0.025, P["cost_per_100"], 0.1, 0.2, 0.4)
BUDGETS = (48, 64, 96, 128, 192, 256)
MODES = ("native", "extended")
RECIPES = ("head", "shared", "attention", "joint")
SEEDS = (P["seed"], P["seed"] + 1, P["seed"] + 2)


def runs():
    for recipe in RECIPES:
        for seed in SEEDS:
            yield recipe, seed, f"{recipe}-{seed}"


def utility(p, tokens, price):
    return p - price * tokens / 100


def choose(p, tokens, price=P["cost_per_100"], mode="native"):
    if not math.isfinite(price) or price < 0 or mode not in MODES:
        raise ValueError("Expected a finite nonnegative token price and a valid mode")
    if len(p) != len(tokens) or len(p) != len(ARMS):
        raise ValueError("Expected one prediction per strategy")
    for a, prob, count in zip(ARMS, p, tokens):
        if not (0 <= prob <= 1 and 0 <= count <= strategy(a)["max_tokens"]):
            raise ValueError("Invalid success probability or token estimate")
    n = len(ARMS) - int(mode == "native")
    return max(range(n), key=lambda j: (utility(p[j], tokens[j], price), -tokens[j], -j))


def decision(p, tokens, price=P["cost_per_100"], mode="native"):
    j = choose(p, tokens, price, mode)
    return dict(
        strategy=ARMS[j],
        mode=mode,
        cost_per_100=price,
        **strategy(ARMS[j]),
        estimates={
            a: {"success": prob, "tokens": t, "utility": utility(prob, t, price)}
            for a, prob, t in zip(ARMS, p, tokens)
        },
    )


def cost_profile(train):
    columns = [sorted(values) for values in zip(*(q["tokens"] for q in train), strict=True)]
    return {
        "weight": 0.75,
        "floor": [c[len(c) // 10] for c in columns],
        "center": [mean(c) for c in columns],
    }


def calibrate(tokens, profile):
    # Limit extreme underestimates when the policy selects the cheapest arm.
    w = profile["weight"]
    return [
        max(lo, w * t + (1 - w) * m)
        for t, lo, m in zip(tokens, profile["floor"], profile["center"], strict=True)
    ]


def fingerprints(folder):
    names = ["value.safetensors", "bundle.json", "cost_profile.json"]
    if (folder / "adapter_config.json").exists():
        names += ["adapter_model.safetensors", "adapter_config.json"]
    return {k: digest((folder / k).read_bytes()) for k in names}
