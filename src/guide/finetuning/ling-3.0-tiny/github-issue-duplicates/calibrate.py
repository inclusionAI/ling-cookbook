"""Fit a rejection threshold on validation only, before reading test scores."""

import math

from metrics import SLOTS, summarize


def confidence(values, method="relative"):
    """Score the winner on its own or against abstention and its rivals."""
    if method not in ("relative", "absolute"):
        raise ValueError("Unknown confidence method")
    if len(values) != len(SLOTS) or not all(map(math.isfinite, values)):
        raise ValueError("Expected five finite scores")
    if values.count(max(values)) != 1:
        return "N", -math.inf
    best = values.index(max(values))
    winner = SLOTS[best]
    if method == "absolute":
        return winner, values[best]
    others = [0.0] + [x for i, x in enumerate(values) if i != best]
    pivot = max(others)
    log_total = pivot + math.log(math.fsum(math.exp(x - pivot) for x in others))
    return winner, values[best] - log_total


def choose(values, threshold, method="relative"):
    if not math.isfinite(threshold):
        raise ValueError("A finite threshold is required")
    label, score = confidence(values, method)
    return label if score > threshold else "N"


def calibration(rows, values, controls, method="relative", steps_per_unit=2):
    """Give half the weight to selecting originals, half to the two absence tests."""
    if not rows or len(rows) != len(values) or not controls:
        raise ValueError(
            "Expected aligned validation data and non-empty removal controls"
        )
    natural = [confidence(v, method) for v in values]
    removed = [confidence(v, method) for v in controls]
    if not any(r["label"] == "N" for r in rows) or not any(
        r["label"] != "N" for r in rows
    ):
        raise ValueError("Need both covered and missing validation queries")

    # Include an all-abstain operating point even for extreme logits.
    limit = 12 * steps_per_unit
    thresholds = [i / steps_per_unit for i in range(-limit, limit + 1)]
    thresholds.append(max([12.0] + [s for _, s in natural + removed]))
    best_key = None
    for t in thresholds:
        predictions = [name if score > t else "N" for name, score in natural]
        stats = summarize(rows, predictions)
        fpr = stats["false_selection_rate"]
        removal_fpr = sum(score > t for _, score in removed) / len(removed)
        if max(fpr, removal_fpr) > 0.125:
            continue
        utility = 0.5 * stats["selection_accuracy"] + 0.25 * (2 - fpr - removal_fpr)
        key = (round(utility, 12), -max(fpr, removal_fpr), -abs(t), t)
        if best_key is None or key > best_key:
            best_key = key
            best = {
                "threshold": t,
                "utility": utility,
                "validation": stats,
                "removed_n": len(removed),
                "removed_false_rate": removal_fpr,
            }
    return best


def refine(rows, values, controls):
    """Resolve a coarse cutoff using validation only. Keep the original on ties."""
    coarse = calibration(rows, values, controls)
    options = [dict(coarse, method="relative", step=0.5)]
    for method in ("relative", "absolute"):
        fit = calibration(rows, values, controls, method=method, steps_per_unit=20)
        options.append(dict(fit, method=method, step=0.05))
    selected = max(options, key=lambda fit: round(fit["utility"], 12))
    return selected, options
