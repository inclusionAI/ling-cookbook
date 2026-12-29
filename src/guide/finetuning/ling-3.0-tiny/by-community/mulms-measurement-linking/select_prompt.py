"""Compare the two input formats using exactly the same validation selection subset."""

import argparse
from pathlib import Path

from corpus import VALUE, read, save
from experiment import register


def choose(plain, context):
    summary = {}
    basic = None
    for label, d in [("plain", Path(plain)), ("context", Path(context))]:
        lock = read(d / "frozen.json")
        if register(d) != lock:
            raise ValueError("Unfrozen adapter")
        cfg = read(d / "tuned/config.json")
        if cfg.get("prompt_mode", "plain") != label:
            raise ValueError("Incorrect mode or order")
        check = {
            name: cfg[name]
            for name in [
                "seed",
                "selected",
                "batch",
                "rank",
                "lr",
                "epochs",
                "dropout",
                "training_gold_sha",
                "selection_n",
                "target",
            ]
        }
        if basic is not None and check != basic:
            raise ValueError("Not comparing like for like")
        basic = check
        entry = {}
        for tag in (
            "base",
            "calibrated",
            "dense_control",
            "tuned",
            "random_drop",
            "no_competitors",
        ):
            m = read(d / ("validation_" + tag + ".json"))
            entry[tag] = dict(
                full_micro=m["metrics"]["all"],
                pv_f1=m["metrics"][VALUE]["f1"],
                exact_owner=m["ambiguous_owner_exact"],
                competitor_fp=m["competing_owner_fp"],
                dev_micro=m["selection"],
            )
        if entry["tuned"]["dev_micro"]["f1"] != lock["tuned"]["selection"]["f1"]:
            raise ValueError("Selection differs from the recorded validation results")
        summary[label] = dict(
            metrics=entry,
            locked_adapter=lock["tuned"]["adapter_sha"],
            prompt_sha=cfg["train_prompt"],
        )
    selected = max(summary, key=lambda key: summary[key]["metrics"]["tuned"]["dev_micro"]["f1"])
    return dict(
        criteria="Maximum overlap-filtered validation micro F1 for full training; plain wins ties",
        selected=selected,
        common=basic,
        runs=summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plain", required=True)
    p.add_argument("--context", required=True)
    p.add_argument("--out", default="validation_modes.json")
    a = p.parse_args()
    report = choose(a.plain, a.context)
    print(report["selected"])
    save(a.out, report)
