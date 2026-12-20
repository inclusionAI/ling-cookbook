"""Post-hoc control: refit exactly the same fusion pipeline for every frozen LM."""

import argparse
import json
from pathlib import Path

from evaluate_fusion import report
from fusion import decide, propose
from replay_scores import RESULTS, SOURCES, load_samples
from train_fusion import calibrated, fit_models


def measure(samples, model):
    rows = [r for r, _ in samples]
    return {
        "rank": report(rows, [propose(r, v, model).label for r, v in samples]),
        "gate": report(rows, [decide(r, v, model) for r, v in samples]),
    }


def compare(groups, device):
    tests = ("test", "fresh", "holdout", "blind")
    output = {}
    for source in SOURCES:
        training = groups["train"][source] + groups["multi_train"][source]
        validation = groups["validation"][source] + groups["multi_validation"][source]
        # Keep the full gate, folds, regularization, caps and optimizer fixed.
        model = calibrated(fit_models(training, "fusion", device), validation)
        splits = {k: measure(groups[k][source], model) for k in tests}
        splits["all"] = measure(
            [item for k in tests for item in groups[k][source]], model
        )
        output[source] = {"model": model, "splits": splits}
    return output


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        parser.error("Expose one GPU")
    torch.set_num_threads(1)
    results = compare(load_samples(args.input), args.device)
    reported = json.loads((RESULTS / "results.json").read_text())["splits"]
    matched = json.loads((RESULTS / "matched.json").read_text())
    for source, run in results.items():
        for split, metrics in run["splits"].items():
            rank, gate = metrics["rank"], metrics["gate"]
            print(
                source,
                split,
                "rank",
                rank["hit_correct"],
                "/",
                rank["hit_n"],
                "with gate",
                gate["correct"],
                "/",
                gate["n"],
            )
            if source == "round2" and (
                rank != reported[split]["fusion_rank"]
                or gate != reported[split]["fusion"]
            ):
                raise ValueError(
                    f"Refit differs from the reference decisions on {split}"
                )
            if metrics != matched[source]["splits"][split]:
                raise ValueError(f"Refit changed {source} metrics on {split}")
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
