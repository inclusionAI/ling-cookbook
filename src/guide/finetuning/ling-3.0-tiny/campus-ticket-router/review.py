"""Check the packaged evidence without importing MLX. Run from the recipe directory."""

import argparse
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from build_data import build
from report import LETTERS, compare, load_pairs, read_index, summary_for


def read(path):
    return Path(path).read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(data, expected, name):
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return data


def install_bundle(path, target, manifest):
    """Verify before writing. Never extract user-provided paths or replace an adapter."""
    checked = checked_bytes(read(path), manifest["sha256"], path)
    with ZipFile(BytesIO(checked)) as archive:
        files = {}
        for key, expected in manifest["files"].items():
            if key.startswith(("data/", "adapters/")):
                files[key] = checked_bytes(archive.read(key), expected, key)
    target.mkdir(parents=True, exist_ok=False)
    for name in ("adapter_config.json", "adapters.safetensors"):
        (target / name).write_bytes(files["adapters/" + name])
    print("Verified package, installed adapter in", target)


def contrast_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["pair"]].append(row)
    seen = sorted(tuple(sorted(r["label"] for r in pair)) for pair in groups.values())
    if seen != list(combinations(LETTERS, 2)):
        raise ValueError("Expected one pair for each of the 15 unordered label combinations")
    summary = {"pairs": len(groups)}
    for mode, values in compare(rows).items():
        if mode not in ("base", "tuned"):
            continue
        summary[mode] = {
            "correct": values["correct"],
            "accuracy": values["accuracy"],
            "both_correct": sum(
                all(r[mode] == r["label"] for r in pair) for pair in groups.values()
            ),
            "same_choice": sum(pair[0][mode] == pair[1][mode] for pair in groups.values()),
        }
    return summary


def check_training(record, config):
    if record["config"] != config:
        raise ValueError("Training record and config.json differ")
    expected = [
        (c["name"], e) for c in config["candidates"] for e in range(1, config["epochs"] + 1)
    ]
    if [(r["name"], r["epoch"]) for r in record["epochs"]] != expected:
        raise ValueError("Incomplete training history")
    best = max(record["epochs"], key=lambda r: (r["valid"]["macro_f1"], -r["valid"]["loss"]))
    if best != record["selected"]:
        raise ValueError("Checkpoint does not follow validation macro F1 and loss")
    return best


def verify_records():
    for name, expected in build().items():
        actual = list(read_index(Path(f"data/{name}.jsonl")).values())
        if actual != expected:
            raise ValueError(f"Cannot reproduce {name} from build_data.py")
    best = check_training(
        json.loads(read("results/training.json")), json.loads(read("config.json"))
    )
    print("Selected on validation:", best["name"], "epoch", best["epoch"])


def score(folder):
    primary = load_pairs(Path("data/test.jsonl"), folder / "predictions.jsonl")
    pairs = load_pairs(
        Path("data/contrast.jsonl"), folder / "contrast_predictions.jsonl", contrast=True
    )
    summary = summary_for(primary)
    extra = contrast_summary(pairs)
    for mode in ("base", "tuned"):
        m, e = summary[mode], extra[mode]
        print(
            f"{mode}: {m['correct']}/{m['n']} ({m['accuracy']:.2%}), macro F1 {m['macro_f1']:.4f}"
            f" | separate contrast set {e['correct']}/{len(pairs)}, both right {e['both_correct']}/{extra['pairs']}"
        )
    return summary, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, help="Optional local release ZIP to verify and install"
    )
    parser.add_argument("--install-to", type=Path, help="New directory for the verified adapter")
    parser.add_argument(
        "--replay", type=Path, help="Compare a fresh evaluation with saved predictions"
    )
    parser.add_argument("--exact", action="store_true", help="Fail on any replay score difference")
    args = parser.parse_args()
    if args.exact and not args.replay:
        parser.error("--exact needs --replay")
    if bool(args.bundle) != bool(args.install_to):
        parser.error("Use --bundle and --install-to together")
    manifest = json.loads(read("release.json"))
    for path, expected in manifest["files"].items():
        if not path.startswith("adapters/"):
            checked_bytes(read(path), expected, path)
    verify_records()
    main_result, contrast = score(Path("results"))
    if main_result != json.loads(read("results/summary.json")):
        raise ValueError("Saved test metrics differ from the paired predictions")
    if contrast != json.loads(read("results/contrast_summary.json")):
        raise ValueError("Saved contrast metrics differ from the paired predictions")
    print("Saved data, checkpoint selection and both score reports verified.")
    repeats = json.loads(read("results/repeats.json"))
    if [r["run"] for r in repeats] != ["02", "03"]:
        raise ValueError("Missing independent repeats")
    for r in repeats:
        folder = Path("results/repeats") / r["run"]
        best = check_training(
            json.loads(read(folder / "training.json")), json.loads(read("config.json"))
        )
        print("Independent retraining", r["run"], best["name"], "epoch", best["epoch"])
        test, diagnostic = score(folder)
        if (
            r["epoch"] != best["epoch"]
            or r["selected"] != best["name"]
            or r["accuracy"] != test["tuned"]["accuracy"]
            or r["macro_f1"] != test["tuned"]["macro_f1"]
            or r["contrast_both"] != diagnostic["tuned"]["both_correct"]
        ):
            raise ValueError(f"Repeat {r['run']} differs from saved summary")
        for filename in ("predictions.jsonl", "contrast_predictions.jsonl"):
            base = read_index(Path("results") / filename)
            repeat = read_index(folder / filename)
            if any(v["base_scores"] != repeat[k]["base_scores"] for k, v in base.items()):
                raise ValueError(f"Base model predictions changed in {folder}")
    if args.replay:
        score(args.replay)
        for name in ("predictions.jsonl", "contrast_predictions.jsonl"):
            expected = read_index(Path("results") / name)
            actual = read_index(args.replay / name)
            for mode in ("base", "tuned"):
                same = sum(actual[i][mode] == expected[i][mode] for i in expected)
                diff = max(
                    abs(a - b)
                    for i in expected
                    for a, b in zip(expected[i][mode + "_scores"], actual[i][mode + "_scores"])
                )
                print(
                    f"{name} {mode}: {same}/{len(expected)} labels match, max logit delta {diff:g}"
                )
                if args.exact and diff:
                    raise ValueError(f"{name}: {mode} replay differs")
    if args.bundle:
        install_bundle(args.bundle, args.install_to, manifest)


if __name__ == "__main__":
    main()
