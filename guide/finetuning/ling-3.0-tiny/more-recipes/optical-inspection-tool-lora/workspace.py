"""Copy only public training and observation files into a fresh run, or score finished outputs locally."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMON = ("configs/hf_files.json", "hf_inference.py", "pair_score.py", "requirements-gpu.txt", "run.sh")
INPUTS = ("rx/data/sft.jsonl", "rx/data/views.jsonl", "rx/config.json")


def files(sub, pattern="*"):
    return [p.relative_to(ROOT).as_posix() for p in (ROOT / sub).glob(pattern) if p.is_file()]


def copy(src, dst, items):
    for name in sorted(set(items)):
        target = dst / name
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src / name, target)


def stage_training(dst, development=None, seed=None):
    variant = development
    names = [*COMMON, *INPUTS, *files("recipe", "*.py"), *files("rx", "*.py")]
    if variant:
        names = [name for name in names if not str(name).startswith("rx/data/")]
    copy(ROOT, dst, names)
    cfg = dst / "rx/config.json"
    config = json.loads(cfg.read_bytes())
    if variant:
        from rx.augment import dataset, presentations
        from rx.positions import DEV_SERIES
        from rx.positions import development as split
        from rx.tools import hashfile, store

        method = "orders" if variant in ("weighted", "turn") else variant
        train = dataset(ROOT / "rx", method, DEV_SERIES)
        views = list(presentations(split()[1]))
        store(dst / "rx/data/sft.jsonl", train)
        store(dst / "rx/data/views.jsonl", views)
        config.update(
            strategy=method,
            branch_weight=12 if variant == "weighted" else 1,
            turn_mix=0.5 if variant == "turn" else 0,
            train_sha=hashfile(dst / "rx/data/sft.jsonl"),
            eval_sha=hashfile(dst / "rx/data/views.jsonl"),
            eval_count=len(views),
        )
    if seed is not None:
        config["seed"] = seed
    cfg.write_bytes((json.dumps(config, indent=2) + "\n").encode())
    (dst / "rx/results").mkdir(parents=True, exist_ok=True)


def stage_scores(run, dst):
    """Combine finished predictions with the instrument settings in a new local workspace."""
    import subprocess
    import sys

    run_config = (run / "rx/config.json").read_bytes()
    flags = json.loads(run_config)
    stage_training(dst, seed=flags["seed"])
    if (dst / "rx/config.json").read_bytes() != run_config:
        raise ValueError("Use the matching recipe and a full run, not a development run")
    copy(
        ROOT,
        dst,
        files("rx/audit", "*.jsonl")
        + [
            "rx/data/train.jsonl",
            "rx/data/train_views.jsonl",
            "rx/data/windows.jsonl",
            "rx/audit/input.json",
            "rx/audit/measurements.csv",
            "rx/audit/sources.csv",
            "rx/audit/source-check.json",
        ],
    )

    def take(sub):
        return [
            p.relative_to(run).as_posix()
            for p in (run / sub).rglob("*")
            if p.is_file() and p.suffix in (".json", ".jsonl", ".safetensors")
        ]

    copy(run, dst, take("rx/results"))

    subprocess.run([sys.executable, "-B", "-S", "-m", "rx.score"], cwd=dst, check=True)


def build(dst, run=None, development=None, seed=None):
    """Publish only a complete workspace. Failed copies or scoring leave a reusable destination."""
    dst = dst.absolute()
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    missing = [name for name in (*COMMON, *INPUTS) if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Run python hydrate.py --download first. Missing " + ", ".join(missing))
    dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".ling-", dir=dst.parent) as tmp:
        stage = Path(tmp) / "run"
        if run is None:
            stage_training(stage, development, seed)
        else:
            stage_scores(run, stage)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        stage.rename(dst)
    print("Training only, no operation tables" if run is None else "Scored locally", dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path, help="A new directory that does not yet exist")
    mode = p.add_mutually_exclusive_group()
    p.add_argument("--seed", type=int, help="Override the training seed in this new workspace")
    mode.add_argument(
        "--development",
        choices=("original", "repeat", "orders", "weighted", "turn", "fixed", "windows"),
    )
    mode.add_argument(
        "--score-from",
        type=Path,
        help="Score a previously completed fresh run, after copying it back locally",
    )
    args = p.parse_args()
    if args.score_from and args.seed is not None:
        p.error("The seed is recorded in the completed run")
    build(
        args.destination,
        args.score_from,
        args.development,
        args.seed,
    )
