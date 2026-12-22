"""Train, validate or evaluate all configurations in separate GPU processes."""

import argparse
import subprocess
import sys
from pathlib import Path

from observe import P
from policy import SEEDS, runs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--model", default=P["router"])
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Optional single-seed shard")
    args = parser.parse_args()
    if args.stage == "fit" and Path("results/selection.json").exists():
        parser.error("Use a fresh run directory for fitting after selection")
    for recipe, seed, name in runs():
        if args.seed is not None and args.seed != seed:
            continue
        flags = ["--model", args.model, "--recipe", recipe, "--seed", str(seed)]
        print(args.stage, name, flush=True)
        if args.stage == "fit":
            subprocess.run([sys.executable, "-u", "train.py", *flags], check=True)
        split = "val" if args.stage == "fit" else "test"
        subprocess.run([sys.executable, "-u", "predict.py", "--split", split, *flags], check=True)
