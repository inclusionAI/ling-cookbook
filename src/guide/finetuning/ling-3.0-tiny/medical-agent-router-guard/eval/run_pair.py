"""Compare base and merged adapters on the same challenge manifest, one process per model."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import verify


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/v1"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/challenge"))
    ap.add_argument("--model-id", help="Optional local copy of the pinned base model")
    ap.add_argument("--v2-adapter", type=Path, help="Optional additional PEFT directory")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=4)
    args = ap.parse_args()
    script = Path(__file__).with_name("eval_router_guard.py").resolve()
    manifest = args.root / "data/challenge_84.jsonl"
    if not manifest.is_file():
        ap.error("Run prepare.py --adapter first")
    models = {"base": None, "v1": args.root / "adapter"}
    if args.v2_adapter:
        models["v2"] = args.v2_adapter
    for adapter in models.values():
        if adapter and not all((adapter / f).is_file() for f in ("adapter_config.json", "adapter_model.safetensors")):
            ap.error(f"Incomplete PEFT adapter at {adapter}")
    verify(manifest.name, manifest.read_bytes())
    for file in ("adapter_model.safetensors", "adapter_config.json"):
        verify(file, (models["v1"] / file).read_bytes())
    if args.v2_adapter and (args.v2_adapter / "adapter_model.safetensors").read_bytes() == (
            args.root / "adapter/adapter_model.safetensors").read_bytes():
        ap.error("The two adapter files are identical")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        ap.error("Choose a new --out-dir to preserve prior runs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = [sys.executable, str(script)]
    common = ["--test-file", str(manifest), "--repeats", str(args.repeats), "--warmup", str(args.warmup)]
    if args.model_id:
        common += ["--model-id", args.model_id]
    for name, adapter in models.items():
        path = args.out_dir / f"{name}.json"
        extra = ["--adapter-dir", str(adapter)] if adapter else []
        subprocess.run(start + common + extra + ["--out", str(path)], check=True)
        if adapter:
            subprocess.run(start + ["--compare", str(args.out_dir / "base.json"), str(path),
                                    "--out", str(args.out_dir / f"base_vs_{name}.json")], check=True)


if __name__ == "__main__":
    main()
