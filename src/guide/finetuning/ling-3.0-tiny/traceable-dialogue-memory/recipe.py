"""Verify recipe inputs, fetch the official model or release assets, launch training, or rescore traces."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate import metrics, compare

ROOT = Path(__file__).resolve().parent
MODEL_FILES = ROOT / "model-files.json"
CONFIG = ROOT / "training-config.json"

DEFAULT_HF_ADAPTER_REPO = "CullenYap/traceable-dialogue-memory-adapter"
DEFAULT_HF_ADAPTER_REV = "3628713e77824ae888373530de90993b405a12d1"
DEFAULT_HF_DATASET_REPO = "CullenYap/traceable-dialogue-memory-zh"
DEFAULT_HF_DATASET_REV = "bd753aeac40459cd2c77b0eeb1b2cb8efca2ac02"

DEFAULT_MS_ADAPTER_REPO = "QuantumCloud/traceable-dialogue-memory-adapter"
DEFAULT_MS_DATASET_REPO = "QuantumCloud/traceable-dialogue-memory-zh"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def verify_assets(path, config):
    manifest = path / "data/manifest.json"
    verify(manifest, config["data_manifest_sha256"])
    for name, checksum in read(manifest)["data_sha256"].items():
        verify(path / "data" / name, checksum)
    verify(path / "adapter/adapter_model.safetensors", config["adapter_sha256"])
    cfg = read(path / "adapter/adapter_config.json")
    if cfg["base_model_name_or_path"] != config["base_model"]:
        raise ValueError("adapter base model does not match the recipe")


def check_model(path, manifest):
    for name, record in manifest["files"].items():
        verify(path / name, record["sha256"])


def fetch_assets(assets, source, adapter_repo, adapter_revision, dataset_repo, dataset_revision):
    adapter_patterns = ["adapter_config.json", "adapter_model.safetensors"]
    dataset_patterns = [
        "data/*.jsonl",
        "data/manifest.json",
        "predictions/test-base.jsonl",
        "predictions/test-adapter.jsonl",
        "predictions/replay-progress.json",
    ]
    if source == "modelscope":
        from modelscope import snapshot_download as ms_model_download
        from modelscope.hub.snapshot_download import dataset_snapshot_download as ms_dataset_download

        adapter_repo = adapter_repo or DEFAULT_MS_ADAPTER_REPO
        dataset_repo = dataset_repo or DEFAULT_MS_DATASET_REPO
        ms_model_download(
            adapter_repo,
            revision=adapter_revision,
            local_dir=str(assets / "adapter"),
            allow_patterns=adapter_patterns,
        )
        ms_dataset_download(
            dataset_repo,
            revision=dataset_revision,
            local_dir=str(assets),
            allow_patterns=dataset_patterns,
        )
    else:
        from huggingface_hub import snapshot_download as hf_snapshot_download

        if adapter_repo is None:
            adapter_repo = DEFAULT_HF_ADAPTER_REPO
            adapter_revision = adapter_revision or DEFAULT_HF_ADAPTER_REV
        if dataset_repo is None:
            dataset_repo = DEFAULT_HF_DATASET_REPO
            dataset_revision = dataset_revision or DEFAULT_HF_DATASET_REV
        hf_snapshot_download(
            adapter_repo,
            revision=adapter_revision,
            local_dir=assets / "adapter",
            allow_patterns=adapter_patterns,
        )
        hf_snapshot_download(
            dataset_repo,
            repo_type="dataset",
            revision=dataset_revision,
            local_dir=assets,
            allow_patterns=dataset_patterns,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("verify-assets", "train", "score"):
        p = actions.add_parser(action)
        p.add_argument("--assets", type=Path, required=True)
        if action == "train":
            p.add_argument("--output", type=Path, required=True)
    for action in ("fetch-model", "verify-model"):
        p = actions.add_parser(action)
        p.add_argument("--model-dir", type=Path, default=ROOT / "models/Ling-3.0-tiny")
    p = actions.add_parser("fetch-assets")
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")
    p.add_argument("--adapter-repo")
    p.add_argument("--adapter-revision")
    p.add_argument("--dataset-repo")
    p.add_argument("--dataset-revision")
    args = parser.parse_args()
    config = read(CONFIG)
    if args.action in {"fetch-model", "verify-model"}:
        model = read(MODEL_FILES)
        if args.action == "fetch-model":
            from modelscope import snapshot_download
            snapshot_download(model["model"], revision=model["revision"],
                              local_dir=str(args.model_dir),
                              ignore_file_pattern=[r".*\.bin$", r".*\.gguf$", r".*\.pt$"])
        check_model(args.model_dir, model)
        print("Official model files match the reference snapshot.")
        return
    assets = args.assets.resolve()
    if args.action == "fetch-assets":
        fetch_assets(
            assets,
            args.source,
            args.adapter_repo,
            args.adapter_revision,
            args.dataset_repo,
            args.dataset_revision,
        )
    verify_assets(assets, config)
    if args.action in {"verify-assets", "fetch-assets"}:
        print("Release assets match the reference dataset and adapter hashes.")
    elif args.action == "score":
        test = assets / "data/test.jsonl"
        root = assets / "predictions"
        print(json.dumps(compare(metrics(test, root / "test-base.jsonl"),
                                 metrics(test, root / "test-adapter.jsonl")),
                         ensure_ascii=False, indent=2))
    else:
        # The entry point checks this digest and all files before starting SFT.
        marker = ROOT / "runs/data-approved.sha256"
        marker.parent.mkdir(exist_ok=True)
        marker.write_text(config["data_manifest_sha256"] + "\n", encoding="utf-8")
        raise SystemExit(subprocess.call(
            ["bash", "gpu.sh", sys.executable, "train.py", "--data-dir", str(assets / "data"),
             "--output", str(args.output.resolve()), "--precision", config["precision"],
             "--rank", str(config["rank"]), "--max-length", str(config["max_length"])],
            cwd=ROOT))


if __name__ == "__main__":
    main()
