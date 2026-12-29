#!/usr/bin/env python3
"""Download SHA-256-verified MemoryCritic splits and published QLoRA evaluation bundle."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_REPO_REV = "c0b5c6a6a7e0a580b91d8cbf019e7a6ae4145fb6"
MODEL_REPO_REV = "61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7"

SPLITS = {
    "train.jsonl": (
        f"https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1/resolve/{DATA_REPO_REV}/data/train.jsonl",
        "3c80b70f9004067ffc360faef229c7746038a6910716446688446b11438012f8",
    ),
    "validation.jsonl": (
        f"https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1/resolve/{DATA_REPO_REV}/data/validation.jsonl",
        "6d56caaf5a0abf9da4fd4cc12e0e596dd20d76e1294cde068fe3e82e462b301a",
    ),
}
TEST_URL = f"https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1/resolve/{DATA_REPO_REV}/data/test.jsonl"
EVAL_BUNDLE_URL = (
    f"https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/{MODEL_REPO_REV}/memorycritic-eval-v1.zip"
)
EVAL_BUNDLE_SHA = "b9c3a107c1b247ee037dd04450b63f94bc80760555ea89800ebcd2b9f21ec32e"


def download_bytes(url: str, expected_sha: str | None = None) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:
        blob = resp.read()
    digest = hashlib.sha256(blob).hexdigest()
    if expected_sha and digest != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha}, got {digest}")
    return blob


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch MemoryCritic splits and published QLoRA adapter.")
    parser.add_argument("--out-data", type=Path, default=ROOT / "data" / "critic")
    parser.add_argument("--out-adapter", type=Path, default=ROOT / "published_adapter")
    parser.add_argument("--skip-adapter", action="store_true", help="Fetch dataset splits only")
    args = parser.parse_args()

    args.out_data.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SPLITS.items():
        blob = download_bytes(url, sha)
        (args.out_data / name).write_bytes(blob)
        print(f"Verified {name} ({len(blob):,} bytes)")

    test_blob = download_bytes(TEST_URL)
    (args.out_data / "test.jsonl").write_bytes(test_blob)
    print(f"Downloaded test.jsonl ({len(test_blob):,} bytes)")

    if not args.skip_adapter:
        bundle_blob = download_bytes(EVAL_BUNDLE_URL, EVAL_BUNDLE_SHA)
        args.out_adapter.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(Path(args.out_adapter) / "bundle.zip" if False else __import__("io").BytesIO(bundle_blob)) as zf:
            for fname in ("adapter_config.json", "adapter_model.safetensors"):
                (args.out_adapter / fname).write_bytes(zf.read("adapter/" + fname))
        print(f"Extracted verified published adapter to {args.out_adapter}")


if __name__ == "__main__":
    main()
