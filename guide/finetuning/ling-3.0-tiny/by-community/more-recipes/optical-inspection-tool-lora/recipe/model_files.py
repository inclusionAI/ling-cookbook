"""Verify pinned Hugging Face file identities before importing any model code."""

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
REPO = "inclusionAI/Ling-3.0-tiny"
FILES = json.loads((Path(__file__).resolve().parents[1] / "configs/hf_files.json").read_bytes())


def verify(root):
    for name, meta in FILES.items():
        f = root / name
        if not f.is_file() or f.stat().st_size != meta["size"]:
            raise ValueError(f"missing or incomplete {name}")
        if meta["sha"]:
            with f.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = meta["sha"]
        else:
            # Non-LFS entries use the Git blob identifier.
            data = f.read_bytes()
            actual = hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()
            expected = meta["oid"]
        if actual != expected:
            raise ValueError("revision mismatch: " + name)
    print("Verified", len(FILES), "files", REVISION, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot_download(REPO, revision=REVISION, allow_patterns=list(FILES), local_dir=args.path)
    verify(args.path)
