"""Check the exact local model snapshot without loading a GPU or executing model code."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    root = parser.parse_args().model
    files = json.loads(Path("model_sha256.json").read_text(encoding="utf-8"))
    for name, expected in files.items():
        with (root / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"SHA256 mismatch: {name}")
        print("OK", name)
    extra = {p.name for p in root.glob("model*.safetensors")} - files.keys()
    if extra:
        raise ValueError(f"Unexpected weight files: {extra}")


if __name__ == "__main__":
    main()
