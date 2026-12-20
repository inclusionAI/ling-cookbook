"""Download and verify the text-free evaluation data and optional LoRA adapters."""

import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from download import sha256

URL = "https://github.com/neilmorse/ling-cookbook/releases/download/ling-issue-duplicates-v1/"
FILES = {
    "round1-adapter_config.json": "1bdb813e37b35fa134eed3aa431980d94d7c4008389903a010b5ed69fb82807c",
    "round1-adapter_model.safetensors": "d8acdb76faddacf2b5eddd87d843063c77aa573740a39c5985d7195043e0d861",
    "round2-adapter_config.json": "afaf883b7f935f7e1603b8ebcc449c10aa27c81aa2224f677aaba1dd0a90cc39",
    "round2-adapter_model.safetensors": "edb7d978c97cffb5d88d542126d1b54e3b62c36d551ab3e8c974049aba1c1e2b",
    "round2-decision.json": "1585316b589ae1446cb889a4e0161e567554c51751a50913a830209cddef1c64",
    "round2-threshold.json": "5a7d5c95c9cdc75de6047b6c0c39604631698dc3698b50f18d4c1eb8df95389c",
    "scores.jsonl.gz": "3bdcc68e4352a42ecfdf9512b63343e9b0809310f24e5a7722cffbf32522313b",
}


def fetch(root, name):
    expected = FILES[name]
    variant, _, filename = name.partition("-")
    path = root / variant / filename if filename else root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            if sha256(stream) != expected:
                raise ValueError(f"Refusing to replace a different file: {path}")
        return path
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with urlopen(URL + name, timeout=90) as response, tmp.open("wb") as out:
            copyfileobj(response, out)
        with tmp.open("rb") as stream:
            if sha256(stream) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--adapters", action="store_true", help="Also download both PEFT adapters"
    )
    args = parser.parse_args()
    for key in FILES:
        if args.adapters or key == "scores.jsonl.gz":
            print("Verified", fetch(args.output, key))
