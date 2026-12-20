"""Fetch the cookbook's verified BF16 checkpoint from ModelScope."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MANIFEST = (
    Path(__file__).resolve().parent.parent
    / "traceable-dialogue-memory"
    / "model-files.json"
)


def sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def download(directory, name, expected):
    if Path(name).name != name:
        raise ValueError(f"Invalid filename in manifest: {name}")
    dest = directory / name
    if dest.exists():
        with dest.open("rb") as stream:
            if sha256(stream) == expected:
                return
        raise ValueError(f"Checksum mismatch for {dest}. Use a fresh directory.")
    url = (
        "https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny/resolve/master/"
        + name
    )
    with NamedTemporaryFile(dir=directory, delete=False) as output:
        temp = Path(output.name)
        try:
            with urlopen(url, timeout=90) as response:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    output.write(chunk)
            output.flush()
            with temp.open("rb") as stream:
                if sha256(stream) != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    args.model.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(download, args.model, name, meta["sha256"])
            for name, meta in files.items()
        ]
        for future in futures:
            future.result()
    print(f"Verified {len(files)} files in {args.model}")


if __name__ == "__main__":
    main()
