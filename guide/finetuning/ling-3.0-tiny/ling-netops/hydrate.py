"""Verify the local dataset and adapter. Download the pinned public release only when requested."""

import argparse
import hashlib
import json
import os
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent


def checksum(b):
    return hashlib.sha256(b).hexdigest()


def download_bytes(record):
    """A broken connection can return fewer bytes without raising an exception."""
    expected = record["bytes"]
    for attempt in range(3):
        try:
            with urlopen(record["url"], timeout=90) as source:
                data = source.read(expected + 1)
            if len(data) < expected:
                raise ConnectionError(f"Received {len(data)} of {expected} bytes")
            return data
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
            if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            sleep(2**attempt)


def fetch(archive, record):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ling-", dir=archive.parent) as tmp:
        local = Path(tmp) / archive.name
        data = download_bytes(record)
        if len(data) != record["bytes"] or checksum(data) != record["sha256"]:
            raise ValueError("Release fingerprint differs " + archive.name)
        local.write_bytes(data)
        if not archive.exists():
            local.rename(archive)


def install(directory, download=False):
    items = json.loads((BASE / "assets.json").read_bytes())
    completed = 0
    for filename, record in items.items():
        todo = []
        for name, digest in record["files"].items():
            dest = (BASE / name).resolve()
            if not dest.is_relative_to(BASE) or not name.startswith("rx/"):
                raise ValueError(name)
            if dest.exists():
                if checksum(dest.read_bytes()) != digest:
                    raise ValueError("Existing file differs " + name)
            else:
                todo.append((name, dest, digest))
        if not todo:
            continue
        archive = Path(directory) / filename
        tree = archive.with_suffix("")
        reader = None
        if download and not archive.exists() and not tree.exists():
            fetch(archive, record)
        if archive.is_file():
            if checksum(archive.read_bytes()) != record["sha256"]:
                raise ValueError("Archive fingerprint differs " + filename)
            reader = ZipFile(archive)
        elif not tree.is_dir():
            raise FileNotFoundError(
                f"Place {filename} or its unpacked directory {tree.name} in {directory}. "
                "Alternatively run python hydrate.py --download."
            )
        try:
            for name, dest, digest in todo:
                key = record["source_prefix"] + name.removeprefix(record["target_prefix"])
                if reader:
                    b = reader.read(key)
                else:
                    path = (tree / key).resolve()
                    if not path.is_relative_to(tree.resolve()):
                        raise ValueError("Unexpected asset path " + key)
                    b = path.read_bytes()
                if checksum(b) != digest:
                    raise ValueError("Unexpected file " + name)
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open("xb") as f:
                    f.write(b)
                completed += 1
        finally:
            if reader is not None:
                reader.close()
    return completed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, nargs="?", default=Path(os.environ.get("LING_OPTICAL_ASSETS", BASE))
    )
    p.add_argument("--download", action="store_true", help="Fetch missing public ZIPs and check SHA-256")
    args = p.parse_args()
    print("New files", install(args.directory, download=args.download))
