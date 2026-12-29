"""Fetch the pinned Ling files, checking all SHA-256 digests. No tokens or custom code needed."""

import argparse
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from corpus import read, sha
from ling import REVISION, verify


def fetch(root, hosts, name, spec):
    if Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError(name)
    file = root / name

    def ok(f):
        return f.is_file() and f.stat().st_size == spec["bytes"] and sha(f) == spec["sha256"]

    if ok(file):
        return
    if file.exists():
        raise FileExistsError(f"{file} exists with the wrong digest, choose a new folder")
    part = root / (name + ".partial")
    for attempt in range(6):
        try:
            if ok(part):
                os.replace(part, file)
                return
            start = (
                part.stat().st_size if part.exists() and part.stat().st_size < spec["bytes"] else 0
            )
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            req = urllib.request.Request(hosts[attempt % len(hosts)] + name, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status == 200:
                    start = 0
                elif response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-"):
                    raise ValueError("Unexpected response to Range")
                with part.open("ab" if start else "wb") as out:
                    while block := response.read(2**20):
                        if out.tell() + len(block) > spec["bytes"]:
                            raise ValueError("File too large")
                        out.write(block)
            if not ok(part):
                raise ValueError("Digest mismatch")
            os.replace(part, file)
            print(name, "verified", flush=True)
            return
        except (OSError, ValueError) as exc:
            if attempt == 5:
                raise
            print(name, "retry", attempt + 1, type(exc).__name__, flush=True)
            time.sleep(2 + attempt)
    raise RuntimeError(name)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="Ling-3.0-tiny")
    a.add_argument("--verify-only", action="store_true", help="Do not use the network")
    a.add_argument(
        "--allow-mirror", action="store_true", help="Allow byte-identical files from ModelScope"
    )
    a.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    args = a.parse_args()
    root = Path(args.model)
    manifest = read(Path(__file__).with_name("model_files.json"))
    if not args.verify_only:
        root.mkdir(parents=True, exist_ok=True)
        hosts = [f"https://huggingface.co/inclusionAI/Ling-3.0-tiny/resolve/{REVISION}/"]
        if args.allow_mirror:
            hosts.append("https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny/resolve/master/")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(lambda name: fetch(root, hosts, name, manifest[name]), manifest))
    verify(root, full=True)
    print("SHA-256 OK", len(manifest), "files", sum(d["bytes"] for d in manifest.values()), "bytes")


if __name__ == "__main__":
    main()
