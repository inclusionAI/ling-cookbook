"""Download a selected release asset, verify every SHA-256, and extract it to a new folder. Never executes it."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import tempfile
from http.client import IncompleteRead
from urllib.parse import urlsplit
from urllib.request import urlopen, Request
import zipfile

BASE = "https://github.com/cai-56/ling-cookbook/releases/download/"
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(test, detail):
    if not test:
        raise ValueError(detail)


def verified(path, info):
    return (
        path.is_file()
        and path.stat().st_size == info["bytes"]
        and digest(path) == info["sha256"]
    )


def fetch(info, folder, tag, offline):
    name = info["file"]
    require(re.fullmatch(r"ling-[a-z0-9.-]+", name), "Unexpected asset name")
    require(re.fullmatch(r"ling-issue11-[a-z0-9-]+", tag), "Unexpected release")
    target = folder / name
    if verified(target, info):
        return target
    if target.exists() or offline:
        raise ValueError(f"Missing or mismatched local archive {target}")
    url = BASE + tag + "/" + name
    tmp = folder / (name + ".partial")
    require(not tmp.is_symlink() and not target.is_symlink(), "Unexpected link")
    for attempt in range(4):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset and verified(tmp, info):
            break
        require(offset < info["bytes"], f"Wrong partial file. Check {tmp}")
        print(f"{name}: {offset:,} / {info['bytes']:,} bytes", flush=True)
        headers = {"User-Agent": "Ling-issue11-recipe", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                actual = urlsplit(response.geturl())
                require(
                    actual.scheme == "https"
                    and actual.hostname
                    in {
                        "github.com",
                        "release-assets.githubusercontent.com",
                        "objects.githubusercontent.com",
                        "github-releases.githubusercontent.com",
                    },
                    "Unexpected redirect",
                )
                if offset and response.status == 206:
                    prefix = "bytes " + str(offset) + "-"
                    require(
                        response.headers.get("Content-Range", "").startswith(prefix),
                        "Partial response position",
                    )
                else:
                    require(response.status == 200, "HTTP response")
                    offset = 0
                with tmp.open("ab" if offset else "wb") as f:
                    while buf := response.read(1024**2):
                        offset += len(buf)
                        require(offset <= info["bytes"], "Oversize response")
                        f.write(buf)
            if verified(tmp, info):
                break
        except (OSError, IncompleteRead) as exc:
            print("Transfer interrupted", type(exc).__name__, flush=True)
        if attempt < 3:
            time.sleep(2**attempt)
    require(
        verified(tmp, info),
        f"Download incomplete. Retry with the same cache or download {name} manually.",
    )
    tmp.rename(target)
    return target


def parts(entry, cache, tag, offline):
    joined = cache / entry["file"]
    require(
        re.fullmatch(r"ling-[a-z0-9.-]+\.zip", entry["file"])
        and joined.parent.resolve() == cache.resolve()
        and not joined.is_symlink(),
        "Unexpected archive name",
    )
    if verified(joined, entry):
        return joined
    ready = [fetch(x, cache, tag, offline) for x in entry["parts"]]
    if len(ready) == 1:
        archive = ready[0]
    else:
        archive = cache / entry["file"]
        require(
            archive.parent.resolve() == cache.resolve() and not archive.is_symlink(),
            "Unexpected joined name",
        )
        if not archive.exists():
            with tempfile.NamedTemporaryFile(
                dir=cache, prefix=archive.stem + "-", suffix=".joining", delete=False
            ) as writer:
                building = Path(writer.name)
                for path in ready:
                    with path.open("rb") as f:
                        shutil.copyfileobj(f, writer, 1024**2)
            require(verified(building, entry), "One of the split files has changed")
            building.rename(archive)
    require(verified(archive, entry), "Incorrect combined archive")
    return archive


def unpack(archives, dest):
    paths = set()
    build = dest.with_name(dest.name + ".unpacking")
    require(not dest.exists() and not build.exists(), "Choose a fresh output directory")
    planned = []
    for path in archives:
        with zipfile.ZipFile(path) as bundle:
            for file in bundle.infolist():
                parts = file.filename.split("/")
                require(
                    not file.is_dir()
                    and file.filename == file.orig_filename
                    and all(
                        re.fullmatch(r"[a-zA-Z0-9_.-]+", p)
                        and not p.endswith(".")
                        and not re.fullmatch(
                            r"(?i)(aux|con|prn|nul|com[1-9]|lpt[1-9])",
                            p.partition(".")[0],
                        )
                        for p in parts
                    ),
                    "Unexpected ZIP path",
                )
                require(file.filename.lower() not in paths, "Repeated file")
                paths.add(file.filename.lower())
                planned.append(file.file_size)
    size = sum(planned)
    require(0 < size < 4 * 1024**3, "Unexpected unpacked size")
    build.parent.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(build.parent).free > size + 1024**2, "Insufficient free space"
    )
    build.mkdir()
    for path in archives:
        with zipfile.ZipFile(path) as bundle:
            for member in bundle.infolist():
                out = build / member.filename
                out.parent.mkdir(exist_ok=True, parents=True)
                require(
                    build.resolve() in out.resolve().parents, "Outside output folder"
                )
                with bundle.open(member) as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
    build.rename(dest)
    print("Verified and extracted", len(paths), "files to", dest)


def inventory(spec, key):
    items = spec["bundles"][key]
    require(items and len(items) == len(set(items)), "Duplicate archive")
    archives = [spec["archives"][k] for k in items]
    size = sum(a["bytes"] for a in archives)
    cache = size + sum(a["bytes"] for a in archives if len(a["parts"]) > 1)
    expanded = sum(a["expanded"] for a in archives)
    return size, cache, expanded


def main():
    spec = json.loads((HERE / "assets.json").read_bytes())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", nargs="?", choices=sorted(spec["bundles"]))
    p.add_argument(
        "--list",
        action="store_true",
        help="Show download, cache and extracted sizes without network access",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify downloaded archives without extracting",
    )
    p.add_argument("--cache", type=Path, default=Path("ling-downloads"))
    p.add_argument(
        "--out", type=Path, help="Absent folder. The bundle name is the default."
    )
    p.add_argument(
        "--offline", action="store_true", help="Only use files already in --cache"
    )
    opts = p.parse_args()
    if opts.list:
        print("MiB                 download     cache   extracted   total disk")
        for item in sorted(spec["bundles"]):
            net, cache, out = inventory(spec, item)
            print(
                f"{item:<19} {net / 2**20:>8.2f} {cache / 2**20:>9.2f} {out / 2**20:>11.2f} {(cache + out) / 2**20:>12.2f}"
            )
        return
    if not opts.bundle:
        p.error("Choose a bundle or use --list")
    dest = opts.out or Path(opts.bundle)
    require(
        opts.check or not dest.exists(), "Choose an output folder that does not exist"
    )
    opts.cache.mkdir(exist_ok=True, parents=True)
    net, cache, out = inventory(spec, opts.bundle)
    print(
        "Selected",
        opts.bundle,
        "download up to",
        net,
        "bytes, cache up to",
        cache,
        "bytes, extraction",
        out,
        "bytes",
    )
    files = [
        parts(spec["archives"][k], opts.cache, spec["tag"], opts.offline)
        for k in spec["bundles"][opts.bundle]
    ]
    if opts.check:
        print("Verified", len(files), "archives")
        return
    unpack(files, dest)


if __name__ == "__main__":
    main()
