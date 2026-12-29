"""Download or copy the exact v1 assets, verify digests, and build separate evaluation sets."""
import argparse
import hashlib
import json
import time
from http.client import IncompleteRead
from urllib.error import URLError
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from data.cases import audit_train, challenge, read_rows, regression

REPO = "a1643859813/ling-3.0-tiny-medical-router-guard-lora"
COMMIT = "80cc7a9d22215e1d7b21d065457a92b36505f75a"
RELEASE = f"https://github.com/{REPO}/releases/download/v1.0.0"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/results"
DATA = "medical-router-guard-dataset-v1.0.0.zip"
WEIGHTS = "ling3-medical-router-guard-lora-v1.0.0.zip"
SHA = {
    DATA: "9fb8daa87dc8e704cd06b95bf51e142773c205e3730c346fdb9c6fbb77225156",
    WEIGHTS: "fd26a4e392bb708523c7d0d811fdc339da2c9c572151bdc9bd1a4da23210f64f",
    "base_eval.json": "50f246919c86af75491460f12137385bb2fa57ee32470ad2e41c603d5c12762e",
    "ft_eval.json": "71b29831df3c5f2ae6cac222fa739172b6bbc04e603b25a320af60a850cb3f05",
    "train.jsonl": "9159738d6b6f04ddd28bb107a782abe9b9314cc2e8e7ea23a6860163fefbac14",
    "val.jsonl": "9e66d64e5259394b8af84172a368e4ea4e750509d46e39f4928bb0ce3dff128e",
    "challenge_84.jsonl": "c9a5b7b5f3c20c1b0b3cb42cc5d5a78c54b6611a2d4a4a30b45cbd256688210f",
    "regression_123.jsonl": "a75e762167baeb3baa6e4fa2d00e029f83b736509006fbc216352caa3ecd5b11",
    "test_eval_135.jsonl": "fcdeb3b48938480b09bc4f5af1f30ec347e06472f549fc185bfc109d92776cd5",
    "adapter_config.json": "6305c290faccdc0d4e8a26be26510e5c009769a171bf2d65cf348f79ec7f6aa8",
    "adapter_model.safetensors": "288b645a44353d249c784280f76cfdcb2189a7ae7636c4a73d01fc9f3556ce63",
}


def verify(name, raw):
    if hashlib.sha256(raw).hexdigest() != SHA[name]:
        raise ValueError(f"SHA-256 mismatch for {name}. Use the exact v1 release, not a re-export.")


def verify_training_files(train_path, val_path):
    for name, path in (("train.jsonl", train_path), ("val.jsonl", val_path)):
        verify(name, path.read_bytes())


def store(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f"Different content at {path}. Use a separate --root.")
        return
    path.write_bytes(raw)


def fetch(root, local, name):
    folder = "release_assets" if name.endswith(".zip") else "results"
    path = root / folder / name
    if path.exists() or local:
        raw = (path if path.exists() else local / folder / name).read_bytes()
    else:
        url = f"{RELEASE if folder == 'release_assets' else RAW}/{name}"
        print("Fetching", url)
        for attempt in range(4):
            try:
                with urlopen(url, timeout=120) as response:
                    raw = response.read()
                break
            except (URLError, IncompleteRead, TimeoutError, ConnectionError) as exc:
                if attempt == 3:
                    raise RuntimeError(f"Download failed. Cache {folder}/{name} under --local.") from exc
                time.sleep(2 ** attempt)
    verify(name, raw)
    store(path, raw)
    return path


def encode(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf8")


def prepare(root, local=None, adapter=False, v2=None):
    archive = fetch(root, local, DATA)
    with ZipFile(archive) as z:
        for name in ("train.jsonl", "val.jsonl", "test_eval_135.jsonl"):
            raw = z.read(name)
            verify(name, raw)
            store(root / "data" / name, raw)
    train, val, old = [read_rows(root / "data" / (key + ".jsonl"))
                       for key in ("train", "val", "test_eval_135")]
    audit_train(train, val)
    kept, skipped = regression(old, train + val)
    extra = []
    if v2:
        t2, v2_val = (read_rows(v2 / f"{name}.jsonl") for name in ("train", "val"))
        audit_train(t2, v2_val)
        extra = t2 + v2_val
    fresh = challenge(train + val + old + extra)
    if (len(train), len(val), len(old), len(kept)) != (986, 159, 135, 123):
        raise ValueError("Unexpected v1 data counts")
    for name, rows in (("regression_123.jsonl", kept), ("challenge_84.jsonl", fresh)):
        payload = encode(rows)
        verify(name, payload)
        store(root / "data" / name, payload)
    store(root / "data/exclusions.json", (json.dumps(skipped, indent=2) + "\n").encode())
    for name in ("base_eval.json", "ft_eval.json"):
        fetch(root, local, name)
    if adapter:
        with ZipFile(fetch(root, local, WEIGHTS)) as z:
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                raw = z.read("adapter/" + name)
                verify(name, raw)
                store(root / "adapter" / name, raw)
    print(f"v1 {len(train)}/{len(val)} | archive {len(old)} | regression {len(kept)} | "
          f"challenge {len(fresh)} | extra v2 records checked {len(extra)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/v1"))
    ap.add_argument("--local", type=Path, help="Offline source containing release_assets/ and results/")
    ap.add_argument("--adapter", action="store_true", help="Also prepare the released PEFT adapter")
    ap.add_argument("--check-v2", type=Path, help="Additionally check new cases against v2 train/val")
    a = ap.parse_args()
    prepare(a.root, a.local, a.adapter, a.check_v2)
