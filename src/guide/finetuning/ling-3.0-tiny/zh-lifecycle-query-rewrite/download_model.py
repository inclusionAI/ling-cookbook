import argparse
import fcntl
import json
import time
from pathlib import Path

from modelscope import snapshot_download

parser = argparse.ArgumentParser(description="Download and validate the pinned Ling-3.0-tiny BF16 snapshot")
parser.add_argument("--output", type=Path, default=Path("models/Ling-3.0-tiny"))
model_dir = parser.parse_args().output.resolve()
model_dir.mkdir(parents=True, exist_ok=True)
model_id = "inclusionAI/Ling-3.0-tiny"
revision = "0a9ee734a409577fa0cff0ff48b48df008e7d8d4"

with (model_dir / ".download.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f"Preparing ModelScope {model_id}@{revision} in {model_dir}", flush=True)
    for attempt in range(1, 4):
        try:
            snapshot_download(model_id, revision=revision, local_dir=str(model_dir), max_workers=1)
            break
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"Download attempt {attempt} failed: {exc}", flush=True)
            time.sleep(15 * attempt)

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    dtype = config.get("torch_dtype") or config.get("dtype")
    if dtype != "bfloat16" or config.get("model_type") != "bailing_hybrid":
        raise SystemExit("The downloaded model configuration is not Ling-3.0-tiny BF16")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (model_dir / name).is_file() or (model_dir / name).stat().st_size == 0:
            raise SystemExit(f"Missing tokenizer file: {name}")

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))
    if len(shards) != 32:
        raise SystemExit(f"Expected 32 shards in the pinned ModelScope release, found {len(shards)}")
    total = 0
    for name in shards:
        shard = model_dir / name
        size = shard.stat().st_size
        with shard.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 0 < header_size <= min(size - 8, 100_000_000):
                raise SystemExit(f"Invalid safetensors header size: {name}")
            header = json.loads(stream.read(header_size))
        end = max(tensor["data_offsets"][1] for key, tensor in header.items() if key != "__metadata__")
        if end + header_size + 8 != size:
            raise SystemExit(f"Incomplete weight shard: {name}")
        total += size

    receipt = {
        "provider": "ModelScope", "repo_id": model_id, "revision": revision,
        "shards": len(shards), "weight_bytes": total, "dtype": dtype,
    }
    target = model_dir / "model-preparation.json"
    temporary = target.with_suffix(".json.partial")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(f"Verified {len(shards)} safetensors shards ({total / 1e9:.2f} GB)")
    print(f"Model receipt: {target}")
