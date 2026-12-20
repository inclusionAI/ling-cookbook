"""Cache order-aligned Y-N logits for independent fusion and abstention experiments."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from download import sha256
from evaluate import check_weights, removed
from pairs import PAIR_WIDTH, margins
from selector import CONFIG, load_model, load_rows


def adapter_id(adapter):
    if adapter is None:
        return "base"
    return hashlib.sha256(
        (adapter / "adapter_model.safetensors").read_bytes()
    ).hexdigest()


def model_fingerprint(model):
    """Include tokenizer files, local modeling code and all weight shards."""

    def checksum(path):
        with path.open("rb") as stream:
            return path.name, sha256(stream)

    files = sorted(p for p in model.iterdir() if p.is_file() and p.suffix != ".md")
    if not files:
        raise ValueError("Missing model files")
    with ThreadPoolExecutor(max_workers=4) as pool:
        return hashlib.sha256(
            json.dumps(list(pool.map(checksum, files))).encode()
        ).hexdigest()


def signature(fingerprint, adapter):
    root = Path(__file__).parent
    return {
        "base": fingerprint,
        "adapter": adapter_id(adapter),
        "adapter_config": hashlib.sha256(
            (adapter / "adapter_config.json").read_bytes()
        ).hexdigest()
        if adapter
        else None,
        "prompt": {
            f: hashlib.sha256((root / f).read_bytes()).hexdigest()
            for f in ("selector.py", "pairs.py", "config.json")
        },
        "width": PAIR_WIDTH,
        "batch_size": 8,
        "versions": {k: version(k) for k in ("torch", "transformers", "peft")},
    }


def check_signature(directory, current):
    path = directory / "scorer.json"
    if path.is_file():
        if json.loads(path.read_text()) != current:
            raise ValueError(
                "Scoring environment changed. Choose a fresh cache directory."
            )
    elif any(directory.glob("*.json")):
        raise ValueError("Found scores without a scorer.json manifest")
    else:
        path.write_text(json.dumps(current, indent=2) + "\n")


def prompt_digest(rows):
    # Include substitution controls, but not retrieval features or labels.
    def content(row):
        return [row["id"], row["query"], row["candidates"]]

    inputs = [[content(r) for r in group] for group in (rows, removed(rows))]
    return hashlib.sha256(
        json.dumps(inputs, separators=(",", ":")).encode()
    ).hexdigest()


def read_cache(path, rows, expected):
    cache = json.loads(path.read_text())
    if cache["adapter"] != expected or cache["inputs"] != prompt_digest(rows):
        raise ValueError(f"Scored checkpoint or inputs differ for {path}")
    if len(cache["main"]) != len(rows) or len(cache["controls"]) != len(
        list(removed(rows))
    ):
        raise ValueError("Mismatched score counts")
    return cache


def score_split(base, tokenizer, rows, digest, out):
    import torch

    if out.exists():
        read_cache(out, rows, digest)
        print("Reusing", out, flush=True)
        return
    t = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print("Scoring", out, len(rows), flush=True)
    main_scores = margins(base, tokenizer, rows, batch_size=8)
    control_scores = margins(base, tokenizer, list(removed(rows)), batch_size=8)
    info = {
        "inputs": prompt_digest(rows),
        "adapter": digest,
        "main": main_scores,
        "controls": control_scores,
        "elapsed_s": time.perf_counter() - t,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, allow_nan=False) + "\n")
    tmp.replace(out)
    print(
        out,
        len(main_scores),
        len(control_scores),
        round(info["elapsed_s"], 2),
        flush=True,
    )


def main():
    from peft import PeftModel
    from transformers import set_seed

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len({path.stem for path in args.data}) != len(args.data) or any(
        path.stem == "scorer" for path in args.data
    ):
        p.error("Expected unique split names")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_signature(args.output, signature(model_fingerprint(args.model), args.adapter))
    set_seed(CONFIG["seed"])
    tokenizer, base = load_model(args.model)
    if args.adapter:
        tuned = PeftModel.from_pretrained(
            base, args.adapter, local_files_only=True
        ).eval()
        check_weights(tuned, args.adapter)
        base = tuned.get_base_model()
    digest = adapter_id(args.adapter)
    for path in args.data:
        rows = load_rows(path)
        out = args.output / (path.stem + ".json")
        score_split(base, tokenizer, rows, digest, out)


if __name__ == "__main__":
    main()
