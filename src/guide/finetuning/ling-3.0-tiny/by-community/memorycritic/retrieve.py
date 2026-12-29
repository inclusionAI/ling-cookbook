"""Retrieve real within-conversation Top-10s, without consulting answer/evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/locomo10.json"
CACHE = ROOT / "data/cache"
SOURCE = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PILOT = ("conv-26", "conv-30", "conv-41")
CRITIC_SPLITS = {
    "train": PILOT,
    "validation": ("conv-44",),
    "test": ("conv-48", "conv-50"),
}
CRITIC_CACHE = CACHE / "critic_retrieval.json"
K = 10


def load_source(download=False):
    if not RAW.exists() and not download:
        raise FileNotFoundError("Run python retrieve.py --download once.")
    if RAW.exists():
        raw = RAW.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("LoCoMo snapshot differs. Recheck source before reusing labels.")
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        RAW.write_bytes(raw)
    return {item["sample_id"]: item for item in json.loads(raw)}


def memories(item):
    # Ordinal identifiers are stable in the pinned JSON. Several facts can share a turn.
    rows = {}
    for session, speakers in item["observation"].items():
        date = item["conversation"][session.replace("_observation", "_date_time")]
        for person, facts in speakers.items():
            for text, ref in facts:
                refs = [ref] if isinstance(ref, str) else ref
                rows[len(rows) + 1] = dict(time=date, speaker=person, text=text, refs=refs)
    return rows


def retrieve(source, offline, *, critic=False):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(min(4, torch.get_num_threads()))
    opts = dict(revision=REVISION, local_files_only=offline)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True, **opts).cpu().eval()

    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start + 32], return_tensors="pt",
                               padding=True, truncation=True, max_length=256)
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(mean, dim=1).numpy())
        return np.concatenate(vectors)

    ranks = {}
    groups = [cid for split in CRITIC_SPLITS.values() for cid in split] if critic else PILOT
    for cid in groups:
        item = source[cid]
        bank = memories(item)
        eligible = [(i, q["question"]) for i, q in enumerate(item["qa"])
                    if int(q["category"]) != 5]
        matrix = encode([text for _, text in eligible]) @ encode(
            [r["text"] for r in bank.values()]).T
        for (i, _), scores in zip(eligible, matrix):
            top = np.argsort(-scores, kind="stable")[:K]
            ranks[f"{cid}/{i}"] = [[int(j + 1), round(float(scores[j]), 6)] for j in top]
        print(cid, len(bank), "memories,", len(eligible), "questions", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    payload = dict(sha256=SHA, model=MODEL, revision=REVISION, k=K, ranks=ranks)
    target = CRITIC_CACHE if critic else CACHE / "retrieval.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download missing LoCoMo JSON")
    parser.add_argument("--offline", action="store_true", help="Use existing HF cache only")
    parser.add_argument("--critic", action="store_true", help="Prepare binary data in a separate cache")
    args = parser.parse_args()
    retrieve(load_source(args.download), args.offline, critic=args.critic)
