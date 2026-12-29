"""Prepare deterministic chat prompts locally. No gold file is read here."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from corpus import HASH, dump, key, lines, prompt, questions, save, sha


def make_prompts(model, data, out, splits, mode="context"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    classes = [tok.encode(c, add_special_tokens=False) for c in ("A", "B")]
    if any(len(ids) != 1 for ids in classes):
        raise ValueError("Class choices must be one token")
    for split in splits:
        file = Path(data) / (split + ".input.jsonl")
        path = Path(out) / split
        path.mkdir(parents=True, exist_ok=True)
        examples = lines(file)
        ids = []
        lengths = []
        token_ids = []
        all_hash = hashlib.sha256()
        for x, i, j, k in questions(examples):
            msgs = prompt(x, i, j, k, mode)
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            uid = key(x, i, j, k)
            enc = tok.encode(text, add_special_tokens=False)
            if not ids:
                for letter, tid in zip(("A", "B"), classes):
                    if tok.encode(text + letter, add_special_tokens=False) != enc + tid:
                        raise ValueError("Class suffix breaks the chat prefix")
                print("end of generation prefix", repr(text[-50:]), classes)
            ids.append(uid)
            lengths.append(len(enc))
            token_ids.extend(enc)
            all_hash.update((dump([uid, enc]) + "\n").encode("utf8"))
        datahash = all_hash.hexdigest()
        info = dict(
            prompt_mode=mode,
            count=len(ids),
            tokens=sum(lengths),
            lengths=[int(x) for x in np.percentile(lengths, [0, 50, 95, 99, 100])],
            class_ids=[e[0] for e in classes],
            input_sha=sha(file),
            prompt_sha=datahash,
        )
        if (path / "info.json").exists() and json.loads((path / "info.json").read_text()) != info:
            raise FileExistsError("Inputs changed. Use a new output folder.")
        save(path / "keys.json", ids)
        save(path / "info.json", info)
        np.savez(
            path / "tokens.npz",
            ids=np.array(token_ids, dtype=np.int32),
            lens=np.array(lengths, dtype=np.int32),
        )
        print(split, info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="features")
    ap.add_argument("--prompt-mode", choices=["plain", "context"], default="context")
    ap.add_argument(
        "--splits", nargs="+", choices=list(HASH), default=["train", "validation", "test"]
    )
    a = ap.parse_args()
    make_prompts(a.model, a.data, a.out, a.splits, a.prompt_mode)
