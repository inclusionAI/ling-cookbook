"""A standard-library LoRA lesson using cached Ling states and four actual vocabulary rows.

This is the small teaching run. Use workshop.py and adapter.json to reproduce the shared
expert experiment. The held-out labels are not opened until after the new PEFT files exist.
"""

import argparse
from array import array
import json
import math
from operator import mul
from pathlib import Path
import random
import struct
import sys
import time
import zipfile

from adapter_check import (
    DIM,
    VOCAB,
    ANSWERS,
    STATES,
    OUTPUT,
    bf,
    digest,
    expect,
    probability,
    unpack,
    fp,
)

ROOT = Path(__file__).resolve().parent
CONFIG = dict(seed=1216, rank=4, alpha=8, lr=0.002, epochs=6, batch=16)
PREFIX = "base_model.model.lm_head.lora_"
TEACHING_SHA = "cb49879fa531ea08bc325f9139541fd67f49747ee5d2cd24ac4aba3e0517a1f8"
SIZES = {"dev": 128, "A": 32, "B": 32}
FULL_SIZES = {"dev": 3593, "A": 500, "B": 500}


def dot(a, b):
    return sum(map(mul, a, b))


def write_json(path, obj):
    path.write_bytes(
        (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    )


def lesson_member(folder, name):
    """Read a fixed entry directly from the shipped zip, without executing or extracting it."""
    f = folder.parent / "lesson-cache.zip"
    expect(
        f.is_file() and f.stat().st_size < 800000,
        "Keep the original lesson-cache.zip next to quickfit.py or supply --root",
    )
    expect(digest(f.read_bytes()) == TEACHING_SHA, "Teaching archive changed")
    with zipfile.ZipFile(f) as z:
        key = (
            name
            if name in {"frozen.bin", "lesson-sources.jsonl"}
            else folder.name + "/" + name
        )
        return z.read(key)


def read_rows(path, *, loose=False):
    # Never let an adjacent full data folder shadow the teaching archive.
    payload = path.read_bytes() if loose else lesson_member(path.parent, path.name)
    return [json.loads(s) for s in payload.splitlines()]


def compressed(folder, rows):
    """Five BF16 vectors (RMSNorm and four letter rows), then one terminal vector per ticket."""
    raw = lesson_member(folder, "frozen.bin")
    states = lesson_member(folder, "terminal.bin")
    meta = json.loads(lesson_member(folder, "single.meta.json"))
    return vectors(rows, raw, states, meta)


def vectors(rows, raw, states, meta):
    expect(
        len(raw) == 10 * DIM and len(states) == 2 * DIM * len(rows),
        "Miniature cache size",
    )
    key = json.dumps(
        rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    expect(
        meta["formula"] == "last-shared-expert-bf16-v1"
        and digest(key) == meta["inputs"],
        "Wrong teaching data",
    )

    def vector(blob, i):
        return [fp(v << 16) for v in struct.unpack_from(f"<{DIM}H", blob, 2 * i * DIM)]

    return (
        vector(raw, 0),
        [vector(raw, i) for i in range(1, 5)],
        lambda i: (vector(states, i),),
    )


def features(folder, *, full=False):
    """Reconstruct frozen normalized states. No model download and no search request."""
    rows = read_rows(folder / "raw.jsonl", loose=full)
    n = (FULL_SIZES if full else SIZES)[folder.name]
    expect(
        len(rows) == len({r["id"] for r in rows}) == n,
        "Unexpected sample count or duplicate IDs",
    )
    return examples(folder, rows, unpack if full else compressed)


def examples(folder, rows, loader=unpack):
    """Project any checked, matching terminal cache onto the A-D vocabulary rows."""
    expect(
        rows and len({r["id"] for r in rows}) == len(rows), "Empty input or repeated ID"
    )
    norm, letters, state = loader(folder, rows)
    samples = []
    for i, row in enumerate(rows):
        z = state(i)[-1]
        scale = 1 / math.sqrt(dot(z, z) / DIM + 1e-6)
        x = [bf(bf(t * scale) * g) for t, g in zip(z, norm, strict=True)]
        samples.append((row["id"], x, [dot(w, x) for w in letters]))
    return samples


def labels(folder, name, samples, *, full=False):
    rows = read_rows(folder / name, loose=full)
    expect([r["id"] for r in rows] == [r[0] for r in samples], "Label order")
    return [STATES.index(r["gold"]) for r in rows]


def zeros(rows, cols):
    return [[0.0] * cols for _ in range(rows)]


def zero_like(matrices):
    return [zeros(len(m), len(m[0])) for m in matrices]


def scores(weights, x, base):
    a, b = weights
    low = [dot(w, x) for w in a]
    z = [u + 2 * dot(w, low) for u, w in zip(base, b, strict=True)]
    return z, low


def gradient(weights, grads, sample, y):
    """Differentiate four-way cross entropy through W x + 2 B (A x)."""
    _, x, base = sample
    z, low = scores(weights, x, base)
    p = probability(z)
    loss = -math.log(max(1e-30, p[y]))
    p[y] -= 1.0
    ga, gb = grads
    for j in range(4):
        for k, value in enumerate(low):
            gb[j][k] += 2 * p[j] * value
    for k, row in enumerate(ga):
        d = 2 * sum(v * w[k] for v, w in zip(p, weights[1], strict=True))
        for j, value in enumerate(x):
            row[j] += d * value
    return loss


def adam(weights, grad, mean, square, step, n, lr):
    rate = lr * math.sqrt(1.0 - 0.999**step) / (1.0 - 0.9**step)
    for group in zip(weights, grad, mean, square, strict=True):
        for values, grads, m, v in zip(*group, strict=True):
            for j, raw in enumerate(grads):
                g = raw / n
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                values[j] -= rate * m[j] / (math.sqrt(v[j]) + 1e-8)


def fit(train, gold, cfg):
    rng = random.Random(cfg["seed"])
    r = cfg["rank"]
    expect(0 < r <= 32 and cfg["alpha"] == 2 * r, "Expected scaling 2")
    init = 1.0 / math.sqrt(DIM)
    a = [[rng.uniform(-init, init) for _ in range(DIM)] for _ in range(r)]
    weights = [a, zeros(4, r)]
    mean, square = zero_like(weights), zero_like(weights)
    idx = list(range(len(train)))
    trace, step = [], 0
    for epoch in range(cfg["epochs"]):
        rng.shuffle(idx)
        total = 0.0
        for start in range(0, len(idx), cfg["batch"]):
            pick = idx[start : start + cfg["batch"]]
            grad = zero_like(weights)
            total += sum(gradient(weights, grad, train[i], gold[i]) for i in pick)
            step += 1
            adam(weights, grad, mean, square, step, len(pick), cfg["lr"])
        trace.append(total / len(train))
        print(f"epoch {epoch + 1}  training cross entropy {trace[-1]:.4f}", flush=True)
    expect(all(math.isfinite(v) for v in trace), "Non-finite training loss")
    return weights, trace


def export(directory, weights, train, trace, cfg):
    """Two float32 tensors. Only A/B/C/D change. All other rows of B are zero."""
    expect(
        sys.byteorder == "little" and array("f").itemsize == 4,
        "Use little-endian float32",
    )
    r = cfg["rank"]
    a = array("f", (x for row in weights[0] for x in row))
    b = array("f", [0.0]) * (VOCAB * r)
    for index, row in zip(ANSWERS, weights[1], strict=True):
        b[index * r : (index + 1) * r] = array("f", row)
    size = 4 * len(a)
    header = {
        "__metadata__": {"format": "pt"},
        PREFIX + "A.weight": dict(dtype="F32", shape=[r, DIM], data_offsets=[0, size]),
        PREFIX + "B.weight": dict(
            dtype="F32", shape=[VOCAB, r], data_offsets=[size, size + 4 * len(b)]
        ),
    }
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    payload = struct.pack("<Q", len(h)) + h + a.tobytes() + b.tobytes()
    directory.mkdir(parents=True, exist_ok=False)
    model = dict(
        base_model_name_or_path="inclusionAI/Ling-3.0-tiny",
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        init_lora_weights=True,
        r=r,
        lora_alpha=cfg["alpha"],
        lora_dropout=0.0,
        target_modules=[OUTPUT],
        fan_in_fan_out=False,
        bias="none",
    )
    write_json(directory / "adapter_config.json", model)
    (directory / "adapter_model.safetensors").write_bytes(payload)
    training = dict(
        config=dict(cfg, expert=False, letters=True, dropout=0.0),
        n=len(train),
        optimized=r * (DIM + 4),
        checksum=digest(payload),
        serialized=len(a) + len(b),
        loss=trace,
        optimizer="Adam teaching example",
    )
    write_json(directory / "training.json", training)
    return training


def reload_weights(directory, report, r):
    """Read only our own just-written adapter. Separate full-loader tests use PEFT."""
    content = (directory / "adapter_model.safetensors").read_bytes()
    expect(digest(content) == report["checksum"], "Weight checksum mismatch")
    cfg = json.loads((directory / "adapter_config.json").read_bytes())
    expect(
        cfg["base_model_name_or_path"] == "inclusionAI/Ling-3.0-tiny"
        and cfg["peft_type"] == "LORA"
        and cfg["r"] == report["config"]["rank"] == r
        and cfg["target_modules"] == [OUTPUT]
        and cfg["lora_alpha"] == report["config"]["alpha"] == 2 * r,
        "Expected this lesson's Ling lm_head LoRA configuration",
    )
    offset = 8 + struct.unpack_from("<Q", content)[0]
    header = json.loads(content[8:offset])

    def get(key, ids, width):
        meta = header[PREFIX + key + ".weight"]
        pos = meta["data_offsets"][0] + offset
        return [
            struct.unpack_from(f"<{width}f", content, pos + i * width * 4) for i in ids
        ]

    return get("A", range(r), DIM), get("B", ANSWERS, r)


def run(root, output, cfg=None, *, full=False):
    cfg = CONFIG if cfg is None else cfg
    root, output = Path(root), Path(output)
    expect(not output.exists(), "Choose a new output directory")
    started = time.monotonic()
    train = features(root / "dev", full=full)
    print("Fitting", len(train), "training examples", flush=True)
    y = labels(root / "dev", "status.jsonl", train, full=full)
    weights, trace = fit(train, y, cfg)
    info = export(output / "adapter", weights, train, trace, cfg)
    saved = reload_weights(output / "adapter", info, cfg["rank"])
    error = max(
        abs(a - b)
        for _, x, z in train
        for a, b in zip(scores(weights, x, z)[0], scores(saved, x, z)[0], strict=True)
    )
    expect(error < 0.001, "Reload differs from the trained adapter")
    print("Reload verified. Max score change", format(error, ".3g"))
    results = {}
    for group in ("A", "B"):
        batch = features(root / group, full=full)
        values = [scores(saved, x, z)[0] for _, x, z in batch]
        original = [z for _, _, z in batch]
        truth = labels(root / group, "labels.jsonl", batch, full=full)

        def correct(matrix):
            return sum(z.index(max(z)) == t for z, t in zip(matrix, truth, strict=True))

        result = dict(n=len(batch), native=correct(original), adapted=correct(values))
        details = [
            dict(
                id=row[0],
                native=STATES[z.index(max(z))],
                adapted=STATES[v.index(max(v))],
                reference=STATES[t],
            )
            for row, z, v, t in zip(batch, original, values, truth, strict=True)
        ]
        write_json(output / (group + "-decisions.json"), details)
        print(group, result)
        results[group] = result
    write_json(
        output / "example.json",
        dict(held=results, reload=error, time=time.monotonic() - started),
    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--full",
        action="store_true",
        help="Read all 3593/500/500 examples from the CPU bundle",
    )
    args = cli.parse_args()
    run(args.root, args.out, full=args.full)
