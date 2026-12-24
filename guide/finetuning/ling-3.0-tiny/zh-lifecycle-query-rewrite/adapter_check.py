"""Inspect the actual LoRA file on CPU using just Python 3.11+. Start at the cached terminal shared expert."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

DIM = 1536
CHANNELS = 512
VOCAB = 157184
ANSWERS = (32, 33, 34, 35)
STATES = ("10", "01", "11", "00")
EXPERT = "model.layers.23.mlp.shared_experts.down_proj"
OUTPUT = "lm_head"


def expect(test, detail):
    if not test:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def u32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fp(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bf(value):
    """Convert through float32 and round to nearest bfloat16, breaking ties to even."""
    bits = u32(value)
    return fp((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000)


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def matvec(rows, x):
    return [dot(w, x) for w in rows]


def adapter(directory):
    """Read the four trained matrices. We never evaluate code from a weights file."""
    cfg = read(directory / "adapter_config.json")
    raw = (directory / "adapter_model.safetensors").read_bytes()
    trace = read(directory / "training.json")
    expect(trace["checksum"] == digest(raw), "Changed LoRA weights")
    expect(
        cfg["peft_type"] == "LORA"
        and set(cfg["target_modules"]) == {EXPERT, OUTPUT}
        and cfg["bias"] == "none",
        "Wrong adapter",
    )
    size = struct.unpack_from("<Q", raw)[0]
    expect(8 < size < 65536, "Unexpected safetensors header")
    header = json.loads(raw[8 : 8 + size])
    body = memoryview(raw)[8 + size :]
    rank = cfg["r"]
    factor = cfg["lora_alpha"] / rank
    expect(0 < rank <= 128 and factor > 0, "Invalid LoRA parameters")

    def matrix(name, side, rows, width, select=None):
        key = "base_model.model." + name + ".lora_" + side + ".weight"
        entry = header[key]
        start, end = entry["data_offsets"]
        expect(
            entry["dtype"] == "F32" and entry["shape"] == [rows, width],
            "Wrong tensor " + key,
        )
        expect(
            0 <= start < end <= len(body) and end - start == 4 * rows * width,
            "Invalid offsets",
        )
        ids = range(rows) if select is None else select
        return [
            struct.unpack_from(f"<{width}f", body, start + 4 * i * width) for i in ids
        ]

    expert_a = matrix(EXPERT, "A", rank, CHANNELS)
    expert_b = matrix(EXPERT, "B", DIM, rank)
    head_a = matrix(OUTPUT, "A", rank, DIM)
    head_b = matrix(OUTPUT, "B", VOCAB, rank, ANSWERS)

    def correction(x, expert):
        a, b = (expert_a, expert_b) if expert else (head_a, head_b)
        return [v * factor for v in matvec(b, matvec(a, x))]

    return correction


def unpack(home, rows):
    data = (home / "single.bin").read_bytes()
    meta = read(home / "single.meta.json")
    key = json.dumps(
        rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    width = CHANNELS + 4 * DIM
    expect(
        meta["formula"] == "last-shared-expert-bf16-v1"
        and meta["inputs"] == digest(key),
        "Check matching rows",
    )
    expect(
        meta["states"] == digest(data)
        and len(data) == 2 * (5 * DIM + width * len(rows)),
        "Wrong terminal cache",
    )

    def values(index, length):
        return [fp(t << 16) for t in struct.unpack_from(f"<{length}H", data, 2 * index)]

    def at(i):
        k = 5 * DIM + i * width
        x = values(k, CHANNELS)
        return x, *(values(k + CHANNELS + j * DIM, DIM) for j in range(4))

    return values(0, DIM), [values(i * DIM, DIM) for i in range(1, 5)], at


def logits(norm, letters, state, correction=None):
    x, skip, experts, shared, base = state
    if correction:
        shared = [bf(v + d) for v, d in zip(shared, correction(x, True), strict=True)]
    z = [bf(r + bf(m + a)) for r, m, a in zip(skip, experts, shared, strict=True)]
    if correction is None:
        expect(z == base, "Check MoE residual order")
    scale = 1 / math.sqrt(dot(z, z) / DIM + 1e-6)
    h = [bf(bf(t * scale) * g) for t, g in zip(z, norm, strict=True)]
    score = matvec(letters, h)
    if correction:
        score = [v + d for v, d in zip(score, correction(h, False), strict=True)]
    return score


def probability(values):
    y = [math.exp(k - max(values)) for k in values]
    return [t / sum(y) for t in y]


def run(root, data, models=None, ticket=None):
    folder = Path(root)
    home = folder / data
    params = Path(models) if models else folder / "models"
    rows = [json.loads(s) for s in (home / "raw.jsonl").read_bytes().splitlines()]
    norm, letters, read_row = unpack(home, rows)
    correction = adapter(params / "adapter")
    results = []
    for i, row in enumerate(rows):
        if ticket and row["id"] != ticket:
            continue
        states = read_row(i)
        out = {"id": row["id"]}
        for method, fn in (("native_lora", None), ("lora", correction)):
            scores = logits(norm, letters, states, fn)
            out[method] = {
                "logits": scores,
                "state": STATES[scores.index(max(scores))],
                "prob": probability(scores),
            }
        results.append(out)
    expect(results, "Ticket not found")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Model or CPU bundle directory",
    )
    cli.add_argument(
        "--data", default="example", help="Input folder relative to --root"
    )
    cli.add_argument(
        "--models", type=Path, help="Alternative models directory, containing adapter/"
    )
    cli.add_argument("--case", help="A single id. Omit for all reports in the folder.")
    args = cli.parse_args()
    for v in run(args.root, args.data, args.models, args.case):
        print(json.dumps(v, ensure_ascii=False, allow_nan=False))
