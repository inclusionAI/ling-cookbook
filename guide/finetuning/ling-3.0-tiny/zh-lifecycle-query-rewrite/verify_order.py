"""Check all cached logits against course/projection. Only --refit needs NumPy and SciPy."""

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from lesson_search import candidates
from order_check import packet
from quickfit import (
    ANSWERS,
    DIM,
    PREFIX,
    STATES,
    VOCAB,
    digest,
    dot,
    examples,
    expect,
    reload_weights,
    scores,
    vectors,
)
from replay import read
from walkthrough import published

INDEX = "1925850a4e02c5ae83981a61c536935655b41c507100667fdce90dbcb31771f4"


def inputs(folder):
    """Only read the hash-checked data. No imports from the downloaded course."""
    manifest = (folder / "index.json").read_bytes()
    expect(
        digest(manifest) == INDEX, "Expected the A-D projection from get_lab.py course"
    )
    hashes = json.loads(manifest)["files"]

    def load(key):
        raw = (folder / key).read_bytes()
        expect(digest(raw) == hashes[key], "Changed data " + key)
        return raw

    return load


def decode(load, tag):
    messages = [json.loads(v) for v in load(tag + "/raw.jsonl").splitlines()]

    def loader(_, rows):
        return vectors(
            rows,
            load("frozen.bin"),
            load(tag + "/terminal.bin"),
            json.loads(load(tag + "/single.meta.json")),
        )

    return messages, examples(None, messages, loader)


def unpack(blob, cfg):
    """B copies the four updates directly to tokens A-D. All other rows must be zero."""
    expect(
        cfg["r"] == cfg["lora_alpha"] == 4 and cfg["target_modules"] == ["lm_head"],
        "Order adapter configuration",
    )
    start = 8 + struct.unpack_from("<Q", blob)[0]
    header = json.loads(blob[8:start])

    def matrix(name, h, w):
        desc = header[PREFIX + name + ".weight"]
        expect(desc["shape"] == [h, w] and desc["dtype"] == "F32", "Tensor format")
        lo, hi = desc["data_offsets"]
        expect(hi - lo == 4 * h * w, "Tensor length")
        return blob[start + lo : start + hi]

    basis = bytearray(4 * VOCAB * 4)
    for i, token in enumerate(ANSWERS):
        struct.pack_into("<f", basis, 4 * (token * 4 + i), 1.0)
    expect(matrix("B", VOCAB, 4) == basis, "Expected fixed answer rows")
    return list(struct.iter_unpack(f"<{DIM}f", matrix("A", 4, DIM)))


def refit(samples, labels):
    """Fit only the four answer rows. The change of variables preconditions L-BFGS."""
    import numpy as np
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize
    from scipy.special import expit

    ids, x, base = zip(*samples)
    expect(list(ids) == [r["id"] for r in labels], "Development ID order")
    y = np.array([STATES.index(r["gold"]) for r in labels])
    x, base = np.asarray(x), np.asarray(base)
    target = 0.98 * np.eye(4)[y] + 0.005
    single = y < 2
    first = y[single] == 0
    weight = 0.25 * np.where(first, 0.4 / first.sum(), 0.6 / (~first).sum())
    cov = x.T @ x / len(x) + 0.04 * np.eye(DIM)
    transform = solve_triangular(np.linalg.cholesky(cov).T, np.eye(DIM))
    features = x @ transform
    reg = transform.T @ transform

    def loss(flat):
        w = flat.reshape(DIM, 4)
        z = base + features @ w
        z -= z.max(1, keepdims=True)
        exp = np.exp(z)
        scale = exp.sum(1, keepdims=True)
        cost = (np.log(scale).sum() - (target * z).sum()) / len(y)
        grad = (exp / scale - target) / len(y)
        gap = z[single, 0] - z[single, 1]
        p = 0.98 * first + 0.01
        cost += weight @ (np.logaddexp(0, gap) - p * gap)
        adjust = weight * (expit(gap) - p)
        grad[single, 0] += adjust
        grad[single, 1] -= adjust
        penalty = 0.01 * (reg @ w)
        return cost + 0.5 * (w * penalty).sum(), (features.T @ grad + penalty).ravel()

    result = minimize(
        loss,
        np.zeros(DIM * 4),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=120, ftol=1.0e-12, gtol=1.0e-7),
    )
    expect(np.max(abs(result.jac)) < 1.0e-4, "Refit did not converge")
    return (transform @ result.x.reshape(DIM, 4)).T.astype("<f4").tolist()


def run(course, train):
    load = inputs(course / "projection")
    _, dev = decode(load, "dev")
    expect(len(dev) == 3593, "Development size")
    if train:
        head = refit(
            dev, [json.loads(v) for v in load("dev/status.jsonl").splitlines()]
        )
    cache, offset, blob, cfg = packet()
    saved = unpack(blob, cfg)
    if train:
        diff = maximum_error(sum(head, []), sum(saved, []))
        print("Max absolute refit weight error", diff)
        expect(diff < 1.0e-5, "Different refit weights")
    with TemporaryDirectory() as tmp:
        folder = published(Path(tmp) / "lesson")
        old = reload_weights(
            folder, json.loads((folder / "training.json").read_bytes()), 4
        )

    # A linear layer's mean logit shift equals its shift at the mean development state.
    center = [sum(col) / len(dev) for col in zip(*(v for _, v, _ in dev))]
    del dev
    lesson = scores(old, center, [0.0] * 4)[0]
    expected = [dot(a, center) - b for a, b in zip(saved, lesson, strict=True)]
    expect(maximum_error(expected, offset) < 1.0e-8, "Development shift changed")
    print("Verified mean shift on 3593 development tickets")
    for tag in "ABCD":
        raw, test = decode(load, tag)
        rows = {r["id"]: r for r in read(tag)}
        expect(len(test) == len(rows) == 500, "Cohort size")
        errors = []
        for msg, (key, x, z) in zip(raw, test, strict=True):
            rates, predicted = cache[key]
            row = rows[key]
            options = [(row["number1"], rates[0]), (row["number2"], rates[1])]
            expect(candidates(msg, False) == options, "Different versions or rates")
            fitted = [v + dot(a, x) for a, v in zip(saved, z, strict=True)]
            errors.extend(
                [
                    maximum_error(z, predicted["base"]),
                    maximum_error(scores(old, x, z)[0], predicted["lesson"]),
                    maximum_error(fitted, predicted["order"]),
                ]
            )
        print(tag, "max absolute logit error", max(errors))
        expect(max(errors) < 1.0e-8, "Different logits")


def maximum_error(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", type=Path, help="Unpacked course directory")
    parser.add_argument(
        "--refit", action="store_true", help="Solve the development objective on CPU"
    )
    args = parser.parse_args()
    run(args.course, args.refit)
