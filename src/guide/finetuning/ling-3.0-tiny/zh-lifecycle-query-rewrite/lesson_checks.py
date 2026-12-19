"""Validate the teaching archive, worksheet and derivative before fitting anything."""

from pathlib import Path
import argparse
import random
from tempfile import TemporaryDirectory
from quickfit import (
    CONFIG,
    SIZES,
    PREFIX,
    ANSWERS,
    STATES,
    expect,
    zero_like,
    gradient,
    scores,
    read_rows,
    features,
    reload_weights,
)
import json
from replay import read
from lesson_search import check_gold, candidates, example_rows


def worksheet(root):
    """Do not train here. Check held labels only for file alignment in this independent test."""
    all_ids = []
    for k, n in SIZES.items():
        folder = root / k
        rows = read_rows(folder / "raw.jsonl")
        refs = read_rows(folder / ("status.jsonl" if k == "dev" else "labels.jsonl"))
        ids = [r["id"] for r in rows]
        expect(len(rows) == n and [r["id"] for r in refs] == ids, "Misaligned labels")
        expect(all(r["gold"] in STATES for r in refs), "Unexpected fault code")
        expect([r[0] for r in features(folder)] == ids, "Cache order")
        all_ids.extend(ids)
    sources = read_rows(root / "A" / "lesson-sources.jsonl")
    expect(
        len(set(all_ids)) == sum(SIZES.values())
        and all_ids == [r["id"] for r in sources],
        "Source order",
    )
    csv = root / "tickets.csv"
    rows = [r for k in ("A", "B") for r in read(k, csv)]
    table, ids = check_gold(rows, root)
    for k in ("A", "B"):
        for body in read_rows(root / k / "raw.jsonl"):
            ticket = table[body["id"]]
            for keep in (False, True):
                prefix = "prefix" if keep else "number"
                entries = candidates(body, keep)
                expect(
                    [v[0] for v in entries]
                    == [ticket[prefix + "1"], ticket[prefix + "2"]],
                    "Query spelling",
                )
    # Regression test for a syntactically valid yet incorrect answer in the CSV.
    altered = [dict(v) for v in rows]
    key = min(ids)
    wrong = next(r for r in altered if r["id"] == key)
    wrong["gold"] = "00" if wrong["gold"] != "00" else "01"
    try:
        check_gold(altered, root)
    except ValueError as exc:
        expect("label at " + key in str(exc), "Unexpected check failure")
    else:
        raise ValueError("Changed worksheet accepted")
    with TemporaryDirectory() as tmp:
        import csv as csvlib

        with csv.open(encoding="utf-8", newline="") as source:
            content = list(csvlib.reader(source))
        i = content[0].index("bare")
        content[1][i] = "0/1" if content[1][i] != "0/1" else "1/1"
        fake = Path(tmp) / "tickets.csv"
        with fake.open("w", encoding="utf-8", newline="") as stream:
            csvlib.writer(stream, lineterminator="\n").writerows(content)
        try:
            read("A", fake)
        except ValueError as exc:
            expect("Changed worksheet" in str(exc), "Wrong diagnostic")
        else:
            raise ValueError("Edited source rank accepted")
    fictional = example_rows(root)
    fictional[0]["turns"][1] = "v9.9.9"
    try:
        example_rows(root, fictional)
    except ValueError as exc:
        expect("differs from the cache" in str(exc), "Wrong example diagnostic")
    else:
        raise ValueError("Changed teaching dialogue accepted")
    print(
        "Verified ZIP, 128/32/32 states, IDs, labels and spellings. Rejected edited rank, label and demo."
    )


def numerical():
    rng = random.Random(712)
    w = [
        [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(m)]
        for m, n in [(4, 7), (4, 4)]
    ]
    sample = (
        "#",
        [rng.uniform(-1, 1) for _ in range(7)],
        [rng.uniform(-1, 1) for _ in range(4)],
    )
    g = zero_like(w)
    gradient(w, g, sample, 1)
    worst = 0.0
    for j, mat in enumerate(w):
        for k, row in enumerate(mat):
            for i, x in enumerate(row):
                eps = 1.0e-5

                def at(z):
                    row[i] = z
                    return gradient(w, zero_like(w), sample, 1)

                est = (at(x + eps) - at(x - eps)) / (2 * eps)
                row[i] = x
                worst = max(worst, abs(est - g[j][k][i]))
    expect(worst < 1.0e-7, "Chain rule failed")
    print("Finite difference max error", worst)
    return worst


def check(root, out):
    import torch
    from safetensors.torch import load_file
    import numpy as np

    torch.set_num_threads(1)
    path = out / "adapter"
    info = json.loads((path / "training.json").read_bytes())
    w = reload_weights(path, info, CONFIG["rank"])
    parts = load_file(str(path / "adapter_model.safetensors"))
    a = parts[PREFIX + "A.weight"]
    b = parts[PREFIX + "B.weight"][list(ANSWERS)]
    for k in ("dev", "A", "B"):
        h = root / k
        x = features(h)
        states = torch.tensor([s for _, s, _ in x])
        initial = torch.tensor([v for _, _, v in x])
        expected = (initial + 2.0 * ((states @ a.T) @ b.T)).numpy()
        got = np.array([scores(w, s, b)[0] for _, s, b in x])
        n = int((got.argmax(1) != expected.argmax(1)).sum())
        err = np.abs(got - expected).max()
        print(k, len(x), "class differences", n, "max abs error", err, flush=True)
        expect(err < 0.01 and n == 0, "Torch differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).parent)
    p.add_argument("--run", type=Path)
    a = p.parse_args()
    worksheet(a.root)
    numerical()
    if a.run:
        check(a.root, a.run)
