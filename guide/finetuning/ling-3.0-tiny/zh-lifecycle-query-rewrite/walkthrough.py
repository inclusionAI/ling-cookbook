"""Train the 128-ticket example and compare with a 3,593-ticket adapter in one offline run."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from quickfit import ROOT, CONFIG, digest, expect, run as fit, reload_weights
from lesson_checks import numerical, worksheet
from lesson_search import run as search, predict

ARCHIVE = "399703ad967b5c8fdbfb4699d19feb20fafdd18c065fe058969ab3e3a42cf39e"
REFERENCE = "ab0e51ff84a97cb4c762d90f463e2597880a013b7ea750bddc8ecd1d46879dfb"


def published(out, root=ROOT):
    """Decode three named adapter files. No Python modules are loaded from the archive."""
    source = root / "lesson-adapter.zip"
    expect(digest(source.read_bytes()) == ARCHIVE, "Reference archive changed")
    out.mkdir(exist_ok=False, parents=True)
    sizes = {
        "adapter_config.json": 305,
        "adapter_model.safetensors": 2539768,
        "training.json": 523,
    }
    with ZipFile(source) as archive:
        expect(sorted(archive.namelist()) == sorted(sizes), "Unexpected archive member")
        for name, n in sizes.items():
            expect(archive.getinfo(name).file_size == n, "Unexpected file size")
            with (out / name).open("xb") as f:
                f.write(archive.read(name))
    metadata = json.loads((out / "training.json").read_bytes())
    expect(
        metadata["n"] == 3593 and metadata["checksum"] == REFERENCE,
        "Reference model identity",
    )
    reload_weights(out, metadata, 4)
    return out


def compare(small, full, budget=4, root=ROOT):
    """Keep the input and the search policy fixed while switching only the fitted weights."""
    previous = predict(small, budget=budget, prefix=True, root=root)
    current = predict(full, budget=budget, prefix=True, root=root)
    expected = {"upgrade": "10", "still": "11", "advice": "00", "regression": "01"}
    print("\nAuthored cases | native | trained on 128 | trained on 3593 | expected")
    for a, b in zip(previous["decisions"], current["decisions"], strict=True):
        key = a["id"]
        expect(key == b["id"] and a["native"] == b["native"], "Different inputs")
        print(
            f"{key:<14} {a['native']:>8} {a['fitted']:>17} {b['fitted']:>18} {expected[key]:>10}"
        )
    print("\nOrdered query preview, one row per request. No calls are sent.")
    for i, item in enumerate(current["requests"], 1):
        print(i, item["id"], item["query"], "review" if item["review"] else "")
    return previous, current


def lesson(directory, epochs=CONFIG["epochs"], budget=10, prefix=False, root=ROOT):
    worksheet(root)
    numerical()
    scores = fit(root, directory, dict(CONFIG, epochs=epochs))
    small = directory / "adapter"
    orders, curves, changes = search(small, budget=budget, prefix=prefix, root=root)
    full = published(directory / "reference", root)
    _, reference, _ = search(full, budget=budget, prefix=prefix, root=root, show=0)
    expect(curves["base"] == reference["base"], "The native queue changed")
    compare(small, full, root=root)
    return scores, orders, curves, changes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        help="Keep both adapters in a new folder. By default use temporary files.",
    )
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    p.add_argument(
        "--prefix",
        action="store_true",
        help="Use adjacent letters in the 64-ticket replay",
    )
    a = p.parse_args()
    if not 1 <= a.budget <= 128 or a.epochs < 1:
        p.error("Budget must be 1 to 128 and epochs must be positive")
    if a.out:
        lesson(a.out, a.epochs, a.budget, a.prefix)
        print("Saved", a.out)
    else:
        with TemporaryDirectory() as scratch:
            lesson(Path(scratch) / "run", a.epochs, a.budget, a.prefix)
