"""All checks in this module use only the Python standard library."""

import argparse
import csv
import json
import math
import struct
import unittest
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from .test_workflow import Workflow, validate_archive
from .tools import HOME, ensure, hashfile, lines, sha
from .train import OUT


def adapter(folder):
    cfg = json.loads((folder / "adapter_config.json").read_bytes())
    b = (folder / "adapter_model.safetensors").read_bytes()
    size = int.from_bytes(b[:8], "little")
    info = json.loads(b[8 : size + 8])
    info.pop("__metadata__", None)
    ensure(
        cfg["r"] == 16 and cfg["lora_alpha"] == 32 and len(cfg["target_modules"]) == 45,
        "wrong PEFT targets",
    )
    expected = {
        f"base_model.model.{name}.lora_{letter}.weight" for name in cfg["target_modules"] for letter in "AB"
    }
    ensure(set(info) == expected and len(info) == 90, "tensor coverage")
    pos = n = 0
    for name, x in sorted(info.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        i, j = x["data_offsets"]
        ensure(i == pos and x["dtype"] == "F32" and j - i == 4 * math.prod(x["shape"]), "bad tensor offsets")
        floats = struct.iter_unpack("<f", memoryview(b)[8 + size + i : 8 + size + j])
        ensure(all(math.isfinite(f) for (f,) in floats), "non-finite tensor " + name)
        n += (j - i) // 4
        pos = j
    ensure(8 + size + pos == len(b) and n == 2617344, "size mismatch")
    return n


def check_sources(folder, files, measurements):
    """Check the published v1.0.0 ZIPs directly, including the values behind the JSON pointers."""
    refs = defaultdict(list)
    for row in measurements:
        refs[row["manifest_row"]].append(row)
    seen = set()
    for i in range(1, 4):
        name = f"optical-network-fault-dataset-v1.0.0-topology-{i}.zip"
        with ZipFile(folder / name) as archive:
            for key, source in files.items():
                path = source["source"]
                if not path.startswith(f"data/topology_{i}/"):
                    continue
                raw = archive.read(path)
                ensure(sha(raw) == source["sha256"], "source mismatch " + path)
                seen.add(key)
                if key not in refs:
                    continue
                data = json.loads(raw)
                for row in refs[key]:
                    *steps, field = row["pointer"].lstrip("/").split("/")
                    item = data
                    for part in steps:
                        item = item[int(part)] if isinstance(item, list) else item[part]
                    ensure(
                        item["indicator-id"] == row["metric"]
                        and item["indicator-value-unit"] == row["unit"]
                        and float(item[field]) == float(row["raw"]),
                        "measurement mismatch " + path + row["pointer"],
                    )
    ensure(seen == set(files) and seen.issuperset(refs), "missing source coverage")
    print("Matched source files and measurement references", len(seen), len(measurements))


def pointers(raw_dir=None):
    report = json.loads((HOME / "audit/source-check.json").read_bytes())
    for f, h in report["checksums"].items():
        ensure(hashfile(HOME / "audit" / f) == h, "modified measurement index")

    def read(name):
        with (HOME / "audit" / name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    files = {r["row"]: r for r in read("sources.csv")}
    raw = read("measurements.csv")
    ensure(len(raw) == report["pointers"] == 4218 and len(files) == report["files"], "trace count")
    samples = dict(lines(HOME / "data/views.jsonl"))
    for r in raw:
        ensure(r["manifest_row"] in files, "file missing")
        ensure(r["unit"] in ("dBm", "0.1dBm"), "unexpected unit")
        expected = round(float(r["raw"]) * (0.1 if r["unit"] == "0.1dBm" else 1), 6)
        ensure(expected == float(r["dbm"]), "unit mismatch")
        if r["topology"] == "topology_3":
            p = samples[r["id"]]["power"][r["connection"]]["rx_dbm"]
            ensure(
                p[r["sample"]] == expected and round(p["previous"] - p["current"], 4) == float(r["drop_db"]),
                "observation differs from raw data",
            )
    if raw_dir is not None:
        check_sources(raw_dir, files, raw)
    return len(raw)


def verify(raw_dir=None):
    if not (HOME / "data/sft.jsonl").is_file():
        raise SystemExit("Install the release data and adapter with python hydrate.py --download first.")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Workflow)
    ensure(unittest.TextTestRunner().run(suite).wasSuccessful(), "workflow invariants")
    result = validate_archive()
    print("Verified trainable parameters", adapter(OUT / "adapter"))
    print("Verified indexed readings", pointers(raw_dir))
    checks = HOME / "audit/checks"
    # A freshly rescored batch workspace deliberately excludes archived model comparisons.
    if (HOME.parent / "assets.json").exists() and not checks.is_dir():
        raise SystemExit("Missing comparison records. Run python hydrate.py --download to restore them.")
    if checks.is_dir():
        from pair_score import print_comparison

        from .experiments import standard, study

        print("\nMain comparison: original BF16 weights, Transformers generate, one prompt at a time")
        metrics = standard()["native-lora"]
        pair = metrics["pair"]
        a, b = pair["base"]["sweep"], pair["adapted"]["sweep"]
        n = pair["comparison"]["n"]
        print(f"Transformers BF16 native-lora: {a}/{n} -> {b}/{n} ({100 * (b - a) / n:+.2f} pp)")
        print("Original order", metrics["errors"]["outcomes"])
        print("All orders supported", metrics["orders"]["all_six"], "/ 296")
        print("Both reference windows supported", metrics["controls"]["both"], "/ 108")
        print_comparison({"base": pair["base"], "LoRA": pair["adapted"]})
        print("Rejected device/port combinations", metrics["unbound"])
        print("Observations with different valid actions", metrics["orders"]["changed_decision"])
        for name, dev in study():
            print("Development", name, "supported under all six orders", dev["all_six"], "/ 111")
    print("\nBatched checks (different decoder). Compare nf4-base with sft under matched quantization.")
    print("model           steps/288  high/136  low/152   reset/8   calls/296")
    for name, row in result["score"].items():
        print(
            f"{name:15} {row['sweep']:9} "
            f"{row['large']['passed']:9} {row['smaller']['passed']:8} "
            f"{row['reset']['passed']:9} {row['calls']:11}"
        )
    print("Paired steps (same expert quantization)", result["comparison"]["nf4-base_to_sft"]["moves"])
    delta = result["score"]["sft"]["sweep"] - result["score"]["nf4-base"]["sweep"]
    print(f"SFT vs nf4-base: {delta:+d}/288 ({delta / 288 * 100:+.2f} pp)")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, help="Directory containing the three original v1.0.0 topology ZIPs"
    )
    verify(parser.parse_args().raw)
