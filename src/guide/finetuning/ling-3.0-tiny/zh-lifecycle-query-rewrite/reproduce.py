"""One local smoke test. Add --refit in the full archive to retrain on CPU."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from evaluate_triage import PRIMARY, rebuild, report
from triage import HERE, check, digest, plan, lines, read, load_views, write


def validate(root):
    manifest = root / "SHA256SUMS"
    if manifest.exists():
        entries = manifest.read_text(encoding="utf8").splitlines()
        for line in entries:
            expected, name = line.split("  ", 1)
            file = (root / name).resolve()
            check(file.is_relative_to(root) and digest(file.read_bytes()) == expected, "File changed " + name)
        print("Checked", len(entries), "file hashes")


def replay(bootstrap=False):
    import test_triage
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_triage)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    check(result.wasSuccessful(), "Offline tests failed")
    snapshot = read(HERE / "snapshot.json")
    summary, curves = report(snapshot, bootstrap=bootstrap)
    for name in ("native3+R", "calibrated+R", "head653+R", "head1053+R", "refit+R", "report+R", PRIMARY):
        stats = summary["methods"][name]
        print(name, "covered at 100", curves[name]["covered"][100],
              "mean", round(stats["mean"], 3), "mean strict", round(stats["mean_strict"], 3))
    if bootstrap:
        for name, row in summary["paired"].items():
            for key, p in row.items():
                print(PRIMARY, "minus", name, key, round(p["gain"], 3), [round(t, 3) for t in p["interval"]])
    return snapshot


def refit(snapshot):
    from comparison import score
    from train_triage import train
    records = HERE / "records"
    check((records / "dev.bin").is_file(), "Extract the full reproduction archive before --refit")
    model, _ = train(records, records / "dev.bin", read(HERE / "config.json"))
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        write(out / "weights.json", model)
        exact = (out / "weights.json").read_bytes() == (HERE / "weights.json").read_bytes()
        predictions = score(records, records / "test.bin", model)
        write(out / "test.json", predictions)
        same = (out / "test.json").read_bytes() == (records / "predictions.json").read_bytes()
        print("Identical weights", exact, "identical scores and decisions", same)
        check(rebuild(records, out / "test.json") == snapshot, "The refit changed the snapshot")
    rows = lines(records / "test-inputs.jsonl")
    queue = plan(rows, load_views(rows, records / "test.bin", model["views"]), model, read(records / "projects.json"), 2 * len(rows))
    for request, position in zip(queue, snapshot["orders"][PRIMARY], strict=True):
        check(request["id"] == rows[position // 2]["id"] and request["position"] == 1 + position % 2,
              "Queue mismatch")
    print("All score orders, per-issue decisions and the full request queue verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    validate(HERE)
    saved = replay(args.bootstrap)
    if args.refit:
        refit(saved)
