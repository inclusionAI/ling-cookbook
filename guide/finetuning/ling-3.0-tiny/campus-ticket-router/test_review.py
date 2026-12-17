"""Integrity and pairing checks. These tests require only the Python standard library."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from report import load_pairs
from review import check_training, contrast_summary, digest, install_bundle, read, score


class ReviewTests(unittest.TestCase):
    def test_saved_reports(self):
        summary, contrast = score(Path("results"))
        self.assertEqual(summary, json.loads(read("results/summary.json")))
        self.assertEqual(contrast, json.loads(read("results/contrast_summary.json")))

    def test_exact_replay(self):
        subprocess.run(
            [sys.executable, "review.py", "--replay", "results", "--exact"],
            check=True,
            capture_output=True,
        )
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            for name in ("predictions.jsonl", "contrast_predictions.jsonl"):
                (target / name).write_bytes(read(Path("results") / name))
            p = target / "predictions.jsonl"
            lines = p.read_text().splitlines()
            item = json.loads(lines[0])
            item["base_scores"] = [v + 1 for v in item["base_scores"]]
            lines[0] = json.dumps(item)
            p.write_text("\n".join(lines) + "\n")
            run = subprocess.run(
                [sys.executable, "review.py", "--replay", temp, "--exact"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("replay differs", run.stderr)

    def test_contrast_design(self):
        primary = set()
        for split in ("train", "valid", "test"):
            primary.update(
                json.loads(line)["text"] for line in read(f"data/{split}.jsonl").splitlines()
            )
        rows = load_pairs(
            Path("data/contrast.jsonl"), Path("results/contrast_predictions.jsonl"), contrast=True
        )
        self.assertEqual(len({r["text"] for r in rows}), 30)
        self.assertFalse(primary.intersection(r["text"] for r in rows))
        self.assertEqual(contrast_summary(rows)["pairs"], 15)
        for invalid in (rows[:-1], rows + rows[:2], [dict(r, pair=1) for r in rows]):
            with self.assertRaises(ValueError):
                contrast_summary(invalid)

    def test_checkpoint_selection(self):
        record = json.loads(read("results/training.json"))
        cfg = json.loads(read("config.json"))
        self.assertEqual(check_training(record, cfg), record["selected"])
        record["selected"] = next(r for r in record["epochs"] if r != record["selected"])
        with self.assertRaises(ValueError):
            check_training(record, cfg)

    def test_bundle_is_checked_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, target = root / "asset.zip", root / "adapter"
            files = {
                "adapters/adapter_config.json": b"{}",
                "adapters/adapters.safetensors": b"test",
            }
            with ZipFile(archive, "w") as z:
                for name, content in files.items():
                    z.writestr(name, content)
            manifest = {"sha256": "invalid", "files": {k: digest(v) for k, v in files.items()}}
            with self.assertRaises(ValueError):
                install_bundle(archive, target, manifest)
            self.assertFalse(target.exists())
            manifest["sha256"] = digest(archive.read_bytes())
            install_bundle(archive, target, manifest)
            with self.assertRaises(FileExistsError):
                install_bundle(archive, target, manifest)
            self.assertEqual((target / "adapters.safetensors").read_bytes(), b"test")
            manifest["files"]["adapters/adapter_config.json"] = "invalid"
            with self.assertRaises(ValueError):
                install_bundle(archive, root / "copy", manifest)
            self.assertFalse((root / "copy").exists())


if __name__ == "__main__":
    unittest.main()
