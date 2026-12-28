"""After hydration run python -B -S -m unittest test_setup in the tutorial directory."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import hydrate
import workspace


class Setup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_missing_file_then_retry_and_protect_existing_run(self):
        dst = self.folder / "run"
        with patch.object(workspace, "ROOT", self.folder):
            with self.assertRaisesRegex(FileNotFoundError, "hydrate.py"):
                workspace.build(dst)
            self.assertFalse(dst.exists())
        workspace.build(dst)
        self.assertFalse((dst / "rx/audit").exists())
        self.assertTrue((dst / "rx/data/sft.jsonl").is_file())
        with self.assertRaises(FileExistsError):
            workspace.build(dst)

    def test_scoring_failure_leaves_no_partial_workspace(self):
        dst = self.folder / "rescore"
        with (
            patch.object(workspace, "stage_scores", side_effect=ValueError("incomplete run")),
            self.assertRaises(ValueError),
        ):
            workspace.build(dst, self.folder)
        self.assertFalse(dst.exists())
        self.assertEqual(list(self.folder.iterdir()), [])
        workspace.build(dst)

    def test_loss_comparison_has_identical_inputs(self):
        a, b = self.folder / "orders", self.folder / "turn"
        workspace.build(a, development="orders")
        workspace.build(b, development="turn")
        left, right = [json.loads((d / "rx/config.json").read_bytes()) for d in (a, b)]
        self.assertEqual(left["turn_mix"], 0)
        self.assertEqual(right, dict(left, turn_mix=0.5))
        for name in ("rx/data/sft.jsonl", "rx/data/views.jsonl"):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
        self.assertEqual(len((a / "rx/data/sft.jsonl").read_bytes().splitlines()), 621)

    def test_short_response_then_retry(self):
        record = {"url": "https://example.invalid/assets.zip", "bytes": 4}
        with patch.object(hydrate, "sleep"), patch.object(hydrate, "urlopen") as read:
            read.side_effect = [io.BytesIO(b"ab"), TimeoutError(), io.BytesIO(b"abcd")]
            self.assertEqual(hydrate.download_bytes(record), b"abcd")
            self.assertEqual(read.call_count, 3)
            read.side_effect = [io.BytesIO(b"ab") for _ in range(3)]
            with self.assertRaisesRegex(ConnectionError, "2 of 4 bytes"):
                hydrate.download_bytes(record)

    def test_download_is_optional_and_checked_before_publication(self):
        raw = (workspace.ROOT / "rx/examples.jsonl").read_bytes()
        buf = io.BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr("examples.jsonl", raw)
        payload = buf.getvalue()
        record = {
            "source_prefix": "",
            "target_prefix": "rx/",
            "sha256": hydrate.checksum(payload),
            "files": {"rx/examples.jsonl": hydrate.checksum(raw)},
            "url": "https://example.invalid/archive.zip",
            "bytes": len(payload),
        }
        (self.folder / "assets.json").write_text(json.dumps({"pack.zip": record}), encoding="utf8")
        with patch.object(hydrate, "BASE", self.folder), patch.object(hydrate, "urlopen") as read:
            with self.assertRaises(FileNotFoundError):
                hydrate.install(self.folder)
            read.assert_not_called()
            read.return_value = io.BytesIO(b"X" + payload[1:])
            with self.assertRaises(ValueError):
                hydrate.install(self.folder, download=True)
            self.assertEqual(read.call_count, 1)
            self.assertFalse((self.folder / "pack.zip").exists())
            read.return_value = io.BytesIO(payload)
            self.assertEqual(hydrate.install(self.folder, download=True), 1)
            self.assertEqual(hydrate.install(self.folder), 0)
            dest = self.folder / "rx/examples.jsonl"
            self.assertEqual(dest.read_bytes(), raw)
            dest.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                hydrate.install(self.folder)
            self.assertEqual(dest.read_bytes(), b"changed")


if __name__ == "__main__":
    unittest.main()
