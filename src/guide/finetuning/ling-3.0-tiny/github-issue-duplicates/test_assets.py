"""The release downloader validates content before exposing an asset."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fetch_assets


class AssetTests(unittest.TestCase):
    def test_checksum_and_layout(self):
        name = "round1-adapter_config.json"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(fetch_assets.FILES, {name: hashlib.sha256(b"{}").hexdigest()}),
            patch.object(fetch_assets, "urlopen") as request,
        ):
            path = Path(tmp) / "round1" / "adapter_config.json"
            request.return_value = io.BytesIO(b"bad")
            with self.assertRaises(ValueError):
                fetch_assets.fetch(Path(tmp), name)
            self.assertFalse(any(path.parent.iterdir()))
            request.return_value = io.BytesIO(b"{}")
            self.assertEqual(fetch_assets.fetch(Path(tmp), name), path)
            self.assertEqual(fetch_assets.fetch(Path(tmp), name), path)
            path.write_bytes(b"local")
            with self.assertRaises(ValueError):
                fetch_assets.fetch(Path(tmp), name)
            self.assertEqual(path.read_bytes(), b"local")
            self.assertEqual(request.call_count, 2)
