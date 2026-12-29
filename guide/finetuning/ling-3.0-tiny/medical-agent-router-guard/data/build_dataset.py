"""Compatibility launcher for the verified v1 snapshot. Run from any directory."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raise SystemExit(subprocess.call([sys.executable, str(root / "prepare.py"), "--local", str(root),
                                      *sys.argv[1:]], cwd=root))
