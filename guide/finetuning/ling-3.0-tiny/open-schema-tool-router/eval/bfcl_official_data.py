#!/usr/bin/env python3
"""
bfcl_official_data.py - Convert OFFICIAL bfcl-eval (BFCL v4) single-turn data into our eval case format.

Output rows: {id, category (internal 5-way + 'relevance'), official_category, messages, tools (OpenAI schema),
              raw_functions, ground_truth}
  * Non-live 1,240 : simple_python(400) multiple(200) parallel(200) parallel_multiple(200) irrelevance(240)
  * Live (Python)  : live_simple(258) live_multiple(1053) live_parallel(16) live_parallel_multiple(24)
                     live_irrelevance(884) live_relevance(16)   -> SEALED test, never used for data decisions
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema_utils import normalize_tool_to_openai  # noqa: E402

NONLIVE = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LIVE = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"]
INTERNAL_CAT = {
    "simple_python": "simple", "multiple": "multiple", "parallel": "parallel",
    "parallel_multiple": "parallel_multiple", "irrelevance": "irrelevance",
    "live_simple": "simple", "live_multiple": "multiple", "live_parallel": "parallel",
    "live_parallel_multiple": "parallel_multiple", "live_irrelevance": "irrelevance", "live_relevance": "relevance",
}


def ensure_extracted(wheel_or_dir: Path, dst: Path) -> Path:
    """Return the `bfcl_eval/data` directory, extracting the wheel if needed."""
    if wheel_or_dir.is_dir():
        d = wheel_or_dir
        return d if d.name == "data" else d / "bfcl_eval" / "data"
    data_dir = dst / "bfcl_eval" / "data"
    if not data_dir.exists():
        with zipfile.ZipFile(wheel_or_dir) as z:
            z.extractall(dst)
    return data_dir


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def convert(data_dir: Path, cats: List[str]) -> List[Dict[str, Any]]:
    out = []
    for cat in cats:
        qs = _read_jsonl(data_dir / f"BFCL_v4_{cat}.json")
        ap = data_dir / "possible_answer" / f"BFCL_v4_{cat}.json"
        ans = {r["id"]: r["ground_truth"] for r in _read_jsonl(ap)} if ap.exists() else {}
        for r in qs:
            q = r["question"]
            turns = q[0] if isinstance(q[0], list) else q
            msgs = [{"role": t["role"], "content": t["content"]} for t in turns]
            out.append(
                {
                    "id": r["id"],
                    "category": INTERNAL_CAT[cat],
                    "official_category": cat,
                    "messages": msgs,
                    "tools": [normalize_tool_to_openai(f) for f in r["function"]],
                    "raw_functions": r["function"],
                    "ground_truth": ans.get(r["id"], []),
                }
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", required=True, help="bfcl_eval-*.whl or an extracted dir")
    ap.add_argument("--extract-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    data_dir = ensure_extracted(Path(args.wheel), Path(args.extract_dir))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, cats in (("bfcl_v4_nonlive_1240.jsonl", NONLIVE), ("bfcl_v4_live_python_2251.jsonl", LIVE)):
        rows = convert(data_dir, cats)
        (out / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"[Official] {name}: {len(rows)} cases")
    print(f"[Official] data_dir={data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
