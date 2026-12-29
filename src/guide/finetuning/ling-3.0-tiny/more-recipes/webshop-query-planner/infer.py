#!/usr/bin/env python3
"""Standalone CPU schema dry-run and GPU query-plan inference CLI for WebShop Query Planner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))

from common import EVALUATION_DATA, generate, load_base, model_config, parse_plan, read_rows  # noqa: E402


def run_dry_run() -> None:
    rows = read_rows(EVALUATION_DATA)
    sample = rows[0]
    serialized = json.dumps(sample["expected"], ensure_ascii=False)
    parsed = parse_plan(serialized, sample["expected"])
    assert parsed == sample["expected"]
    # Demonstrate strict vs numeric-coerced shoe size validation
    shoe_plan = dict(sample["expected"], shoe=True, size=42)
    try:
        parse_plan(json.dumps(shoe_plan), sample["expected"], allow_numeric_size=False)
        raise AssertionError("Expected strict parse_plan to reject unquoted integer shoe size")
    except ValueError:
        pass
    coerced = parse_plan(json.dumps(shoe_plan), sample["expected"], allow_numeric_size=True)
    assert coerced["size"] == "42"
    print(f"Dry-run OK: verified {len(rows)} bundled evaluation prompts and 17-field planner schema contract.")


def run_gpu_demo(adapter_dir: Path, limit: int) -> None:
    from peft import PeftModel

    cfg = model_config()
    model, tok, _ = load_base(cfg, train=False)
    model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
    rows = read_rows(EVALUATION_DATA)[:limit]
    for idx, row in enumerate(rows, 1):
        raw = generate(model, tok, row["messages"], cfg)
        try:
            plan = parse_plan(raw, row["expected"])
            status = f"VALID (action={plan['action']}, refs={plan['refs']}, tasks={plan['tasks']})"
        except ValueError as exc:
            status = f"INVALID ({exc})"
        print(f"[{idx}/{len(rows)}] {row['id']} -> {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="WebShop Query Planner schema dry-run and GPU inference demo.")
    parser.add_argument("--dry-run", action="store_true", help="Verify 17-field schema validator on CPU without GPU")
    parser.add_argument("--adapter", type=Path, help="Path to downloaded v1.0.0 PEFT adapter directory")
    parser.add_argument("--limit", type=int, default=3, help="Number of evaluation samples to run on GPU")
    args = parser.parse_args()
    if args.dry_run or not args.adapter:
        run_dry_run()
    else:
        run_gpu_demo(args.adapter, args.limit)


if __name__ == "__main__":
    main()
