#!/usr/bin/env python3
"""Select best Model C checkpoint strictly by validation strict full-record micro-F1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-eval-dir", type=Path, required=True)
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--epochs", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--out-file", type=Path, required=True)
    args = ap.parse_args()

    candidates = []
    for ep in args.epochs:
        mp = args.val_eval_dir / f"C_v2_ep{ep}_val_metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        candidates.append(
            {
                "epoch": ep,
                "checkpoint_dir": str(args.ckpt_root / f"checkpoint-epoch{ep}"),
                "strict_f1": m["strict_full_record"]["f1"],
                "relaxed_f1": m["relaxed_full_record"]["f1"],
                "localization_f1": m["evidence_localization"]["f1"],
                "json_valid_rate": m["request_diagnostics"]["json_valid_rate"],
                "neg_group_fp_rate": m["request_diagnostics"]["negative_group_fp_rate"],
            }
        )

    assert candidates, "No validation checkpoint metrics found!"
    candidates.sort(key=lambda x: (x["strict_f1"], x["relaxed_f1"], x["localization_f1"]), reverse=True)
    best = candidates[0]
    out = {"best": best, "all_epochs": candidates}
    args.out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(best["checkpoint_dir"])


if __name__ == "__main__":
    main()
