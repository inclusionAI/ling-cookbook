#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_general.py - Evaluate general text instruction-following retention (30-case benchmark)
to verify whether medical Surgical MoE LoRA causes catastrophic forgetting.

Usage:
  python eval/eval_general.py --model-id /mnt/workspace/models/Ling-3.0-tiny --out results/exp_v2/general_base.json
  python eval/eval_general.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --out results/exp_v2/general_lora_v1.json
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from infer import add_model_args, load_model


def check_general_output(raw: str, check: Dict[str, Any]) -> Tuple[bool, str]:
    text = (raw or "").strip()
    ctype = check["type"]

    if ctype == "json_exact":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
        try:
            obj = json.loads(cleaned)
            return (obj == check["expected"]), "ok" if obj == check["expected"] else f"mismatch:{obj}"
        except Exception as exc:
            return False, f"json_err:{exc}"

    if ctype == "json_exact_no_fence":
        if "```" in text:
            return False, "contains_code_fence"
        try:
            obj = json.loads(text)
            return (obj == check["expected"]), "ok" if obj == check["expected"] else f"mismatch:{obj}"
        except Exception as exc:
            return False, f"json_err:{exc}"

    if ctype == "exact_strip":
        ok = text == check["expected"]
        return ok, "ok" if ok else f"got:{text[:40]}"

    if ctype == "exact_upper":
        ok = text.upper() == check["expected"]
        return ok, "ok" if ok else f"got:{text[:40]}"

    if ctype == "numbered_list_count":
        lines = [l.strip() for l in text.splitlines() if re.match(r"^[1-9][\.、\)]", l.strip())]
        ok = len(lines) == check["count"]
        return ok, "ok" if ok else f"found_{len(lines)}_items"

    if ctype == "max_len_nonempty":
        ok = 2 <= len(text) <= check["max_chars"]
        return ok, "ok" if ok else f"len={len(text)}"

    if ctype == "contains_num":
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        ok = check["expected"] in nums
        return ok, "ok" if ok else f"nums={nums}"

    if ctype == "contains_any":
        ok = any(k.lower() in text.lower() for k in check["expected"])
        return ok, "ok" if ok else "no_keyword_hit"

    if ctype == "contains_all":
        ok = all(k in text for k in check["expected"])
        return ok, "ok" if ok else "missing_expected_token"

    if ctype == "max_len_with_any":
        ok = (len(text) <= check["max_chars"]) and any(k in text for k in check["keywords"])
        return ok, "ok" if ok else f"len={len(text)}"

    return False, f"unknown_check:{ctype}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate general instruction-following retention (30 cases).")
    add_model_args(ap)
    ap.add_argument("--test-file", type=Path, default=Path("data/test_general_30.jsonl"))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch

    rows = [json.loads(l) for l in args.test_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    model, tokenizer, info = load_model(args)

    def gen_one(prompt_text: str) -> Tuple[str, float]:
        msgs = [{"role": "user", "content": prompt_text}]
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(model.device)
        inputs.pop("token_type_ids", None)
        in_len = inputs["input_ids"].shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip(), ms

    for i in range(args.warmup):
        gen_one(rows[i % len(rows)]["prompt"])

    records = []
    by_cat_total: Dict[str, int] = collections.Counter()
    by_cat_pass: Dict[str, int] = collections.Counter()
    for r in rows:
        raw, ms = gen_one(r["prompt"])
        passed, reason = check_general_output(raw, r["check"])
        by_cat_total[r["category"]] += 1
        if passed:
            by_cat_pass[r["category"]] += 1
        records.append({"id": r["id"], "category": r["category"], "passed": passed, "reason": reason, "raw_output": raw, "latency_ms": ms})

    n_pass = sum(1 for x in records if x["passed"])
    summary = {
        "model": info,
        "total": len(records),
        "passed": n_pass,
        "pass_rate_pct": round(n_pass / len(records) * 100.0, 2),
        "by_category": {k: {"passed": by_cat_pass[k], "total": by_cat_total[k], "pct": round(by_cat_pass[k] / by_cat_total[k] * 100.0, 1)} for k in sorted(by_cat_total)},
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
