#!/usr/bin/env python3
"""Standalone CLI: Extract traceable JSONL + CSV records from any raw LaTeX table."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.data_prep import build_budgeted_inputs
from paper2data.fused_moe_patch import patch_ling3_fast_all
from paper2data.postprocess import backfill_group_predictions, export_records
from paper2data.prompts import SYSTEM_PROMPT, build_user_prompt
from paper2data.scanner import compute_table_hash, group_candidates, scan_latex_numeric_candidates


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract traceable experimental records from a raw LaTeX table.")
    ap.add_argument("--tex-file", type=Path, required=True, help="Path to raw LaTeX table file")
    ap.add_argument("--context-file", type=Path, default=None, help="Optional surrounding paper excerpt text file")
    ap.add_argument("--paper-id", type=str, default="external_paper")
    ap.add_argument("--table-id", type=str, default="external_table1")
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-user-tokens", type=int, default=1500)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--group-size", type=int, default=4)
    args = ap.parse_args()

    table_code = args.tex_file.read_text(encoding="utf-8")
    context_text = args.context_file.read_text(encoding="utf-8") if args.context_file else ""
    table_hash = compute_table_hash(table_code)

    candidates = scan_latex_numeric_candidates(table_code)
    print(f"[run_table] Scanned {len(candidates)} numeric candidates from {args.tex_file.name} (sha256={table_hash[:12]}...)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not candidates:
        review = [{"paper_id": args.paper_id, "table_id": args.table_id, "table_hash": table_hash, "issue": "zero_candidates"}]
        export_records([], review, args.out_dir, prefix=args.table_id)
        print("[run_table] Zero numeric candidates found; exported empty table with review notice.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": 0},
        trust_remote_code=True,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    patch_ling3_fast_all(model)
    model.eval()

    def count_tokens(txt: str) -> int:
        return len(tokenizer.encode(txt, add_special_tokens=False))

    groups = group_candidates(candidates, group_size=args.group_size)
    all_records: List[Dict[str, Any]] = []
    all_review: List[Dict[str, Any]] = []
    raw_traces: List[Dict[str, Any]] = []

    t0 = time.time()
    for g_idx, grp in enumerate(groups):
        ann_table, ctx_used, was_chunked, overflow_failed = build_budgeted_inputs(
            table_code, context_text, grp, count_tokens, max_user_tokens=args.max_user_tokens
        )
        user_prompt = build_user_prompt(ann_table, grp, ctx_used)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tokenizer(prompt_text, return_tensors="pt", return_token_type_ids=False).to("cuda")
        eos_ids = list(dict.fromkeys(tid for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|role_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")) if tid is not None))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
            )
        raw_resp = tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        bp = backfill_group_predictions(
            raw_response=raw_resp,
            paper_id=args.paper_id,
            table_id=args.table_id,
            table_code=table_code,
            target_candidates=grp,
            dataset_version="external_user_table",
        )
        all_records.extend(bp["records"])
        all_review.extend(bp["review_items"])
        raw_traces.append(
            {
                "group_index": g_idx,
                "target_candidates": [c.to_dict() for c in grp],
                "was_chunked": was_chunked,
                "overflow_failed": overflow_failed,
                "raw_response": raw_resp,
                "json_valid": bp["json_valid"],
            }
        )

    # Verify every source_matched record slices unmodified table_code identically
    for rec in all_records:
        if rec["status"].startswith("source_matched"):
            a, b = rec["char_span"]
            assert table_code[a:b] == rec["value_raw"]

    paths = export_records(all_records, all_review, args.out_dir, prefix=args.table_id)
    (args.out_dir / f"{args.table_id}_traces.json").write_text(
        json.dumps(raw_traces, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[run_table] Done in {time.time()-t0:.2f}s | groups={len(groups)} | "
        f"extracted={len(all_records)} | review_items={len(all_review)}"
    )
    for k, v in paths.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
