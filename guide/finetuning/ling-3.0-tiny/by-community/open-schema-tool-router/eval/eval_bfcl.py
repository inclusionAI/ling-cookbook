#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_bfcl.py - Fast FusedMoE BF16 Evaluator for Official BFCL v3 AST (Base or LoRA).
Includes:
  - Automatic resume from predictions.jsonl
  - Dedicated 16-sample bs=1 single-request gateway latency probe
  - Exact BFCL v3 AST scoring + Error-Driven root-cause diagnostic report
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = SCRIPT_DIR.parent / 'train'
for _p in (SCRIPT_DIR, TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bfcl_ast_eval import aggregate_diagnostic_report, load_bfcl_v3_cases, print_diagnostic_report
from fused_moe_patch import patch_ling3_fast_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", type=str, required=True)
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--no-merge-adapter", action="store_true", help="Keep PEFT adapter unmerged (slower at bs=1)")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--custom-cases-file", type=str, default=None, help="Optional BFCL-format JSONL (e.g. heldout_test_eval.jsonl)")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--per-category", type=int, default=0, help="0 = full 1,240 official BFCL v3")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--max-prompt-tokens", type=int, default=8192)
    ap.add_argument("--on-overlong", choices=["skip", "error"], default="skip",
                    help="prompt longer than --max-prompt-tokens: never truncate; skip it (it stays a missing "
                         "prediction, scored as a failure) or abort the run")
    ap.add_argument("--batch-token-budget", type=int, default=12288, help="max (batch_size x longest prompt) per batch")
    ap.add_argument("--skip-latency-probe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    if args.custom_cases_file:
        cases = [
            json.loads(line)
            for line in Path(args.custom_cases_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        cases = load_bfcl_v3_cases(args.cache_dir, per_category=args.per_category, seed=args.seed)

    done_map: Dict[str, Dict[str, Any]] = {}
    if pred_path.exists():
        bad_lines = []
        for ln, line in enumerate(pred_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_lines.append(ln)  # a killed run can leave the last line half-written; re-infer that case
                continue
            done_map[rec["id"]] = rec
        if bad_lines:
            print(f"[Eval] {len(bad_lines)} unparseable prediction line(s) ignored (will be re-inferred): {bad_lines[:5]}")
    remaining = [c for c in cases if c["id"] not in done_map]
    tag = "LoRA" if args.adapter else "Base"
    print(f"[Eval:{tag}] Total={len(cases)}, resumed={len(done_map)}, remaining={len(remaining)}, bs={args.batch_size}")

    bs1_probe_summary = None
    probe_file = out_dir / "bs1_latency_probe.json"
    if probe_file.exists():
        bs1_probe_summary = json.loads(probe_file.read_text(encoding="utf-8"))
    elif args.skip_latency_probe:
        bs1_probe_summary = {"skipped": True}

    if remaining or bs1_probe_summary is None:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        )
        if args.adapter:
            from peft import PeftModel

            print(f"[Eval:{tag}] Attaching LoRA adapter: {args.adapter}")
            model = PeftModel.from_pretrained(model, args.adapter)
            if not args.no_merge_adapter:
                print(f"[Eval:{tag}] Merging LoRA adapter into base BF16 weights (`merge_and_unload()`) for zero-overhead inference...")
                model = model.merge_and_unload()
        # Patch FusedMoE + FastLMHead AFTER merge_and_unload() for zero PEFT wrapper interaction
        patch_ling3_fast_all(model)
        model.eval()
        model.config.use_cache = True

        eos_ids = [tid for tid in [tokenizer.eos_token_id] if tid is not None]
        for tok_name in ("<|role_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_name)
            if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in eos_ids:
                eos_ids.append(tid)

        # 1. Honest bs=1 single-request gateway latency probe (stratified across categories)
        if bs1_probe_summary is None:
            by_cat_probe = {}
            for c in cases:
                by_cat_probe.setdefault(c["category"], []).append(c)
            probe_cases = []
            for cat_k in sorted(by_cat_probe.keys()):
                probe_cases.extend(by_cat_probe[cat_k][:4])
            probe_cases = probe_cases[:17]  # 1 warmup + up to 16 measured across all categories
            lats, toks = [], []
            probe_overlong = []
            for idx_p, pc in enumerate(probe_cases):
                prompt = tokenizer.apply_chat_template(
                    pc["messages"], tools=pc["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                if len(tokenizer.encode(prompt, add_special_tokens=False)) > args.max_prompt_tokens:
                    probe_overlong.append(pc["id"])
                    continue
                enc = tokenizer(prompt, return_tensors="pt")
                inputs = {k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                in_len = inputs["input_ids"].shape[1]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        eos_token_id=eos_ids or None,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if idx_p > 0:  # exclude 1st warmup request
                    lats.append(dt_ms)
                    toks.append(int(out_ids[0][in_len:].shape[0]))
            s_lats = sorted(lats)
            bs1_probe_summary = {
                "n_measured": len(s_lats),
                "n_skipped_overlong": len(probe_overlong),
                "skipped_overlong_ids": probe_overlong,
                "mean_ms": round(sum(s_lats) / len(s_lats), 1) if s_lats else 0.0,
                "p50_ms": round(s_lats[len(s_lats) // 2], 1) if s_lats else 0.0,
                "p95_ms": round(s_lats[min(int(len(s_lats) * 0.95), len(s_lats) - 1)], 1) if s_lats else 0.0,
                "mean_gen_tokens": round(sum(toks) / len(toks), 1) if toks else 0.0,
            }
            probe_file.write_text(json.dumps(bs1_probe_summary, indent=2), encoding="utf-8")
            print(f"[Eval:{tag}] Honest bs=1 latency probe: {bs1_probe_summary}")

        # 2. Batched inference over remaining cases (sorted by prompt length; token-budgeted batches so
        #    long BFCL-Live prompts never OOM). Over-long prompts are never truncated: they are skipped and
        #    left without a prediction, so the scorer counts them as failures instead of scoring a cut prompt.
        if remaining:
            rendered = []
            overlong = []
            for c in remaining:
                p = tokenizer.apply_chat_template(
                    c["messages"], tools=c["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                n_tok = len(tokenizer.encode(p, add_special_tokens=False))
                if n_tok > args.max_prompt_tokens:
                    overlong.append((c["id"], n_tok))
                    continue
                rendered.append((c, p, n_tok))
            if overlong:
                ids = ", ".join(f"{cid}({n})" for cid, n in overlong[:10])
                msg = (f"{len(overlong)} prompt(s) exceed max_prompt_tokens={args.max_prompt_tokens}: {ids}"
                       + (" ..." if len(overlong) > 10 else ""))
                if args.on_overlong == "error":
                    raise RuntimeError(msg)
                print(f"[Eval:{tag}][SKIP] {msg} -> no prediction written; scored as failures")
                (out_dir / "skipped_overlong.json").write_text(
                    json.dumps([{"id": cid, "prompt_tokens": n} for cid, n in overlong], indent=2), encoding="utf-8"
                )
            bs = max(1, int(args.batch_size))
            rendered.sort(key=lambda x: x[2])
            batches = []
            cur = []
            for item in rendered:
                # Force bs=1 for long prompts (>2,500 tokens) so eager MLA attention never OOMs at bs>=2
                if item[2] > 2500:
                    if cur:
                        batches.append(cur)
                        cur = []
                    batches.append([item])
                    continue
                cand = cur + [item]
                if cur and (len(cand) > bs or len(cand) * max(x[2] for x in cand) > args.batch_token_budget):
                    batches.append(cur)
                    cur = [item]
                else:
                    cur = cand
            if cur:
                batches.append(cur)

            done_cnt = 0
            n_to_run = len(rendered)
            t_all = time.perf_counter()
            next_log = 32
            oom_ids = []

            def _run_batch(prompts):
                enc = tokenizer(prompts, return_tensors="pt", padding=(len(prompts) > 1))
                inputs = {k: v.to(model.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                in_len = inputs["input_ids"].shape[1]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    out_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        eos_token_id=eos_ids or None,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                torch.cuda.synchronize()
                return out_ids, in_len, (time.perf_counter() - t0) * 1000.0

            def _emit(fout, chunk, out_ids, in_len, b_ms):
                per_ms = round(b_ms / len(chunk), 2)
                for r_i, (c, _, _) in enumerate(chunk):
                    gen = out_ids[r_i][in_len:]
                    valid_t = int((gen != tokenizer.pad_token_id).sum().item())
                    raw_txt = tokenizer.decode(gen, skip_special_tokens=True)
                    rec = {
                        "id": c["id"],
                        "category": c["category"],
                        "raw_output": raw_txt,
                        "latency_ms": per_ms,
                        "gen_tokens": max(1, valid_t),
                        "prompt_tokens": int(in_len),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_map[c["id"]] = rec
                fout.flush()

            def _progress():
                nonlocal next_log
                if n_to_run and (done_cnt >= next_log or done_cnt == n_to_run):
                    next_log = done_cnt + max(32, bs * 4)
                    el = time.perf_counter() - t_all
                    eta = (el / done_cnt) * (n_to_run - done_cnt)
                    print(f"[Eval:{tag}] {done_cnt}/{n_to_run} ({done_cnt/n_to_run*100:.1f}%) | elapsed={el/60:.1f}m | ETA={eta/60:.1f}m")

            def _tail_is_partial(p):
                if not p.exists() or p.stat().st_size == 0:
                    return False
                with p.open("rb") as f:
                    f.seek(-1, 2)
                    return f.read(1) != b"\n"

            with pred_path.open("a", encoding="utf-8") as fout:
                if _tail_is_partial(pred_path):
                    fout.write("\n")  # keep a half-written last line from swallowing the next record
                for chunk in batches:
                    is_long = len(chunk) == 1 and chunk[0][2] > 2500
                    if is_long:
                        gc.collect()
                        torch.cuda.empty_cache()
                    try:
                        out_ids, in_len, b_ms = _run_batch([x[1] for x in chunk])
                    except torch.OutOfMemoryError:
                        # Attention here is eager, so a batch costs B x H x L^2 float32: the longest Live prompts
                        # blow up at bs>1. Retry row by row instead of losing the whole run.
                        gc.collect()
                        torch.cuda.empty_cache()
                        print(f"[Eval:{tag}][OOM] batch of {len(chunk)} -> retrying one by one")
                        for item in chunk:
                            try:
                                o, il, ms = _run_batch([item[1]])
                                _emit(fout, [item], o, il, ms)
                            except torch.OutOfMemoryError:
                                gc.collect()
                                torch.cuda.empty_cache()
                                oom_ids.append(item[0]["id"])
                                print(f"[Eval:{tag}][OOM] {item[0]['id']} ({item[2]} prompt tokens) "
                                      f"-> no prediction; scored as a failure")
                            done_cnt += 1
                            _progress()
                        continue
                    _emit(fout, chunk, out_ids, in_len, b_ms)
                    if is_long:
                        del out_ids
                        torch.cuda.empty_cache()
                    done_cnt += len(chunk)
                    _progress()

            if oom_ids:
                (out_dir / "skipped_oom.json").write_text(
                    json.dumps([{"id": i} for i in oom_ids], indent=2), encoding="utf-8"
                )
                print(f"[Eval:{tag}][OOM] {len(oom_ids)} case(s) left without a prediction: {oom_ids[:10]}")

    ordered_preds = [done_map[c["id"]] for c in cases if c["id"] in done_map]
    report = aggregate_diagnostic_report(cases, ordered_preds, enable_thinking=False)
    report["bs1_honest_latency_probe"] = bs1_probe_summary
    (out_dir / "diagnostic_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_diagnostic_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
