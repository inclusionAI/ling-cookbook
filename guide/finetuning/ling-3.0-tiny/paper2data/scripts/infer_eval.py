#!/usr/bin/env python3
"""Deterministic inference, source-span backfill, and full evaluation runner for Paper2Data.

Supports Arms A (zero-shot base), B (few-shot base), C (LoRA fixed candidates),
and C_auto_scan (LoRA + standalone auto-scanned candidates), with resumable JSONL traces,
warmup, per-table median/P95 latency & peak VRAM reporting, and CSV/JSONL export.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.data_prep import DATASET_VERSION, file_sha256
from paper2data.evaluator import evaluate_predictions
from paper2data.fused_moe_patch import patch_ling3_fast_all
from paper2data.postprocess import backfill_group_predictions, export_records
from paper2data.prompts import SYSTEM_PROMPT
from paper2data.scanner import Candidate


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def build_chat_prompt(tokenizer, user_prompt: str, few_shot_examples: Optional[List[Dict[str, str]]]) -> str:
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": ex["user"]})
            messages.append({"role": "assistant", "content": ex["assistant"]})
    messages.append({"role": "user", "content": user_prompt})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def score_traces(
    requests: List[Dict[str, Any]],
    traces_by_id: Dict[str, Dict[str, Any]],
    tables_map: Dict[str, Dict[str, str]],
    gold_bundle: Dict[str, Any],
    out_dir: Path,
    arm_name: str,
    runtime_meta: Dict[str, Any],
) -> Dict[str, Any]:
    table_preds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    table_latencies: Dict[str, float] = collections.defaultdict(float)
    all_records: List[Dict[str, Any]] = []
    all_review_items: List[Dict[str, Any]] = []
    request_stats: List[Dict[str, Any]] = []

    for req in requests:
        rid = req["request_id"]
        tid = req["table_id"]
        pid = req["paper_id"]
        tr = traces_by_id[rid]
        table_code = tables_map[tid]["table_code"]

        cands = [
            Candidate(
                evidence_id=c["evidence_id"],
                value_raw=c["value_raw"],
                char_span=(int(c["char_span"][0]), int(c["char_span"][1])),
                source=c["source"],
            )
            for c in req["target_candidates"]
        ]

        bp = backfill_group_predictions(
            raw_response=tr["raw_response"],
            paper_id=pid,
            table_id=tid,
            table_code=table_code,
            target_candidates=cands,
            dataset_version=DATASET_VERSION,
        )

        table_preds[tid].extend(bp["records"])
        all_records.extend(bp["records"])
        all_review_items.extend(bp["review_items"])
        table_latencies[tid] += float(tr.get("latency_sec", 0.0))

        request_stats.append(
            {
                "request_id": rid,
                "table_id": tid,
                "json_valid": bp["json_valid"],
                "total_emitted_ids": bp["total_emitted_ids"],
                "invalid_id_count": bp["invalid_id_count"],
                "duplicate_id_count": bp["duplicate_id_count"],
                "unsupported_value_count": bp["unsupported_value_count"],
                "is_negative_group": bool(req["is_negative_group"]),
                "pred_count": len(bp["records"]),
            }
        )

    # Verify invariant: EVERY record marked source_matched* slices unmodified table_code identically!
    for rec in all_records:
        if rec["status"].startswith("source_matched"):
            a, b = rec["char_span"]
            assert tables_map[rec["table_id"]]["table_code"][a:b] == rec["value_raw"], (
                f"Source mismatch on {rec['table_id']} {rec['evidence_id']}"
            )

    dup_spans_map: Dict[str, Set[Tuple[int, int]]] = {
        tid: {(int(sp[0]), int(sp[1])) for sp in sps}
        for tid, sps in gold_bundle["table_dup_gold_spans"].items()
    }

    eval_res = evaluate_predictions(
        table_golds=gold_bundle["table_golds"],
        table_preds=table_preds,
        table_paper_map=gold_bundle["table_paper_map"],
        table_dup_gold_spans=dup_spans_map,
        request_stats=request_stats,
    )

    # Include zero-candidate tables with 0.0s latency so denominator matches all tables
    all_tids = sorted(gold_bundle["table_golds"].keys())
    per_table_lat = [table_latencies.get(tid, 0.0) for tid in all_tids]
    req_lats = [float(traces_by_id[r["request_id"]].get("latency_sec", 0.0)) for r in requests]
    input_toks = [int(traces_by_id[r["request_id"]].get("input_tokens", 0)) for r in requests]
    output_toks = [int(traces_by_id[r["request_id"]].get("output_tokens", 0)) for r in requests]
    max_new_cap = int(runtime_meta.get("max_new_tokens", 384))
    trunc_hits = sum(1 for ot in output_toks if ot >= max_new_cap - 2)
    invalid_and_trunc = sum(
        1
        for st in request_stats
        if (not st["json_valid"]) and int(traces_by_id[st["request_id"]].get("output_tokens", 0)) >= max_new_cap - 2
    )

    eval_res["arm"] = arm_name
    eval_res["runtime"] = {
        **runtime_meta,
        "requests_evaluated": len(requests),
        "tables_evaluated": len(all_tids),
        "total_exported_records": len(all_records),
        "review_queue_items": len(all_review_items),
        "per_table_latency_median_sec": round(statistics.median(per_table_lat), 3) if per_table_lat else 0.0,
        "per_table_latency_p95_sec": round(percentile(per_table_lat, 95), 3) if per_table_lat else 0.0,
        "per_table_latency_mean_sec": round(sum(per_table_lat) / max(len(per_table_lat), 1), 3),
        "per_request_latency_median_sec": round(statistics.median(req_lats), 3) if req_lats else 0.0,
        "per_request_latency_p95_sec": round(percentile(req_lats, 95), 3) if req_lats else 0.0,
        "input_tokens_median": round(statistics.median(input_toks), 1) if input_toks else 0.0,
        "input_tokens_max": max(input_toks) if input_toks else 0,
        "output_tokens_median": round(statistics.median(output_toks), 1) if output_toks else 0.0,
        "output_tokens_max": max(output_toks) if output_toks else 0,
        "max_new_tokens_truncation_count": trunc_hits,
        "max_new_tokens_truncation_rate": round(trunc_hits / max(len(requests), 1), 6),
        "invalid_json_at_truncation_count": invalid_and_trunc,
    }

    export_records(all_records, all_review_items, out_dir, prefix=arm_name)
    metrics_path = out_dir / f"{arm_name}_metrics.json"
    metrics_path.write_text(json.dumps(eval_res, ensure_ascii=False, indent=2), encoding="utf-8")
    return eval_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", type=str, required=True)
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--requests-file", type=Path, required=True)
    ap.add_argument("--tables-file", type=Path, required=True)
    ap.add_argument("--gold-file", type=Path, required=True)
    ap.add_argument("--few-shot-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--route", type=str, choices=["bf16_lora", "qlora_nf4"], default="bf16_lora")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--warmup-steps", type=int, default=2)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    requests = load_jsonl(args.requests_file)
    tables_map = json.loads(args.tables_file.read_text(encoding="utf-8"))
    gold_bundle = json.loads(args.gold_file.read_text(encoding="utf-8"))
    few_shot = json.loads(args.few_shot_file.read_text(encoding="utf-8")) if args.few_shot_file else None

    fingerprint = {
        "arm_name": args.arm_name,
        "model_dir": str(Path(args.model_dir).resolve()),
        "adapter": str(Path(args.adapter).resolve()) if args.adapter else None,
        "requests_sha256": file_sha256(args.requests_file),
        "few_shot_sha256": file_sha256(args.few_shot_file) if args.few_shot_file else None,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "route": args.route,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "enable_thinking": False,
        "decoding": "greedy (do_sample=False)",
    }
    fp_path = args.out_dir / f"{args.arm_name}_fingerprint.json"
    traces_path = args.out_dir / f"{args.arm_name}_traces.jsonl"
    traces_by_id: Dict[str, Dict[str, Any]] = {}
    if traces_path.exists():
        if not args.score_only and fp_path.exists():
            prev_fp = json.loads(fp_path.read_text(encoding="utf-8"))
            if prev_fp != fingerprint:
                raise RuntimeError(
                    f"Run fingerprint mismatch for {args.arm_name}! Refusing to resume stale traces.\n"
                    f"Previous: {prev_fp}\nCurrent : {fingerprint}"
                )
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                traces_by_id[obj["request_id"]] = obj
        print(f"[{args.arm_name}] Resuming: found {len(traces_by_id)}/{len(requests)} existing traces.", flush=True)
    if not args.score_only:
        fp_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")

    # Preserve previously measured GPU runtime metrics when re-scoring CPU-only (--score-only)
    prev_metrics_path = args.out_dir / f"{args.arm_name}_metrics.json"
    prev_runtime = {}
    if args.score_only and prev_metrics_path.exists():
        prev_runtime = json.loads(prev_metrics_path.read_text(encoding="utf-8")).get("runtime", {})

    runtime_meta: Dict[str, Any] = {
        **prev_runtime,
        "route": args.route,
        "adapter": args.adapter,
        "few_shot_file": str(args.few_shot_file) if args.few_shot_file else None,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "warmup_steps": args.warmup_steps,
        "enable_thinking": False,
        "decoding": "greedy (do_sample=False)",
        "run_fingerprint": fingerprint,
    }

    remaining = [r for r in requests if r["request_id"] not in traces_by_id]
    if remaining and not args.score_only:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.reset_peak_memory_stats()

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        if args.route == "bf16_lora":
            model = AutoModelForCausalLM.from_pretrained(
                args.model_dir,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                device_map={"": 0},
                trust_remote_code=True,
            )
            if args.adapter:
                model = PeftModel.from_pretrained(model, args.adapter)
                # Merge LoRA weights into BF16 base BEFORE FusedMoE patch (attention & shared_experts merged cleanly!)
                model = model.merge_and_unload()
            patch_ling3_fast_all(model)
            use_cache_flag = True
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model_dir,
                quantization_config=bnb_cfg,
                attn_implementation="eager",
                device_map={"": 0},
                trust_remote_code=True,
            )
            if args.adapter:
                model = PeftModel.from_pretrained(model, args.adapter)
            use_cache_flag = False

        model.eval()
        runtime_meta["gpu_name"] = torch.cuda.get_device_name(0)
        runtime_meta["use_cache"] = use_cache_flag

        eos_ids = [tid for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|role_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")) if tid is not None]
        eos_ids = list(dict.fromkeys(eos_ids))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
        runtime_meta["eos_token_ids"] = eos_ids
        runtime_meta["pad_token_id"] = pad_id

        # Warmup (excluded from timing stats)
        n_warm = min(args.warmup_steps, len(remaining))
        for w_idx in range(n_warm):
            wp = build_chat_prompt(tokenizer, remaining[w_idx]["user_prompt"], few_shot)
            w_enc = tokenizer(wp, return_tensors="pt", return_token_type_ids=False).to("cuda")
            with torch.no_grad():
                _ = model.generate(
                    **w_enc,
                    max_new_tokens=32,
                    do_sample=False,
                    use_cache=use_cache_flag,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t_run0 = time.time()
        batches_at_target_bs = 0
        batches_fallback_bs1 = 0
        with traces_path.open("a", encoding="utf-8") as fout:
            i = 0
            while i < len(remaining):
                bs = args.batch_size
                batch_reqs = remaining[i : i + bs]
                prompts = [build_chat_prompt(tokenizer, r["user_prompt"], few_shot) for r in batch_reqs]
                # Guard against OOM on very long prompts by dropping to bs=1
                enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False).to("cuda")
                if bs > 1 and enc["input_ids"].shape[1] > 2600:
                    batches_fallback_bs1 += 1
                    batch_reqs = remaining[i : i + 1]
                    prompts = [build_chat_prompt(tokenizer, batch_reqs[0]["user_prompt"], few_shot)]
                    enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False).to("cuda")
                else:
                    batches_at_target_bs += 1

                t_b0 = time.time()
                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        use_cache=use_cache_flag,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                    )
                torch.cuda.synchronize()
                dt = time.time() - t_b0
                per_item_dt = dt / len(batch_reqs)
                prompt_padded_len = int(enc["input_ids"].shape[1])

                for b_idx, r in enumerate(batch_reqs):
                    in_toks = int(enc["attention_mask"][b_idx].sum().item())
                    gen_ids = gen[b_idx][prompt_padded_len:]
                    # Strip trailing pad/eos tokens for accurate token count
                    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    out_toks = len(tokenizer.encode(raw_text, add_special_tokens=False))
                    tr = {
                        "request_id": r["request_id"],
                        "paper_id": r["paper_id"],
                        "table_id": r["table_id"],
                        "input_tokens": in_toks,
                        "output_tokens": out_toks,
                        "latency_sec": round(per_item_dt, 4),
                        "raw_response": raw_text,
                    }
                    traces_by_id[r["request_id"]] = tr
                    fout.write(json.dumps(tr, ensure_ascii=False) + "\n")
                fout.flush()
                i += len(batch_reqs)

                done_total = len(traces_by_id)
                if done_total % 40 == 0 or i >= len(remaining):
                    elapsed = time.time() - t_run0
                    rate = (i / max(elapsed, 1e-6))
                    eta = (len(remaining) - i) / max(rate, 1e-6)
                    print(
                        f"[{args.arm_name}] {done_total}/{len(requests)} done | "
                        f"{rate:.2f} req/s | ETA {eta:.0f}s | peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f}GB",
                        flush=True,
                    )

        runtime_meta["peak_vram_alloc_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        runtime_meta["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
        runtime_meta["generation_wall_sec"] = round(time.time() - t_run0, 2)
        runtime_meta["batches_at_target_bs"] = batches_at_target_bs
        runtime_meta["batches_fallback_bs1"] = batches_fallback_bs1

    eval_res = score_traces(
        requests=requests,
        traces_by_id=traces_by_id,
        tables_map=tables_map,
        gold_bundle=gold_bundle,
        out_dir=args.out_dir,
        arm_name=args.arm_name,
        runtime_meta=runtime_meta,
    )

    s = eval_res["strict_full_record"]
    rl = eval_res["relaxed_full_record"]
    ev = eval_res["evidence_grounded_full_record"]
    loc = eval_res["evidence_localization"]
    dup = eval_res["duplicate_value_localization"]
    diag = eval_res["request_diagnostics"]
    print(f"\n=== [{args.arm_name}] Evaluation Summary ===", flush=True)
    print(f"  Strict Full-Record F1       : {s['f1']*100:.2f}% (P={s['precision']*100:.2f}%, R={s['recall']*100:.2f}%, TP={s['tp']} FP={s['fp']} FN={s['fn']})", flush=True)
    print(f"  Relaxed Full-Record F1      : {rl['f1']*100:.2f}% (P={rl['precision']*100:.2f}%, R={rl['recall']*100:.2f}%)", flush=True)
    print(f"  Evidence-Grounded Full F1   : {ev['f1']*100:.2f}% (P={ev['precision']*100:.2f}%, R={ev['recall']*100:.2f}%)", flush=True)
    print(f"  Evidence Localization F1    : {loc['f1']*100:.2f}% (P={loc['precision']*100:.2f}%, R={loc['recall']*100:.2f}%)", flush=True)
    print(f"  Duplicate-Val Loc Recall    : {dup['recall']*100:.2f}% ({dup['hit']}/{dup['total']})", flush=True)
    print(f"  Paper Macro Strict F1       : {eval_res['paper_macro']['strict_f1_mean']*100:.2f}% ({eval_res['paper_macro']['n_papers']} papers)", flush=True)
    print(
        f"  JSON Valid: {diag.get('json_valid_rate',0)*100:.2f}% | "
        f"Invalid ID: {diag.get('invalid_id_rate',0)*100:.2f}% | "
        f"Neg-Group FP: {diag.get('negative_group_fp_rate',0)*100:.2f}%",
        flush=True,
    )
    print(
        f"  Per-Table Latency: median={eval_res['runtime']['per_table_latency_median_sec']}s, "
        f"P95={eval_res['runtime']['per_table_latency_p95_sec']}s | "
        f"Peak VRAM: {eval_res['runtime'].get('peak_vram_alloc_gb')}GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
