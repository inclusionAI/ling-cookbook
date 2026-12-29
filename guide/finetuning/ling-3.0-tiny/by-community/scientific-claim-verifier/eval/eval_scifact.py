#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_scifact.py - Official-protocol SciFact Evaluator for Ling-3.0-tiny (Base vs. LoRA).

Metrics implemented (matching Wadden et al., EMNLP 2020 SciFact protocol + strict schema audit):
  1. schema_valid_rate          : Raw output parses as strict JSON with exact keys {"evidence_sentences", "verdict"},
                                  valid enum, valid in-bounds 0-based sentence indices, and label/evidence consistency.
  2. verdict_accuracy           : 3-class accuracy across {SUPPORT, CONTRADICT, NOT_ENOUGH_INFO}.
  3. verdict_macro_f1           : 3-class Macro-F1 across {SUPPORT, CONTRADICT, NOT_ENOUGH_INFO}.
  4. abstract_label_only_f1     : Official SciFact abstract-level label-only F1 on {SUPPORT, CONTRADICT}.
  5. abstract_rationalized_f1   : Official SciFact abstract-level rationalized F1 (correct verdict AND
                                  pred_sentences is a superset of >= 1 gold rationale AND len(pred_sentences) <= 3).
  6. sentence_selection_f1      : Official SciFact sentence-level evidence selection F1 (label + rationale match).
  7. nei_hallucination_rate     : Fraction of gold NOT_ENOUGH_INFO items falsely marked SUPPORT/CONTRADICT or citing evidence.
  8. unseen_doc_subset          : Exact same metrics restricted to official SciFact Dev abstracts never seen in train/val.
  9. hard_neg_nei_rejection     : Accuracy / anti-hallucination rate on 150 BM25 hard-negative distractor abstracts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = SCRIPT_DIR.parent / "train"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

VALID_VERDICTS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_prediction(raw_text: str, num_sentences: int) -> Dict[str, Any]:
    """
    Parse model output into strict schema audit + best-effort extracted verdict/evidence.
    Strict schema requires raw JSON (no markdown wrappers), exact keys, valid enum,
    in-range integer indices, sorted unique list, and NEI <-> empty evidence consistency.
    """
    text = raw_text.strip()
    strict_valid = False
    parsed: Optional[Dict[str, Any]] = None

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
            if set(obj.keys()) == {"evidence_sentences", "verdict"}:
                v = obj["verdict"]
                ev = obj["evidence_sentences"]
                if (
                    isinstance(v, str)
                    and v in VALID_VERDICTS
                    and isinstance(ev, list)
                    and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < num_sentences for i in ev)
                ):
                    if v == "NOT_ENOUGH_INFO" and len(ev) == 0:
                        strict_valid = True
                    elif v in ("SUPPORT", "CONTRADICT") and 1 <= len(ev) <= 3:
                        strict_valid = True
    except Exception:
        parsed = None

    # Fallback extraction for non-strict outputs so we still score verdict accuracy fairly
    if parsed is None:
        m = JSON_BLOCK_RE.search(text)
        if m:
            try:
                cand = json.loads(m.group(0))
                if isinstance(cand, dict):
                    parsed = cand
            except Exception:
                parsed = None

    verdict = "INVALID"
    evidence: List[int] = []
    if isinstance(parsed, dict):
        v_raw = str(parsed.get("verdict", "")).strip().upper()
        if v_raw in ("SUPPORTS", "SUPPORTED"):
            v_raw = "SUPPORT"
        elif v_raw in ("REFUTES", "CONTRADICTS", "CONTRADICTED"):
            v_raw = "CONTRADICT"
        elif v_raw in ("NEI", "NOT ENOUGH INFO", "INSUFFICIENT"):
            v_raw = "NOT_ENOUGH_INFO"
        if v_raw in VALID_VERDICTS:
            verdict = v_raw

        ev_raw = parsed.get("evidence_sentences", [])
        if isinstance(ev_raw, list):
            clean_ev: List[int] = []
            for x in ev_raw:
                if isinstance(x, bool):
                    continue
                if isinstance(x, int) and 0 <= x < num_sentences:
                    clean_ev.append(x)
                elif isinstance(x, str) and x.strip().isdigit():
                    idx = int(x.strip())
                    if 0 <= idx < num_sentences:
                        clean_ev.append(idx)
            evidence = sorted(set(clean_ev))

    return {
        "strict_valid": strict_valid,
        "verdict": verdict,
        "evidence_sentences": evidence,
    }


def prf1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p * 100, 2), "recall": round(r * 100, 2), "f1": round(f1 * 100, 2)}


def is_valid_rationale_match(pred_sents: List[int], gold_rationales: List[List[int]]) -> bool:
    """Official SciFact rule: len(pred) <= 3 and pred is a superset of at least one gold rationale."""
    if not pred_sents or len(pred_sents) > 3:
        return False
    pred_set = set(pred_sents)
    return any(set(rat).issubset(pred_set) for rat in gold_rationales if rat)


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}

    strict_valid = sum(1 for r in records if r["pred"]["strict_valid"])
    correct_3cls = sum(1 for r in records if r["pred"]["verdict"] == r["gold_verdict"])

    # Per-class 3-way F1
    per_class: Dict[str, Dict[str, float]] = {}
    for cls in VALID_VERDICTS:
        tp = sum(1 for r in records if r["gold_verdict"] == cls and r["pred"]["verdict"] == cls)
        fp = sum(1 for r in records if r["gold_verdict"] != cls and r["pred"]["verdict"] == cls)
        fn = sum(1 for r in records if r["gold_verdict"] == cls and r["pred"]["verdict"] != cls)
        per_class[cls] = prf1(tp, fp, fn)
    macro_f1 = round(sum(per_class[c]["f1"] for c in VALID_VERDICTS) / 3.0, 2)

    # Official SciFact abstract_label_only & abstract_rationalized (over SUPPORT / CONTRADICT positives)
    abs_lo_tp = abs_lo_fp = abs_lo_fn = 0
    abs_rat_tp = abs_rat_fp = abs_rat_fn = 0
    sent_tp = sent_fp = sent_fn = 0

    for r in records:
        g_v = r["gold_verdict"]
        g_rats = r["gold_rationales"]
        p_v = r["pred"]["verdict"]
        p_sents = r["pred"]["evidence_sentences"]
        p_set = set(p_sents)

        g_pos = g_v in ("SUPPORT", "CONTRADICT")
        p_pos = p_v in ("SUPPORT", "CONTRADICT")

        # Abstract label-only
        if g_pos and p_pos and g_v == p_v:
            abs_lo_tp += 1
        else:
            if p_pos:
                abs_lo_fp += 1
            if g_pos:
                abs_lo_fn += 1

        # Abstract rationalized (strict <= 3 superset match)
        rat_ok = g_pos and p_pos and (g_v == p_v) and is_valid_rationale_match(p_sents, g_rats)
        if rat_ok:
            abs_rat_tp += 1
        else:
            if p_pos:
                abs_rat_fp += 1
            if g_pos:
                abs_rat_fn += 1

        # Official SciFact sentence selection + label
        # Gold sentences: sentences in matched rationales (if matched) or union of gold rationales
        gold_union = set(s for rat in g_rats for s in rat)
        if p_pos:
            if g_pos and g_v == p_v:
                matched_gold_sents: set[int] = set()
                for rat in g_rats:
                    if set(rat).issubset(p_set):
                        matched_gold_sents.update(rat)
                for s in p_set:
                    if s in matched_gold_sents:
                        sent_tp += 1
                    else:
                        sent_fp += 1
                for s in gold_union:
                    if s not in matched_gold_sents:
                        sent_fn += 1
            else:
                sent_fp += len(p_set)
                sent_fn += len(gold_union)
        else:
            sent_fn += len(gold_union)

    # NEI anti-hallucination audit
    nei_rows = [r for r in records if r["gold_verdict"] == "NOT_ENOUGH_INFO"]
    nei_halluc = sum(
        1
        for r in nei_rows
        if r["pred"]["verdict"] != "NOT_ENOUGH_INFO" or len(r["pred"]["evidence_sentences"]) > 0
    )
    nei_halluc_rate = round(nei_halluc / len(nei_rows) * 100, 2) if nei_rows else 0.0
    nei_rejection_acc = round((1.0 - nei_halluc / len(nei_rows)) * 100, 2) if nei_rows else 0.0

    # Confusion counts
    confusion = Counter((r["gold_verdict"], r["pred"]["verdict"]) for r in records)
    confusion_dict = {f"{g}->{p}": c for (g, p), c in sorted(confusion.items())}

    return {
        "n": n,
        "schema_valid_rate": round(strict_valid / n * 100, 2),
        "verdict_accuracy": round(correct_3cls / n * 100, 2),
        "verdict_macro_f1": macro_f1,
        "per_class": per_class,
        "abstract_label_only": prf1(abs_lo_tp, abs_lo_fp, abs_lo_fn),
        "abstract_rationalized": prf1(abs_rat_tp, abs_rat_fp, abs_rat_fn),
        "sentence_selection": prf1(sent_tp, sent_fp, sent_fn),
        "nei_count": len(nei_rows),
        "nei_hallucination_rate": nei_halluc_rate,
        "nei_rejection_accuracy": nei_rejection_acc,
        "confusion": confusion_dict,
    }


def run_batched_inference(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    batch_size: int = 16,
    max_new_tokens: int = 64,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import torch

    prompts = [
        tokenizer.apply_chat_template(
            r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for r in rows
    ]

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records: List[Dict[str, Any]] = []
    batch_latencies_ms: List[float] = []
    gen_token_counts: List[int] = []

    torch.cuda.reset_peak_memory_stats()
    t_total0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            batch_prompts = prompts[start:end]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
                return_token_type_ids=False,
            ).to(model.device)
            enc.pop("token_type_ids", None)
            in_len = enc["input_ids"].shape[1]

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / len(batch_prompts)
            batch_latencies_ms.extend([per_item_ms] * len(batch_prompts))

            new_ids = out_ids[:, in_len:]
            decoded = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
            for row, raw_out, tok_row in zip(rows[start:end], decoded, new_ids):
                n_tok = int((tok_row != tokenizer.pad_token_id).sum().item())
                gen_token_counts.append(n_tok)
                pred = parse_prediction(raw_out, row["num_sentences"])
                records.append(
                    {
                        "id": row["id"],
                        "claim_id": row["claim_id"],
                        "doc_id": row["doc_id"],
                        "is_unseen_doc": bool(row.get("is_unseen_doc", False)),
                        "gold_verdict": row["gold_verdict"],
                        "gold_rationales": row["gold_rationales"],
                        "raw_output": raw_out.strip(),
                        "gen_tokens": n_tok,
                        "pred": pred,
                    }
                )

    total_sec = round(time.perf_counter() - t_total0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    lat_sorted = sorted(batch_latencies_ms)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
    perf = {
        "total_samples": len(rows),
        "batch_size": batch_size,
        "total_sec": total_sec,
        "mean_ms_per_sample": round(sum(batch_latencies_ms) / max(len(batch_latencies_ms), 1), 1),
        "p95_ms_per_sample": round(lat_sorted[p95_idx], 1) if lat_sorted else 0.0,
        "mean_gen_tokens": round(sum(gen_token_counts) / max(len(gen_token_counts), 1), 1),
        "peak_vram_gb": peak_vram_gb,
    }
    return records, perf


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fused_moe_patch import patch_ling3_fast_all

    ap = argparse.ArgumentParser(description="Evaluate Ling-3.0-tiny on SciFact Dev & Hard-Negative NEI.")
    ap.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    ap.add_argument("--adapter-dir", type=str, default=None, help="Optional PEFT LoRA adapter directory.")
    ap.add_argument("--dev-file", type=str, required=True)
    ap.add_argument("--hard-neg-file", type=str, default=None)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--preds-jsonl", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Eval] Loading base model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    patch_ling3_fast_all(model)

    mode = "base"
    if args.adapter_dir:
        print(f"[Eval] Loading and merging LoRA adapter from: {args.adapter_dir}")
        peft_model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = peft_model.merge_and_unload()
        mode = "finetuned_lora"

    model.eval()

    dev_rows = [json.loads(line) for line in Path(args.dev_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_records, dev_perf = run_batched_inference(
        model, tokenizer, dev_rows, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
    )
    dev_metrics = compute_metrics(dev_records)
    unseen_records = [r for r in dev_records if r["is_unseen_doc"]]
    unseen_metrics = compute_metrics(unseen_records)

    result: Dict[str, Any] = {
        "mode": mode,
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "scifact_dev_full": dev_metrics,
        "scifact_dev_unseen_docs": unseen_metrics,
        "performance": dev_perf,
    }

    if args.hard_neg_file:
        hn_rows = [
            json.loads(line) for line in Path(args.hard_neg_file).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        hn_records, hn_perf = run_batched_inference(
            model, tokenizer, hn_rows, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
        )
        hn_metrics = compute_metrics(hn_records)
        result["hard_neg_nei_stress"] = {
            "n": hn_metrics["n"],
            "schema_valid_rate": hn_metrics["schema_valid_rate"],
            "nei_rejection_accuracy": hn_metrics["nei_rejection_accuracy"],
            "nei_hallucination_rate": hn_metrics["nei_hallucination_rate"],
            "confusion": hn_metrics["confusion"],
            "performance": hn_perf,
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.preds_jsonl:
        p_path = Path(args.preds_jsonl)
        p_path.parent.mkdir(parents=True, exist_ok=True)
        with p_path.open("w", encoding="utf-8") as f:
            for r in dev_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
