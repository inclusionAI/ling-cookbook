"""Cost-optimized (<1 hour) single-GPU A100-80GB closed-loop pipeline for Ling-Compress.

Key upgrades (from HANDOFF.md & local audits):
- Uses `strip_trailing_assistant` everywhere so public benchmark prompts keep their `user` turn.
- Uses `eval/metrics.py` (3-state confusion matrix, overclaim rate, All-Hop EM, micro token savings,
  word-boundary `safe_answer_survival`, strict raw-model vs system-fallback reporting).
- Removes bare mid-smoke `pip install` calls; logs environment, versions, and model revision.
- Writes every run to an isolated directory `outputs/runs/<run_id>/` (never overwrites history).
- Adds `--mode minimal` with explicit data manifest, total wall-clock budget, multi-step cache
  on/off parity check, real 1-step Trainer + optimizer + adapter save/reload parity preflight,
  and pure-pointer BF16 LoRA SFT (excluding 128 routed experts + freezing MoE routers).
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, TrainerCallback, TrainingArguments

from eval.baselines import bm25_select_blocks, format_baseline_json
from eval.metrics import (
    all_hop_exact_recall,
    compute_3state_metrics,
    micro_token_savings,
    position_bucket,
    safe_answer_survival,
    strip_trailing_assistant,
    verify_verbatim_excerpts,
)
from ling_compress.chunkers import chunk_document
from ling_compress.rewards import score_single_completion
from ling_compress.schema import parse_compressor_output, reconstruct_context
from train.common import (
    AssistantOnlyLossTrainer,
    LingHybridCache,
    apply_ling_chat_template,
    build_lora_config,
    check_causal_mask_integrity,
    freeze_moe_routers,
    load_jsonl,
    load_ling_model_and_tokenizer,
    pad_collate_fn,
    tokenize_assistant_only_example,
)


def collect_env_manifest(model_id: str) -> dict[str, Any]:
    pkgs = ("torch", "transformers", "peft", "accelerate", "datasets", "fla-core", "einops")
    versions: dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "MISSING"
    gpu_info: dict[str, Any] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "name": props.name,
                "total_gb": round(props.total_memory / 1e9, 2),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "model_id": model_id,
        "packages": versions,
        "gpu": gpu_info,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


class WallClockBudgetCallback(TrainerCallback):
    """Stop training gracefully when approaching total remaining wall-clock budget."""

    def __init__(self, max_minutes: float) -> None:
        self.max_seconds = max_minutes * 60.0
        self.start_time = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.monotonic() - self.start_time
        if elapsed >= self.max_seconds:
            print(
                f"\n[BudgetGuard] Reached {elapsed / 60.0:.1f} min budget at step {state.global_step}; "
                "stopping training gracefully to preserve adapter & run post-SFT eval.",
                flush=True,
            )
            control.should_training_stop = True
        return control


def _get_eos_ids(tokenizer: Any) -> list[int]:
    role_end = tokenizer.convert_tokens_to_ids("<|role_end|>")
    return list({i for i in (tokenizer.eos_token_id, role_end) if isinstance(i, int) and i >= 0})


def generate_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int = 320,
    max_input_tokens: int = 8192,
    use_hybrid_cache: bool = True,
) -> tuple[str, float, bool]:
    """Deterministic greedy generation (`enable_thinking=False`) with explicit hybrid cache loop.

    Returns `(reply_text, latency_ms, input_was_truncated)`.
    """
    prompt_msgs = strip_trailing_assistant(messages)
    prompt = apply_ling_chat_template(
        tokenizer,
        prompt_msgs,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    total_len = int(full_enc["input_ids"].shape[1])
    reserve = max_new_tokens + 16
    truncated = total_len > max(64, max_input_tokens - reserve)
    if truncated:
        return "", 0.0, True

    enc = full_enc.to("cuda")
    eos_ids = _get_eos_ids(tokenizer)
    eos_set = set(eos_ids)
    softmax_idx = getattr(model.config, "layer_group_size", 4) - 1
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.shape[1])

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen_ids: list[int] = []

    if use_hybrid_cache:
        cache = LingHybridCache(softmax_layer_idx=softmax_idx)
        pos_ids = torch.arange(seq_len, device="cuda", dtype=torch.long).unsqueeze(0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, position_ids=pos_ids, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for step in range(max_new_tokens):
                tok_id = int(next_tok.item())
                if tok_id in eos_set:
                    break
                gen_ids.append(tok_id)
                step_pos = torch.tensor([[seq_len + step]], device="cuda", dtype=torch.long)
                out = model(
                    input_ids=next_tok,
                    position_ids=step_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del out, cache
    else:
        cur_ids = input_ids
        out = None
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(max_new_tokens):
                out = model(input_ids=cur_ids, use_cache=False)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tok_id = int(next_tok.item())
                if tok_id in eos_set:
                    break
                gen_ids.append(tok_id)
                cur_ids = torch.cat([cur_ids, next_tok], dim=1)
        if out is not None:
            del out
        del cur_ids

    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return reply, latency_ms, False


def check_cache_parity(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Compare cached vs uncached greedy decode over the same fixed prefix."""
    msgs = [{"role": "user", "content": '只输出合法JSON：{"answer": 42, "ok": true}'}]
    r_uncached, ms_u, _ = generate_reply(model, tokenizer, msgs, max_new_tokens=32, use_hybrid_cache=False)
    r_cached, ms_c, _ = generate_reply(model, tokenizer, msgs, max_new_tokens=32, use_hybrid_cache=True)
    exact_match = r_uncached == r_cached
    return {
        "exact_match": exact_match,
        "uncached_reply": r_uncached,
        "cached_reply": r_cached,
        "uncached_ms": round(ms_u, 1),
        "cached_ms": round(ms_c, 1),
    }


def _tokenize_filter(
    tokenizer: Any,
    records: list[dict[str, Any]],
    max_seq_length: int,
) -> tuple[list[dict[str, list[int]]], int]:
    out: list[dict[str, list[int]]] = []
    dropped = 0
    for rec in records:
        ex = tokenize_assistant_only_example(
            tokenizer,
            rec["messages"],
            max_seq_length=max_seq_length,
            enable_thinking=False,
            drop_if_truncated=True,
        )
        if ex is None:
            dropped += 1
        else:
            out.append(ex)
    return out, dropped


def _record_gold_state(rec: dict[str, Any]) -> str:
    return str(rec.get("gold_state") or ("none" if rec.get("is_negative") else "high"))


def stratified_cap(
    records: list[dict[str, Any]],
    max_n: int,
    key_fn: Callable[[dict[str, Any]], Any],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically round-robin sample up to `max_n` records across strata."""
    if max_n <= 0 or len(records) <= max_n:
        return list(records)
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[key_fn(rec)].append(rec)
    rng = random.Random(seed)
    keys = sorted(buckets.keys(), key=lambda k: repr(k))
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[dict[str, Any]] = []
    idx = 0
    while len(chosen) < max_n:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                chosen.append(buckets[k][idx])
                added = True
                if len(chosen) >= max_n:
                    break
        if not added:
            break
        idx += 1
    return chosen


def stratified_cap_per_key(
    records: list[dict[str, Any]],
    max_per_key: int,
    key_fn: Callable[[dict[str, Any]], Any],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample up to `max_per_key` records from each stratum."""
    if max_per_key <= 0:
        return list(records)
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[key_fn(rec)].append(rec)
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for k in sorted(buckets.keys(), key=lambda x: repr(x)):
        items = list(buckets[k])
        rng.shuffle(items)
        chosen.extend(items[:max_per_key])
    return chosen


def _score_intrinsic_record(
    rec: dict[str, Any],
    reply: str,
    lat_ms: float,
    overlen: bool,
    prompt_mode: str,
) -> dict[str, Any]:
    blocks = chunk_document(rec["raw_text"], modality=rec["modality"])
    valid_ids = [b.block_id for b in blocks]
    block_tok_map = {b.block_id: b.approx_tokens for b in blocks}
    orig_tokens = sum(b.approx_tokens for b in blocks)
    gold_blocks = list(rec.get("gold_blocks", []))
    gold_state = _record_gold_state(rec)
    is_neg = gold_state == "none"

    parsed = parse_compressor_output(reply, valid_block_ids=valid_ids) if not overlen else None
    reward = (
        {"total": 0.0}
        if overlen
        else score_single_completion(
            reply,
            valid_ids,
            gold_blocks,
            is_neg,
            gold_state=gold_state,  # type: ignore[arg-type]
            block_token_counts=block_tok_map,
        )
    )

    pred_state: str | None = None
    pred_blocks: list[str] = []
    b_rec = b_pre = all_hop = 0.0
    verbatim_ok = False
    fallback = overlen
    reason = "overlength_input" if overlen else None
    raw_comp_tok = sys_comp_tok = orig_tokens

    if parsed is not None:
        if not parsed.is_schema_valid or parsed.output is None:
            fallback = True
            reason = "invalid_json" if not parsed.is_valid_json else "invalid_schema"
        elif parsed.all_blocks_oob:
            fallback = True
            reason = "all_blocks_out_of_bounds"
        else:
            out = parsed.output
            pred_state = out.relevance
            pred_blocks = parsed.valid_kept_blocks
            pred_set, gold_set = set(pred_blocks), set(gold_blocks)
            if not is_neg and gold_set:
                b_rec = len(pred_set & gold_set) / len(gold_set)
                b_pre = len(pred_set & gold_set) / max(1, len(pred_set))
            all_hop = all_hop_exact_recall(pred_blocks, gold_blocks, gold_state)
            verbatim_ok = verify_verbatim_excerpts(rec["raw_text"], blocks, pred_blocks)
            _, stats = reconstruct_context(blocks, out, mode=prompt_mode)  # type: ignore[arg-type]
            raw_comp_tok = sys_comp_tok = int(stats["compressed_tokens"])

    return {
        "id": rec["id"],
        "modality": rec["modality"],
        "length_bucket": rec.get("length_bucket", "?"),
        "position_bucket": position_bucket(gold_blocks, valid_ids),
        "gold_state": gold_state,
        "pred_state": pred_state,
        "is_negative": is_neg,
        "strict_json_only": bool(parsed and parsed.strict_json_only),
        "schema_valid": bool(parsed and parsed.is_schema_valid),
        "has_oob": bool(parsed and parsed.out_of_bounds_ids),
        "all_blocks_oob": bool(parsed and parsed.all_blocks_oob),
        "api_error": overlen,
        "fallback_to_raw": fallback,
        "fallback_reason": reason,
        "verbatim_ok": verbatim_ok,
        "block_recall": round(b_rec, 4),
        "block_precision": round(b_pre, 4),
        "all_hop_em": all_hop,
        "orig_tokens": orig_tokens,
        "raw_comp_tokens": raw_comp_tok,
        "sys_comp_tokens": sys_comp_tok,
        "reward_total": reward["total"],
        "raw_reply": reply,
        "latency_ms": round(lat_ms, 1),
    }


def _score_public_record(
    rec: dict[str, Any],
    reply: str,
    lat_ms: float,
    overlen: bool,
    prompt_mode: str,
) -> dict[str, Any]:
    blocks = chunk_document(rec["raw_text"], modality=rec["modality"])
    orig_tokens = sum(b.approx_tokens for b in blocks)
    parsed = parse_compressor_output(reply, valid_block_ids=rec["valid_block_ids"]) if not overlen else None
    fallback = (
        overlen
        or parsed is None
        or (not parsed.is_schema_valid)
        or parsed.output is None
        or parsed.all_blocks_oob
    )
    if not fallback and parsed is not None and parsed.output is not None:
        comp_text, stats = reconstruct_context(blocks, parsed.output, mode=prompt_mode)  # type: ignore[arg-type]
        raw_text_out = comp_text
        comp_tok = int(stats["compressed_tokens"])
    else:
        comp_text = rec["raw_text"]
        raw_text_out = ""
        comp_tok = orig_tokens

    gold_ans = rec.get("gold_answers", [])
    bench = rec.get("benchmark", "")
    raw_s = safe_answer_survival(raw_text_out, gold_ans, bench)
    sys_s = safe_answer_survival(comp_text, gold_ans, bench)
    return {
        "id": rec["id"],
        "subtask": rec.get("subtask", ""),
        "length_bucket": rec.get("length_bucket", ""),
        "gold_blocks": rec.get("gold_blocks", []),
        "orig_tokens": orig_tokens,
        "comp_tokens": comp_tok,
        "fallback": fallback,
        "strict_json": bool(parsed and parsed.strict_json_only),
        "raw_survival_pct": None if raw_s is None else 100.0 * raw_s,
        "sys_survival_pct": None if sys_s is None else 100.0 * sys_s,
        "raw_reply": reply,
        "latency_ms": lat_ms,
    }


def _agg_public_rows(rs: list[dict[str, Any]]) -> dict[str, Any]:
    sav = micro_token_savings([x["orig_tokens"] for x in rs], [x["comp_tokens"] for x in rs])
    raw_v = [x["raw_survival_pct"] for x in rs if x["raw_survival_pct"] is not None]
    sys_v = [x["sys_survival_pct"] for x in rs if x["sys_survival_pct"] is not None]
    return {
        "count": len(rs),
        "fallback_rate": round(100.0 * sum(x["fallback"] for x in rs) / max(1, len(rs)), 2),
        "raw_answer_survival_pct": round(statistics.mean(raw_v), 2) if raw_v else None,
        "system_answer_survival_pct": round(statistics.mean(sys_v), 2) if sys_v else None,
        "token_saved_pct": sav["token_saved_pct"],
        "effective_compression_ratio": sav["effective_compression_ratio"],
        "mean_latency_ms": round(statistics.mean(x["latency_ms"] for x in rs), 1) if rs else 0.0,
    }


def _pack_intrinsic_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mod[r["modality"]].append(r)
    return {
        "overall": compute_3state_metrics(rows),
        "by_modality": {k: compute_3state_metrics(v) for k, v in sorted(by_mod.items())},
    }


def evaluate_bm25_packs(
    tag: str,
    intrinsic_pack: list[dict[str, Any]],
    diag_pack: list[dict[str, Any]],
    ruler_pack: list[dict[str, Any]],
    longbench_pack: list[dict[str, Any]],
    run_dir: Path,
    prompt_mode: str = "pure_pointer",
    unseen_ood_pack: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run zero-GPU BM25 baseline on the exact same eval packs."""
    t0 = time.perf_counter()

    def _run_int(pack: list[dict[str, Any]], pred_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pred_path = run_dir / pred_name
        with pred_path.open("w", encoding="utf-8") as fout:
            for rec in pack:
                blocks = chunk_document(rec["raw_text"], modality=rec["modality"])
                ts = time.perf_counter()
                kept = bm25_select_blocks(rec.get("query", ""), blocks)
                reply = format_baseline_json(rec["modality"], kept)
                lat_ms = (time.perf_counter() - ts) * 1000.0
                row = _score_intrinsic_record(rec, reply, lat_ms, overlen=False, prompt_mode=prompt_mode)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
        return rows

    def _run_pub(pack: list[dict[str, Any]], label: str, pred_name: str) -> dict[str, Any]:
        if not pack:
            return {"overall": {}, "by_slice": {}}
        rows: list[dict[str, Any]] = []
        slices: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with (run_dir / pred_name).open("w", encoding="utf-8") as fout:
            for rec in pack:
                blocks = chunk_document(rec["raw_text"], modality=rec["modality"])
                ts = time.perf_counter()
                kept = bm25_select_blocks(rec.get("query", ""), blocks)
                reply = format_baseline_json(rec["modality"], kept)
                lat_ms = (time.perf_counter() - ts) * 1000.0
                r = _score_public_record(rec, reply, lat_ms, overlen=False, prompt_mode=prompt_mode)
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                rows.append(r)
                s_key = f"{rec['subtask']}@{rec['length_bucket']}" if label == "RULER" else rec["subtask"]
                slices[s_key].append(r)
        return {"overall": _agg_public_rows(rows), "by_slice": {k: _agg_public_rows(v) for k, v in sorted(slices.items())}}

    int_rows = _run_int(intrinsic_pack, f"{tag}_intrinsic_predictions.jsonl")
    diag_rows = _run_int(diag_pack, f"{tag}_diag9_predictions.jsonl") if diag_pack else []
    ood_rows = _run_int(unseen_ood_pack, f"{tag}_unseen_ood_predictions.jsonl") if unseen_ood_pack else []
    return {
        "tag": tag,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "intrinsic": _pack_intrinsic_summary(int_rows),
        "diag_9": _pack_intrinsic_summary(diag_rows) if diag_rows else {"overall": {}, "by_modality": {}},
        "ruler_4k8k": _run_pub(ruler_pack, "RULER", f"{tag}_ruler_predictions.jsonl"),
        "longbench": _run_pub(longbench_pack, "LongBench", f"{tag}_longbench_predictions.jsonl"),
        "unseen_ood": _pack_intrinsic_summary(ood_rows) if ood_rows else {"overall": {}, "by_modality": {}},
    }


def evaluate_packs(
    model: Any,
    tokenizer: Any,
    tag: str,
    intrinsic_pack: list[dict[str, Any]],
    diag_pack: list[dict[str, Any]],
    ruler_pack: list[dict[str, Any]],
    longbench_pack: list[dict[str, Any]],
    use_hybrid_cache: bool,
    max_input_tokens: int,
    run_dir: Path,
    prompt_mode: str = "pure_pointer",
    unseen_ood_pack: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run deterministic evaluation using `strip_trailing_assistant` and 3-state micro metrics."""
    model.eval()
    model.config.use_cache = use_hybrid_cache
    t0 = time.perf_counter()

    def eval_intrinsic(pack: list[dict[str, Any]], section: str, pred_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pred_path = run_dir / pred_name
        total = len(pack)
        with pred_path.open("w", encoding="utf-8") as fout:
            for idx, rec in enumerate(pack, start=1):
                reply, lat_ms, overlen = generate_reply(
                    model,
                    tokenizer,
                    rec["messages"],
                    max_new_tokens=320,
                    max_input_tokens=max_input_tokens,
                    use_hybrid_cache=use_hybrid_cache,
                )
                row = _score_intrinsic_record(rec, reply, lat_ms, overlen=overlen, prompt_mode=prompt_mode)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                if idx % 15 == 0 or idx == total:
                    print(f"[eval:{tag}:{section}] {idx}/{total} ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)
        return rows

    def eval_public(pack: list[dict[str, Any]], label: str, pred_name: str) -> dict[str, Any]:
        if not pack:
            return {"overall": {}, "by_slice": {}}
        rows: list[dict[str, Any]] = []
        slices: dict[str, list[dict[str, Any]]] = defaultdict(list)
        total = len(pack)
        with (run_dir / pred_name).open("w", encoding="utf-8") as fout:
            for idx, rec in enumerate(pack, start=1):
                reply, lat_ms, overlen = generate_reply(
                    model,
                    tokenizer,
                    rec["messages"],
                    max_new_tokens=320,
                    max_input_tokens=max_input_tokens,
                    use_hybrid_cache=use_hybrid_cache,
                )
                r = _score_public_record(rec, reply, lat_ms, overlen=overlen, prompt_mode=prompt_mode)
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                rows.append(r)
                s_key = f"{rec['subtask']}@{rec['length_bucket']}" if label == "RULER" else rec["subtask"]
                slices[s_key].append(r)
                if idx % 15 == 0 or idx == total:
                    print(f"[eval:{tag}:{label}] {idx}/{total} ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)
        return {"overall": _agg_public_rows(rows), "by_slice": {k: _agg_public_rows(v) for k, v in sorted(slices.items())}}

    int_rows = eval_intrinsic(intrinsic_pack, "intrinsic", f"{tag}_intrinsic_predictions.jsonl")
    diag_rows = eval_intrinsic(diag_pack, "diag_9", f"{tag}_diag9_predictions.jsonl") if diag_pack else []
    ood_rows = (
        eval_intrinsic(unseen_ood_pack, "unseen_ood", f"{tag}_unseen_ood_predictions.jsonl")
        if unseen_ood_pack
        else []
    )

    return {
        "tag": tag,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "intrinsic": _pack_intrinsic_summary(int_rows),
        "diag_9": _pack_intrinsic_summary(diag_rows) if diag_rows else {"overall": {}, "by_modality": {}},
        "ruler_4k8k": eval_public(ruler_pack, "RULER", f"{tag}_ruler_predictions.jsonl"),
        "longbench": eval_public(longbench_pack, "LongBench", f"{tag}_longbench_predictions.jsonl"),
        "unseen_ood": _pack_intrinsic_summary(ood_rows) if ood_rows else {"overall": {}, "by_modality": {}},
    }


def write_comparison_markdown(
    bm25: dict[str, Any],
    base: dict[str, Any],
    sft: dict[str, Any],
    out_path: Path,
) -> str:
    def delta(a: float, b: float, suffix: str = "%") -> str:
        d = b - a
        return f"{'+' if d >= 0 else ''}{d:.2f}{suffix}"

    def _fmt_pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.2f}%"

    def _intrinsic_table(title: str, m_bm: dict[str, Any], m_b: dict[str, Any], m_s: dict[str, Any]) -> list[str]:
        if not m_b or not m_s:
            return []
        psf_bm = m_bm.get("per_state_f1", {})
        psf_b = m_b.get("per_state_f1", {})
        psf_s = m_s.get("per_state_f1", {})
        rows = [
            f"## {title}",
            "",
            "### 底线守门指标（Contract & Lossless Guardrails）",
            "",
            "| 指标 | BM25 基线 | `Ling-3.0-tiny` 基座 | **SFT 微调版** | Δ (SFT−Base) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Strict JSON% | {m_bm['strict_json_rate']}% | {m_b['strict_json_rate']}% | **{m_s['strict_json_rate']}%** | {delta(m_b['strict_json_rate'], m_s['strict_json_rate'])} |",
            f"| Fallback% (越界/破损/超长) | {m_bm['fallback_rate']}% | {m_b['fallback_rate']}% | **{m_s['fallback_rate']}%** | {delta(m_b['fallback_rate'], m_s['fallback_rate'])} |",
            f"| Verbatim Byte-Exact% | {m_bm['verbatim_rate']}% | {m_b['verbatim_rate']}% | **{m_s['verbatim_rate']}%** | {delta(m_b['verbatim_rate'], m_s['verbatim_rate'])} |",
            "",
            "### 核心能力指标（Core Capability Metrics）",
            "",
            "| 指标 | BM25 基线 | `Ling-3.0-tiny` 基座 | **SFT 微调版** | Δ (SFT−Base) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Block Recall% | {m_bm['block_recall']}% | {m_b['block_recall']}% | **{m_s['block_recall']}%** | {delta(m_b['block_recall'], m_s['block_recall'])} |",
            f"| All-Hop Exact Match% | {m_bm['all_hop_em']}% | {m_b['all_hop_em']}% | **{m_s['all_hop_em']}%** | {delta(m_b['all_hop_em'], m_s['all_hop_em'])} |",
            f"| 3-State Macro F1% | {m_bm['state_macro_f1']}% | {m_b['state_macro_f1']}% | **{m_s['state_macro_f1']}%** | {delta(m_b['state_macro_f1'], m_s['state_macro_f1'])} |",
            f"| State F1 — `high` | {psf_bm.get('high', 0.0)}% | {psf_b.get('high', 0.0)}% | **{psf_s.get('high', 0.0)}%** | {delta(psf_b.get('high', 0.0), psf_s.get('high', 0.0))} |",
            f"| State F1 — `partial` | {psf_bm.get('partial', 0.0)}% | {psf_b.get('partial', 0.0)}% | **{psf_s.get('partial', 0.0)}%** | {delta(psf_b.get('partial', 0.0), psf_s.get('partial', 0.0))} |",
            f"| State F1 — `none` (Refusal F1%) | {m_bm['refusal_f1']}% | {m_b['refusal_f1']}% | **{m_s['refusal_f1']}%** | {delta(m_b['refusal_f1'], m_s['refusal_f1'])} |",
            f"| Overclaim% (`partial`/`none`→`high`) | {m_bm['overclaim_rate']}% | {m_b['overclaim_rate']}% | **{m_s['overclaim_rate']}%** | {delta(m_b['overclaim_rate'], m_s['overclaim_rate'])} |",
            f"| System Micro Token Saved% | {m_bm['system']['token_saved_pct']}% | {m_b['system']['token_saved_pct']}% | **{m_s['system']['token_saved_pct']}%** | {delta(m_b['system']['token_saved_pct'], m_s['system']['token_saved_pct'])} |",
            f"| Mean Reward | {m_bm['mean_reward']} | {m_b['mean_reward']} | **{m_s['mean_reward']}** | {delta(m_b['mean_reward'], m_s['mean_reward'], '')} |",
            "",
        ]
        return rows

    def _modality_table(title: str, bm_by_m: dict[str, Any], b_by_m: dict[str, Any], s_by_m: dict[str, Any]) -> list[str]:
        mods = sorted(set(bm_by_m) | set(b_by_m) | set(s_by_m))
        if not mods:
            return []
        rows = [
            f"### {title}",
            "",
            "| 模态 | 样本数 | All-Hop EM% (Base→**SFT**) | 3-State F1% (Base→**SFT**) | Refusal F1% (Base→**SFT**) | Overclaim% (Base→**SFT**) | Token Saved% (Base→**SFT**) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mod in mods:
            mb = b_by_m.get(mod, {})
            ms = s_by_m.get(mod, {})
            if not mb or not ms:
                continue
            rows.append(
                f"| `{mod}` | {int(ms.get('count', 0))} "
                f"| {mb['all_hop_em']}% → **{ms['all_hop_em']}%** "
                f"| {mb['state_macro_f1']}% → **{ms['state_macro_f1']}%** "
                f"| {mb['refusal_f1']}% → **{ms['refusal_f1']}%** "
                f"| {mb['overclaim_rate']}% → **{ms['overclaim_rate']}%** "
                f"| {mb['system']['token_saved_pct']}% → **{ms['system']['token_saved_pct']}%** |"
            )
        rows.append("")
        return rows

    def _public_table(title: str, key: str) -> list[str]:
        s_bm = bm25.get(key, {}).get("by_slice", {})
        s_b = base.get(key, {}).get("by_slice", {})
        s_s = sft.get(key, {}).get("by_slice", {})
        all_slices = sorted(set(s_bm) | set(s_b) | set(s_s))
        if not all_slices:
            return []
        out = [
            f"## {title}",
            "",
            "| 切片 | BM25 Raw Survival (Saved%) | Base Raw Survival (Saved%) | **SFT Raw Survival (Saved%)** | SFT Fallback% |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for sk in all_slices:
            r0, r1, r2 = s_bm.get(sk, {}), s_b.get(sk, {}), s_s.get(sk, {})
            out.append(
                f"| `{sk}` | {_fmt_pct(r0.get('raw_answer_survival_pct'))} ({_fmt_pct(r0.get('token_saved_pct'))}) "
                f"| {_fmt_pct(r1.get('raw_answer_survival_pct'))} ({_fmt_pct(r1.get('token_saved_pct'))}) "
                f"| **{_fmt_pct(r2.get('raw_answer_survival_pct'))} ({_fmt_pct(r2.get('token_saved_pct'))})** "
                f"| {_fmt_pct(r2.get('fallback_rate'))} |"
            )
        o0 = bm25.get(key, {}).get("overall", {})
        o1 = base.get(key, {}).get("overall", {})
        o2 = sft.get(key, {}).get("overall", {})
        if o2:
            out.append(
                f"| **Overall** | {_fmt_pct(o0.get('raw_answer_survival_pct'))} ({_fmt_pct(o0.get('token_saved_pct'))}) "
                f"| {_fmt_pct(o1.get('raw_answer_survival_pct'))} ({_fmt_pct(o1.get('token_saved_pct'))}) "
                f"| **{_fmt_pct(o2.get('raw_answer_survival_pct'))} ({_fmt_pct(o2.get('token_saved_pct'))})** "
                f"| {_fmt_pct(o2.get('fallback_rate'))} |"
            )
        out.append("")
        return out

    lines = ["# Ling-Compress 闭环微调对比报告（BM25 vs Base vs Pure-Pointer BF16 LoRA SFT）", ""]
    lines.extend(
        _intrinsic_table(
            "1. 留出测试集（主指标）",
            bm25["intrinsic"]["overall"],
            base["intrinsic"]["overall"],
            sft["intrinsic"]["overall"],
        )
    )
    lines.extend(
        _modality_table(
            "留出测试集分模态拆解（Base → SFT）",
            bm25["intrinsic"].get("by_modality", {}),
            base["intrinsic"].get("by_modality", {}),
            sft["intrinsic"].get("by_modality", {}),
        )
    )
    lines.extend(
        _intrinsic_table(
            "2. 3 态诊断集 `diag_9`（独立 Sanity Check）",
            bm25.get("diag_9", {}).get("overall", {}),
            base.get("diag_9", {}).get("overall", {}),
            sft.get("diag_9", {}).get("overall", {}),
        )
    )
    lines.extend(_public_table("3. RULER v2 4K/8K 外部基准", "ruler_4k8k"))
    lines.extend(_public_table("4. LongBench 抽样外部基准", "longbench"))
    if sft.get("unseen_ood", {}).get("overall"):
        lines.extend(
            _intrinsic_table(
                "5. Unseen-Schema & Unseen-Stack OOD 工具返回基准",
                bm25.get("unseen_ood", {}).get("overall", {}),
                base.get("unseen_ood", {}).get("overall", {}),
                sft.get("unseen_ood", {}).get("overall", {}),
            )
        )
        lines.extend(
            _modality_table(
                "Unseen OOD 分模态拆解（Base → SFT）",
                bm25.get("unseen_ood", {}).get("by_modality", {}),
                base.get("unseen_ood", {}).get("by_modality", {}),
                sft.get("unseen_ood", {}).get("by_modality", {}),
            )
        )
    md = "\n".join(lines)
    out_path.write_text(md, encoding="utf-8")
    return md


def _load_model(model_id: str, load_in_4bit: bool) -> tuple[Any, Any]:
    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        return load_ling_model_and_tokenizer(
            model_id,
            quantization_config=bnb_cfg,
            device_map="cuda",
            attn_implementation="eager",
        )
    return load_ling_model_and_tokenizer(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )


def run_smoke_test(model_id: str, run_dir: Path, load_in_4bit: bool = False) -> dict[str, Any]:
    """Environment, kernel, causal/cache parity, FWD+BWD speed, and 1-step Trainer+reload preflight."""
    run_dir.mkdir(parents=True, exist_ok=True)
    env_manifest = collect_env_manifest(model_id)
    env_manifest["load_in_4bit"] = load_in_4bit
    (run_dir / "env_manifest.json").write_text(json.dumps(env_manifest, indent=2), encoding="utf-8")

    model, tokenizer = _load_model(model_id, load_in_4bit=load_in_4bit)
    model.eval()
    causal_check = check_causal_mask_integrity(model, tokenizer)
    (run_dir / "causal_integrity.json").write_text(json.dumps(causal_check, indent=2), encoding="utf-8")
    print(f"Causal integrity check: {causal_check}", flush=True)
    if not causal_check["is_causal"]:
        raise RuntimeError(f"CAUSAL MASK LEAK DETECTED: {causal_check}")

    diag0_base_causal_loss: float | None = None
    diag_path = Path("data/diagnostic/diag_9.jsonl")
    if diag_path.exists():
        diag_rows = load_jsonl(diag_path)
        if diag_rows:
            ex0 = tokenize_assistant_only_example(
                tokenizer,
                diag_rows[0]["messages"],
                max_seq_length=4096,
                enable_thinking=False,
                drop_if_truncated=True,
            )
            if ex0 is not None:
                ids0 = torch.tensor([ex0["input_ids"]], device="cuda")
                mask0 = torch.tensor([ex0["attention_mask"]], device="cuda")
                lbls0 = torch.tensor([ex0["labels"]], device="cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    diag0_base_causal_loss = round(
                        float(
                            model(input_ids=ids0, attention_mask=mask0, labels=lbls0, use_cache=False).loss.item()
                        ),
                        6,
                    )
                print(f"diag0_base_causal_loss: {diag0_base_causal_loss}", flush=True)
                del ids0, mask0, lbls0

    parity = check_cache_parity(model, tokenizer)
    print(f"Cache parity check: {parity}", flush=True)

    model.config.use_cache = False
    if load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora_cfg, t_mods, _ = build_lora_config(
        model, r=32, lora_alpha=64, lora_dropout=0.05, include_fused_experts=False
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()
    frozen = freeze_moe_routers(peft_model)
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_pct = 100.0 * trainable_params / max(1, total_params)
    print(
        f"LoRA leaves ({len(t_mods)}): {t_mods} | frozen routers: {frozen} | "
        f"trainable={trainable_params:,} / {total_params:,} ({trainable_pct:.3f}%)",
        flush=True,
    )
    peft_model.print_trainable_parameters()

    timings: dict[str, Any] = {
        "load_in_4bit": load_in_4bit,
        "causal_integrity": causal_check,
        "diag0_base_causal_loss": diag0_base_causal_loss,
        "cache_parity": parity,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 4),
        "frozen_routers": frozen,
        "steps": {},
    }
    seq_lens = (4096, 6144) if load_in_4bit else (4096, 8192)
    for seq_len in seq_lens:
        for it in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            input_ids = torch.randint(100, 10000, (1, seq_len), device="cuda")
            labels = torch.full((1, seq_len), -100, device="cuda")
            labels[:, -150:] = input_ids[:, -150:]
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                backbone = peft_model.base_model.model.model
                lm_head = peft_model.base_model.model.lm_head
                hidden = backbone(input_ids=input_ids, use_cache=False)[0]
                sh_h = hidden[:, :-1, :].contiguous()
                sh_l = labels[:, 1:].contiguous()
                mask = sh_l != -100
                logits = lm_head(sh_h[mask]).float()
                loss = F.cross_entropy(logits, sh_l[mask])
            loss.backward()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 1e9
            peft_model.zero_grad(set_to_none=True)
            print(f"  seq={seq_len} iter={it}: {dt:.2f}s/sample | peak_vram={peak:.2f} GB", flush=True)
            if it == 2:
                timings["steps"][str(seq_len)] = {"sec_per_sample": round(dt, 2), "peak_gb": round(peak, 2)}
            del input_ids, labels, hidden, sh_h, sh_l, logits, loss
            gc.collect()
            torch.cuda.empty_cache()

    # Real 1-step AssistantOnlyLossTrainer + adapter save/unload/reload parity check
    smoke_adapter_dir = run_dir / "smoke_adapter"
    smoke_ckpt_dir = run_dir / "smoke_ckpt"
    trainer_step_ok = False
    reload_parity: dict[str, Any] = {"exact_match": False}
    try:
        synth_rows = []
        for _ in range(2):
            ids = torch.randint(100, 10000, (1024,)).tolist()
            lbls = [-100] * 924 + ids[924:]
            synth_rows.append({"input_ids": ids, "attention_mask": [1] * 1024, "labels": lbls})
        smoke_ds = Dataset.from_list(synth_rows)
        smoke_args = TrainingArguments(
            output_dir=str(smoke_ckpt_dir),
            max_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=1e-4,
            bf16=True,
            fp16=False,
            optim="paged_adamw_8bit" if load_in_4bit else "adamw_torch_fused",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
        )
        smoke_trainer = AssistantOnlyLossTrainer(
            model=peft_model,
            args=smoke_args,
            train_dataset=smoke_ds,
            data_collator=pad_collate_fn(tokenizer.pad_token_id),
        )
        smoke_trainer.train()
        torch.cuda.synchronize()
        trainer_step_ok = True

        peft_model.save_pretrained(smoke_adapter_dir)
        peft_model.eval()
        use_cache = bool(parity["exact_match"])
        peft_model.config.use_cache = use_cache
        test_msgs = [{"role": "user", "content": '只输出合法JSON：{"answer": 42, "ok": true}'}]
        pre_reply, _, _ = generate_reply(
            peft_model, tokenizer, test_msgs, max_new_tokens=32, use_hybrid_cache=use_cache
        )
        base_model = peft_model.unload()
        del peft_model, smoke_trainer
        gc.collect()
        torch.cuda.empty_cache()

        reloaded = PeftModel.from_pretrained(base_model, str(smoke_adapter_dir))
        reloaded.eval()
        reloaded.config.use_cache = use_cache
        post_reply, _, _ = generate_reply(
            reloaded, tokenizer, test_msgs, max_new_tokens=32, use_hybrid_cache=use_cache
        )
        reload_parity = {
            "exact_match": pre_reply == post_reply,
            "pre_reload_reply": pre_reply,
            "post_reload_reply": post_reply,
        }
        del reloaded, base_model
    finally:
        if smoke_adapter_dir.exists():
            shutil.rmtree(smoke_adapter_dir, ignore_errors=True)
        if smoke_ckpt_dir.exists():
            shutil.rmtree(smoke_ckpt_dir, ignore_errors=True)

    timings["trainer_step_ok"] = trainer_step_ok
    timings["reload_parity"] = reload_parity
    print(f"Smoke Trainer step_ok={trainer_step_ok} | reload_parity={reload_parity}", flush=True)

    (run_dir / "smoke.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return timings


def run_build_data() -> None:
    """Build v5 multi-schema production dataset + expanded RULER v2 + LongBench + Unseen OOD."""
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    def sh(cmd: str) -> None:
        print(f"$ {cmd}", flush=True)
        subprocess.run(cmd, shell=True, check=True)

    if not Path("data/benchmarks/longbench_qa.jsonl").exists():
        sh(
            f"{sys.executable} eval/prepare_public_benchmarks.py --suite longbench "
            "--longbench-subtasks hotpotqa,musique,2wikimqa --max-per-subtask 120 "
            "--out-dir data/benchmarks"
        )
        lb_tmp = Path("data/benchmarks/longbench.jsonl")
        if lb_tmp.exists():
            lb_tmp.replace("data/benchmarks/longbench_qa.jsonl")
    sh(
        f"{sys.executable} eval/prepare_public_benchmarks.py --suite ruler --ruler-source local "
        "--ruler-lengths 4000,8000 --ruler-per-cell 16 --out-dir data/benchmarks"
    )
    ruler_tmp = Path("data/benchmarks/ruler_local.jsonl")
    if ruler_tmp.exists():
        ruler_tmp.replace("data/benchmarks/ruler_v2_4k8k.jsonl")
    sh(
        f"{sys.executable} eval/prepare_unseen_ood.py "
        "--per-modality 18 --output data/benchmarks/unseen_tool_ood.jsonl"
    )

    sh(
        f"{sys.executable} data_pipeline/build_real_dataset.py "
        "--mode pure_pointer "
        "--num-web 900 --num-code 950 --num-json 950 --num-chain 400 "
        "--length-schedule 2200,4000,5400 "
        "--partial-ratio 0.28 --negative-ratio 0.18 "
        "--exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl "
        "--output data/processed/real_v5_3200.jsonl"
    )
    sh(
        f"{sys.executable} data_pipeline/make_splits.py "
        "--inputs data/processed/real_v5_3200.jsonl "
        "--exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl "
        "--val-ratio 0.08 --test-ratio 0.14 "
        "--out-dir data/processed/splits_v5"
    )


def run_closed_loop(
    model_id: str,
    train_file: Path,
    val_file: Path,
    test_file: Path,
    diag_file: Path | None,
    ruler_file: Path | None,
    longbench_file: Path | None,
    run_dir: Path,
    max_seq_length: int,
    max_eval_input_tokens: int,
    max_test_samples: int,
    max_ruler_per_slice: int,
    max_longbench_per_subtask: int,
    epochs: int,
    lr: float,
    grad_accum: int,
    lora_r: int,
    max_train_minutes: float,
    prompt_mode: str = "pure_pointer",
    load_in_4bit: bool = False,
    save_steps: int = 20,
    resume_adapter: Path | None = None,
    reuse_base_eval: Path | None = None,
    unseen_ood_file: Path | None = None,
    max_unseen_ood: int = 36,
    batch_size: int = 1,
    group_by_length: bool = False,
    train_seed: int = 42,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapter"

    train_raw = load_jsonl(train_file)
    val_raw = load_jsonl(val_file) if val_file.exists() else []
    test_raw = load_jsonl(test_file)
    diag_raw = load_jsonl(diag_file) if (diag_file and diag_file.exists()) else []
    ruler_raw = load_jsonl(ruler_file) if (ruler_file and ruler_file.exists()) else []
    lb_raw = load_jsonl(longbench_file) if (longbench_file and longbench_file.exists()) else []
    ood_raw = load_jsonl(unseen_ood_file) if (unseen_ood_file and unseen_ood_file.exists()) else []

    test_pack = stratified_cap(
        test_raw, max_test_samples, lambda r: (r["modality"], _record_gold_state(r)), seed=42
    )
    diag_pack = list(diag_raw)
    ruler_pack = stratified_cap_per_key(
        ruler_raw, max_ruler_per_slice, lambda r: (r["subtask"], r["length_bucket"]), seed=42
    )
    lb_pack = stratified_cap_per_key(
        lb_raw, max_longbench_per_subtask, lambda r: r["subtask"], seed=42
    )
    ood_pack = stratified_cap(
        ood_raw, max_unseen_ood, lambda r: (r["modality"], _record_gold_state(r)), seed=42
    )
    pack_manifest = {
        "test_ids": [r["id"] for r in test_pack],
        "diag_ids": [r["id"] for r in diag_pack],
        "ruler_ids": [r["id"] for r in ruler_pack],
        "longbench_ids": [r["id"] for r in lb_pack],
        "unseen_ood_ids": [r["id"] for r in ood_pack],
        "counts": {
            "test": len(test_pack),
            "diag_9": len(diag_pack),
            "ruler_4k8k": len(ruler_pack),
            "longbench": len(lb_pack),
            "unseen_ood": len(ood_pack),
        },
        "max_eval_input_tokens": max_eval_input_tokens,
    }
    (run_dir / "eval_pack_manifest.json").write_text(
        json.dumps(pack_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Eval packs: {pack_manifest['counts']}", flush=True)

    (run_dir / "env_manifest.json").write_text(
        json.dumps(collect_env_manifest(model_id), indent=2), encoding="utf-8"
    )

    # 0. Zero-GPU BM25 baseline on the exact same eval packs
    bm25_report = evaluate_bm25_packs(
        tag="bm25",
        intrinsic_pack=test_pack,
        diag_pack=diag_pack,
        ruler_pack=ruler_pack,
        longbench_pack=lb_pack,
        run_dir=run_dir,
        prompt_mode=prompt_mode,
        unseen_ood_pack=ood_pack,
    )
    (run_dir / "eval_bm25.json").write_text(json.dumps(bm25_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BM25 baseline done in {bm25_report['elapsed_sec']}s", flush=True)

    model, tokenizer = _load_model(model_id, load_in_4bit=load_in_4bit)
    causal_check = check_causal_mask_integrity(model, tokenizer)
    (run_dir / "causal_integrity.json").write_text(json.dumps(causal_check, indent=2), encoding="utf-8")
    print(f"Causal integrity check: {causal_check}", flush=True)
    if not causal_check["is_causal"]:
        raise RuntimeError(f"CAUSAL MASK LEAK DETECTED: {causal_check}")
    parity = check_cache_parity(model, tokenizer)
    use_cache = bool(parity["exact_match"])
    (run_dir / "cache_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"Cache parity: exact_match={use_cache} | {parity}", flush=True)

    # 1. Pre-SFT Base Eval (or reuse verified local eval_base.json when resuming)
    if reuse_base_eval is not None and reuse_base_eval.exists():
        base_report = json.loads(reuse_base_eval.read_text(encoding="utf-8"))
        (run_dir / "eval_base.json").write_text(
            json.dumps(base_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Reused pre-SFT base eval from {reuse_base_eval}", flush=True)
    else:
        base_report = evaluate_packs(
            model=model,
            tokenizer=tokenizer,
            tag="base",
            intrinsic_pack=test_pack,
            diag_pack=diag_pack,
            ruler_pack=ruler_pack,
            longbench_pack=lb_pack,
            use_hybrid_cache=use_cache,
            max_input_tokens=max_eval_input_tokens,
            run_dir=run_dir,
            prompt_mode=prompt_mode,
            unseen_ood_pack=ood_pack,
        )
        (run_dir / "eval_base.json").write_text(
            json.dumps(base_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 2. Pure-Pointer BF16 LoRA / QLoRA SFT
    model.config.use_cache = False
    if load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if resume_adapter is not None and resume_adapter.exists():
        peft_model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=True)
        t_mods = sorted({n.split(".")[-1] for n, _ in peft_model.named_modules() if "lora_A" in n})
        print(f"Resumed trainable LoRA adapter from {resume_adapter}", flush=True)
    else:
        lora_cfg, t_mods, _ = build_lora_config(
            model, r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.05, include_fused_experts=False
        )
        peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()
    frozen_routers = freeze_moe_routers(peft_model)
    print(f"LoRA leaves ({len(t_mods)}): {t_mods} | frozen routers: {frozen_routers}", flush=True)

    train_exs, dropped_tr = _tokenize_filter(tokenizer, train_raw, max_seq_length)
    val_capped = stratified_cap(
        val_raw, 48, lambda r: (r["modality"], _record_gold_state(r)), seed=42
    )
    val_exs_all, dropped_va = _tokenize_filter(tokenizer, val_capped, max_seq_length)
    val_exs = val_exs_all[:32]
    print(
        f"Tokenized train: kept={len(train_exs)}, dropped_overlength={dropped_tr} | "
        f"val: kept={len(val_exs)} (from {len(val_capped)} capped / {len(val_raw)} total), dropped={dropped_va}",
        flush=True,
    )
    train_ds = Dataset.from_list(train_exs)
    eval_ds = Dataset.from_list(val_exs) if val_exs else None

    import inspect

    extra_train_kwargs: dict[str, Any] = {}
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "group_by_length" in ta_params:
        extra_train_kwargs["group_by_length"] = group_by_length

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        seed=train_seed,
        data_seed=train_seed,
        learning_rate=lr,
        **extra_train_kwargs,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit" if load_in_4bit else "adamw_torch_fused",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        prediction_loss_only=True,
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="steps" if save_steps > 0 else "no",
        save_steps=max(1, save_steps),
        save_total_limit=1,
        save_only_model=True,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = AssistantOnlyLossTrainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=pad_collate_fn(tokenizer.pad_token_id),
        callbacks=[WallClockBudgetCallback(max_minutes=max_train_minutes)],
    )

    t_train0 = time.perf_counter()
    res = trainer.train()
    train_mins = (time.perf_counter() - t_train0) / 60.0
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    (run_dir / "train_history.json").write_text(
        json.dumps(
            {
                "train_minutes": round(train_mins, 2),
                "global_step": res.global_step,
                "training_loss": round(float(res.training_loss), 4),
                "dropped_train": dropped_tr,
                "dropped_val": dropped_va,
                "log_history": trainer.state.log_history,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. Unload LoRA cleanly, reload adapter fresh, and verify reload parity before post-SFT eval
    parity_sample = diag_pack[0] if diag_pack else test_pack[0]
    peft_model.eval()
    peft_model.config.use_cache = use_cache
    pre_reload_reply, _, _ = generate_reply(
        peft_model,
        tokenizer,
        parity_sample["messages"],
        max_new_tokens=160,
        max_input_tokens=max_eval_input_tokens,
        use_hybrid_cache=use_cache,
    )

    base_model = peft_model.unload()
    del peft_model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = PeftModel.from_pretrained(base_model, str(adapter_dir))
    reloaded.eval()
    reloaded.config.use_cache = use_cache
    post_reload_reply, _, _ = generate_reply(
        reloaded,
        tokenizer,
        parity_sample["messages"],
        max_new_tokens=160,
        max_input_tokens=max_eval_input_tokens,
        use_hybrid_cache=use_cache,
    )
    reload_parity = {
        "sample_id": parity_sample["id"],
        "exact_match": pre_reload_reply == post_reload_reply,
        "pre_reload_reply": pre_reload_reply,
        "post_reload_reply": post_reload_reply,
    }
    (run_dir / "reload_parity.json").write_text(
        json.dumps(reload_parity, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Reload parity: exact_match={reload_parity['exact_match']} (sample={parity_sample['id']})", flush=True)

    def _exclude_checkpoints(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if ti.name.endswith("/checkpoints") or "/checkpoints/" in ti.name:
            return None
        return ti

    # Anti-loss mid-run snapshot: archive adapter + base eval + training history BEFORE post-SFT eval
    mid_tar_path = run_dir.parent / f"{run_dir.name}_mid_adapter.tar.gz"
    with tarfile.open(mid_tar_path, "w:gz") as tf:
        tf.add(run_dir, arcname=run_dir.name, filter=_exclude_checkpoints)
    (run_dir / "ADAPTER_SAVED").write_text("OK\n", encoding="utf-8")
    print(f"Mid-run adapter archive saved to {mid_tar_path} ({mid_tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    sft_report = evaluate_packs(
        model=reloaded,
        tokenizer=tokenizer,
        tag="sft",
        intrinsic_pack=test_pack,
        diag_pack=diag_pack,
        ruler_pack=ruler_pack,
        longbench_pack=lb_pack,
        use_hybrid_cache=use_cache,
        max_input_tokens=max_eval_input_tokens,
        run_dir=run_dir,
        prompt_mode=prompt_mode,
        unseen_ood_pack=ood_pack,
    )
    (run_dir / "eval_sft.json").write_text(json.dumps(sft_report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = write_comparison_markdown(bm25_report, base_report, sft_report, run_dir / "comparison_report.md")
    print("\n" + md, flush=True)

    tar_path = run_dir.parent / f"{run_dir.name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(run_dir, arcname=run_dir.name, filter=_exclude_checkpoints)
    print(f"Packaged run directory to {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    (run_dir / "RUN_COMPLETE").write_text("OK\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-A100 80GB closed-loop pipeline.")
    parser.add_argument("--mode", choices=["smoke", "build-data", "minimal", "run-loop", "all"], default="minimal")
    parser.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/splits_v2/train_5090.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/splits_v2/val.jsonl"))
    parser.add_argument("--test-file", type=Path, default=Path("data/diagnostic/diag_9.jsonl"))
    parser.add_argument("--diag-file", type=Path, default=Path("data/diagnostic/diag_9.jsonl"))
    parser.add_argument("--ruler-file", type=Path, default=None)
    parser.add_argument("--longbench-file", type=Path, default=None)
    parser.add_argument("--unseen-ood-file", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--max-eval-input-tokens", type=int, default=16384)
    parser.add_argument("--max-test-samples", type=int, default=90)
    parser.add_argument("--max-ruler-per-slice", type=int, default=10)
    parser.add_argument("--max-longbench-per-subtask", type=int, default=20)
    parser.add_argument("--max-unseen-ood", type=int, default=36)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--group-by-length", action="store_true")
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--max-train-minutes", type=float, default=24.0)
    parser.add_argument("--save-steps", type=int, default=20, help="Save lightweight LoRA adapter checkpoint every N steps (0 disables).")
    parser.add_argument("--resume-adapter", type=Path, default=None, help="Optional LoRA adapter directory to resume trainable training from.")
    parser.add_argument("--reuse-base-eval", type=Path, default=None, help="Optional pre-SFT eval_base.json to reuse instead of re-running base eval.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit NF4 QLoRA with BF16 compute.")
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    run_id = args.run_id or f"a100_{args.mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path("outputs/runs") / run_id

    if args.mode in ("smoke", "all"):
        run_smoke_test(args.model_id, run_dir, load_in_4bit=args.load_in_4bit)
    if args.mode in ("build-data", "all"):
        run_build_data()
    if args.mode in ("minimal", "run-loop", "all"):
        ruler_f = args.ruler_file or (Path("data/benchmarks/ruler_v2_4k8k.jsonl") if args.mode != "minimal" else None)
        lb_f = args.longbench_file or (Path("data/benchmarks/longbench.jsonl") if args.mode != "minimal" else None)
        default_ood = Path("data/benchmarks/unseen_tool_ood.jsonl")
        ood_f = args.unseen_ood_file or (default_ood if (args.mode != "minimal" and default_ood.exists()) else None)
        diag_f = args.diag_file if args.diag_file != args.test_file else None
        run_closed_loop(
            model_id=args.model_id,
            train_file=args.train_file,
            val_file=args.val_file,
            test_file=args.test_file,
            diag_file=diag_f,
            ruler_file=ruler_f,
            longbench_file=lb_f,
            run_dir=run_dir,
            max_seq_length=args.max_seq_length,
            max_eval_input_tokens=args.max_eval_input_tokens,
            max_test_samples=args.max_test_samples,
            max_ruler_per_slice=args.max_ruler_per_slice,
            max_longbench_per_subtask=args.max_longbench_per_subtask,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            max_train_minutes=args.max_train_minutes,
            load_in_4bit=args.load_in_4bit,
            save_steps=args.save_steps,
            resume_adapter=args.resume_adapter,
            reuse_base_eval=args.reuse_base_eval,
            unseen_ood_file=ood_f,
            max_unseen_ood=args.max_unseen_ood,
            batch_size=args.batch_size,
            group_by_length=args.group_by_length,
            train_seed=args.train_seed,
        )


if __name__ == "__main__":
    main()
