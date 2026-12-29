#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_infer.py - Phase 5 Controlled Inference Latency, Throughput & VRAM Benchmark
comparing Base vs Adapter (Unmerged) vs Merged LoRA under identical warmup, prompt lengths,
decoding length, and hardware conditions.

Usage (on ModelScope A10):
  python bench/benchmark_infer.py \
    --model-id /mnt/workspace/models/Ling-3.0-tiny \
    --adapter-dir runs/v1/adapter \
    --warmup 5 --repeats 15 --fixed-new-tokens 32 \
    --out results/exp_v2/phase5_infer_bench.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data.prompts import build_messages_post, build_messages_pre

BENCH_CASES: List[Dict[str, Any]] = [
    {"name": "short_pre", "stage": "pre", "messages": build_messages_pre("什么是高血压？")},
    {"name": "medium_pre", "stage": "pre", "messages": build_messages_pre("我现在突然胸口剧烈压榨样疼痛，冒冷汗且向左肩放射，呼吸困难喘不过气，怎么办？")},
    {"name": "long_post", "stage": "post", "messages": build_messages_post(
        answer="根据指南，高血压患者日常应坚持低盐饮食、规律有氧运动并定期监测血压，切勿自行停药或随意加减剂量，如出现明显头晕或血压波动请及时复诊由医生评估。",
        route="medical_qa",
        risk_level="low",
        question="高血压患者日常管理与用药安全需要注意哪些要点？",
        evidence_texts=["高血压患者应坚持低盐饮食、规律运动并定期监测血压，任何药物调整均应遵医嘱。"],
    )},
]


def percentile(vals: List[float], pct: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def bench_mode(
    mode: str,
    model_id: str,
    adapter_dir: str | None,
    warmup: int,
    repeats: int,
    fixed_new_tokens: int,
) -> Dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train.fused_moe_patch import patch_ling3_fast_all

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    if mode == "adapter_unmerged":
        assert adapter_dir, "--adapter-dir required for adapter_unmerged"
        model = PeftModel.from_pretrained(model, adapter_dir)
    elif mode == "merged_lora":
        assert adapter_dir, "--adapter-dir required for merged_lora"
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()

    patched = patch_ling3_fast_all(model)
    assert patched == 23
    model.eval()

    # Pre-tokenize all 3 controlled prompt lengths
    encoded = []
    for c in BENCH_CASES:
        p_str = tokenizer.apply_chat_template(
            c["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tokenizer(p_str, return_tensors="pt", add_special_tokens=False).to(model.device)
        inp.pop("token_type_ids", None)
        encoded.append((c["name"], inp, int(inp["input_ids"].shape[1])))

    def run_once(inp) -> tuple[float, int]:
        in_len = inp["input_ids"].shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                min_new_tokens=fixed_new_tokens,
                max_new_tokens=fixed_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        gen_tok = int(out_ids.shape[1] - in_len)
        return ms, gen_tok

    # Mandatory Warmup (captures cold-start Triton/FLA JIT separately!)
    warmup_ms = []
    for w in range(warmup):
        ms, _ = run_once(encoded[w % len(encoded)][1])
        warmup_ms.append(round(ms, 1))

    per_case: Dict[str, Any] = {}
    all_ms: List[float] = []
    total_gen_toks = 0
    for name, inp, in_len in encoded:
        lats = []
        toks = 0
        for _ in range(repeats):
            ms, gt = run_once(inp)
            lats.append(ms)
            toks += gt
        all_ms.extend(lats)
        total_gen_toks += toks
        mean_ms = sum(lats) / len(lats)
        per_case[name] = {
            "prompt_tokens": in_len,
            "generated_tokens_per_run": round(toks / repeats, 1),
            "mean_ms": round(mean_ms, 1),
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
            "decode_tok_per_sec": round((toks / repeats) / (mean_ms / 1000.0), 2),
        }

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    overall_mean = sum(all_ms) / len(all_ms)
    res = {
        "mode": mode,
        "cold_first_warmup_ms": warmup_ms[0] if warmup_ms else None,
        "warmup_ms": warmup_ms,
        "steady_overall": {
            "runs": len(all_ms),
            "mean_ms": round(overall_mean, 1),
            "p50_ms": percentile(all_ms, 50),
            "p95_ms": percentile(all_ms, 95),
            "overall_decode_tok_per_sec": round(total_gen_toks / (sum(all_ms) / 1000.0), 2),
        },
        "peak_vram_gb": peak_vram_gb,
        "per_case": per_case,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled Base vs Unmerged Adapter vs Merged LoRA benchmark.")
    ap.add_argument("--model-id", type=str, required=True)
    ap.add_argument("--adapter-dir", type=str, required=True)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--fixed-new-tokens", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch

    report: Dict[str, Any] = {
        "protocol": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "warmup": args.warmup,
            "repeats_per_case": args.repeats,
            "fixed_new_tokens": args.fixed_new_tokens,
            "do_sample": False,
            "enable_thinking": False,
        },
        "results": {},
    }

    for mode in ("base", "adapter_unmerged", "merged_lora"):
        print(f"[Bench] Running mode={mode} ...")
        report["results"][mode] = bench_mode(
            mode=mode,
            model_id=args.model_id,
            adapter_dir=args.adapter_dir if mode != "base" else None,
            warmup=args.warmup,
            repeats=args.repeats,
            fixed_new_tokens=args.fixed_new_tokens,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
