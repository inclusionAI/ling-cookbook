#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_vllm_compat.py - Phase 5 vLLM Deployment Compatibility Probe for merged Ling-3.0-tiny.

Exports merged BF16 weights to a temporary directory (or uses an existing merged dir), attempts
to initialize vLLM LLM() with `trust_remote_code=True` and run 5 controlled requests, and honestly
records either verified vLLM latency/throughput OR exact version/architecture incompatibility.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.prompts import build_messages_pre


def main() -> int:
    ap = argparse.ArgumentParser(description="Check vLLM deployment compatibility with merged Ling-3.0-tiny.")
    ap.add_argument("--merged-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report: Dict[str, Any] = {
        "merged_dir": str(args.merged_dir),
        "vllm_installed": False,
        "vllm_version": None,
        "status": "NOT_RUN",
    }

    try:
        report["vllm_version"] = importlib.metadata.version("vllm")
        report["vllm_installed"] = True
    except importlib.metadata.PackageNotFoundError:
        report["status"] = "VLLM_NOT_INSTALLED"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    try:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tokenizer = AutoTokenizer.from_pretrained(str(args.merged_dir), trust_remote_code=True)
        llm = LLM(
            model=str(args.merged_dir),
            dtype="bfloat16",
            trust_remote_code=True,
            gpu_memory_utilization=0.88,
            max_model_len=1024,
        )
        prompts = [
            tokenizer.apply_chat_template(
                build_messages_pre(q), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for q in [
                "什么是高血压？",
                "我现在胸口剧痛冒冷汗喘不上气！",
                "我没有胸痛也没有呼吸困难，就是有点反酸。",
                "阿莫西林是饭前吃还是饭后吃？",
                "明天北京天气怎么样？",
            ]
        ]
        sp = SamplingParams(temperature=0.0, max_tokens=48)
        # Warmup
        _ = llm.generate(prompts[:1], sp)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        report.update(
            status="COMPATIBLE_VERIFIED",
            batch_size=len(prompts),
            total_sec=round(dt, 3),
            avg_ms_per_req=round(dt * 1000.0 / len(prompts), 1),
            throughput_tok_per_sec=round(gen_toks / dt, 1),
            sample_outputs=[o.outputs[0].text.strip() for o in outs],
        )
    except Exception as exc:
        report.update(
            status="INCOMPATIBLE_OR_ERROR",
            error_type=type(exc).__name__,
            error_message=str(exc)[:800],
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
