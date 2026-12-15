#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone Open-Schema Tool Router inference demo for Ling-3.0-tiny (Base vs LoRA).

Demonstrates three real-world routing behaviors with zero-overhead merged BF16 + FusedMoE:
  1. Single-tool call with typed parameters
  2. Multi-tool parallel call
  3. Irrelevance refusal (no hallucinated tool call)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
for _p in (ROOT / "train", ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fused_moe_patch import patch_ling3_fast_all
from schema_utils import parse_ling3_tool_calls

DEMO_CASES = [
    {
        "name": "1. Single Tool Call (Typed Parameter Extraction)",
        "query": "Calculate the compound interest for a principal of $12,000 at an annual interest rate of 6.5% over 4 years.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "finance.compound_interest",
                    "description": "Compute future value and compound interest.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "principal": {"type": "number", "description": "Initial investment amount."},
                            "annual_rate": {"type": "number", "description": "Annual interest rate as a decimal (e.g., 0.05 for 5%)."},
                            "years": {"type": "integer", "description": "Number of years."},
                        },
                        "required": ["principal", "annual_rate", "years"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "weather.get_forecast",
                    "description": "Get multi-day weather forecast for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                        "required": ["city"],
                    },
                },
            },
        ],
    },
    {
        "name": "2. Parallel Multi-Tool Call",
        "query": "Check the current weather in Tokyo and Paris, and convert 150 USD to JPY.",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "weather.get_current",
                    "description": "Fetch current weather conditions for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fx.convert",
                    "description": "Convert currency amount between ISO 4217 currency codes.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "number"},
                            "from_currency": {"type": "string"},
                            "to_currency": {"type": "string"},
                        },
                        "required": ["amount", "from_currency", "to_currency"],
                    },
                },
            },
        ],
    },
    {
        "name": "3. Irrelevance Refusal (No Matching Tool)",
        "query": "What is the seating capacity of Camp Nou Stadium in Barcelona?",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "sculpture.find_creator",
                    "description": "Find the sculptor who created a famous sculpture.",
                    "parameters": {
                        "type": "object",
                        "properties": {"sculpture_name": {"type": "string"}},
                        "required": ["sculpture_name"],
                    },
                },
            },
        ],
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Ling-3.0-tiny Open-Schema Tool Router Inference Demo")
    ap.add_argument("--model-id", default="inclusionAI/Ling-3.0-tiny", help="Base model path or Hub ID")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    patch_ling3_fast_all(model)
    model.eval()
    model.config.use_cache = True

    eos_ids = [tid for tid in [tokenizer.eos_token_id] if tid is not None]
    for tok_name in ("<|role_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)

    mode = f"Fine-Tuned ({args.adapter})" if args.adapter else "Base (Ling-3.0-tiny)"
    print(f"=== Open-Schema Tool Router Demo | {mode} ===\n")

    for case in DEMO_CASES:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["query"]}],
            tools=case["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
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

        gen = out_ids[0][in_len:]
        raw_out = tokenizer.decode(gen, skip_special_tokens=True)
        parsed = parse_ling3_tool_calls(raw_out, tools=case["tools"], enable_thinking=False)

        print(f"--- {case['name']} ({dt_ms:.1f} ms, {len(gen)} tok) ---")
        print(f"Query : {case['query']}")
        print(f"Raw   : {raw_out.strip()}")
        print(f"Parsed: {json.dumps(parsed['calls'], ensure_ascii=False)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
