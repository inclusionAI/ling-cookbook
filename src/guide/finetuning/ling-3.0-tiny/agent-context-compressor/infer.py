#!/usr/bin/env python3
"""Standalone inference demo for Ling-Compress (Lossless Pure-Pointer Agent Context Compressor).

Supports three modes:
1. `--dry-run`: Zero-GPU deterministic demo of 3-modality chunking + pure-pointer reconstruction.
2. `--openai-url http://127.0.0.1:8080/v1`: Calls any local llama.cpp / vLLM / SGLang endpoint.
3. `--adapter <path_to_lora_dir>`: Loads `inclusionAI/Ling-3.0-tiny` in BF16 eager mode with
   `LingHybridCache` (4K chunked prefill for 16K safety) and compares Base vs Ling-Compress LoRA.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
for _p in (ROOT / "src", ROOT):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ling_compress.chunkers import chunk_document
from ling_compress.prompts import build_messages
from ling_compress.schema import (
    CompressorOutput,
    parse_compressor_output,
    reconstruct_context,
)

DEMO_CASES: list[dict[str, Any]] = [
    {
        "name": "1. Multi-Hop Code Traceback (Complete Evidence -> relevance='high')",
        "modality": "code_log",
        "query": "Locate the exact root cause of TokenExpiredError in the CI traceback and preserve both caller and callee definitions.",
        "raw_text": (
            "=== FILE: src/metrics.py ===\n"
            "def record_latency(name: str, ms: float) -> None:\n"
            "    print(f'[metric] {name}={ms:.2f}ms')\n\n"
            "=== FILE: src/auth/jwt_guard.py ===\n"
            "class TokenExpiredError(RuntimeError):\n"
            "    pass\n\n"
            "def assert_not_expired(exp_ts: int, now_ts: int) -> bool:\n"
            "    if now_ts >= exp_ts:\n"
            "        raise TokenExpiredError(f'token expired at {exp_ts}, now={now_ts}')\n"
            "    return True\n\n"
            "=== FILE: src/gateway/session.py ===\n"
            "from src.auth.jwt_guard import assert_not_expired\n\n"
            "def verify_request_header(claims: dict, now_ts: int) -> str:\n"
            "    assert_not_expired(int(claims['exp']), now_ts)\n"
            "    return str(claims['sub'])\n\n"
            "=== FILE: tests/test_health.py ===\n"
            "def test_health_ping():\n"
            "    assert {'status': 'ok'}['status'] == 'ok'\n\n"
            "=== TRACEBACK ===\n"
            "Traceback (most recent call last):\n"
            '  File "src/gateway/session.py", line 4, in verify_request_header\n'
            "    assert_not_expired(int(claims['exp']), now_ts)\n"
            '  File "src/auth/jwt_guard.py", line 6, in assert_not_expired\n'
            "    raise TokenExpiredError('token expired at 1735000000, now=1735000012')\n"
            "TokenExpiredError: token expired at 1735000000, now=1735000012\n"
        ),
        "demo_gold_blocks": ["B002", "B003", "B004"],
        "demo_state": "high",
    },
    {
        "name": "2. Multi-Hop JSON API with Missing Policy Chain (Partial Evidence -> relevance='partial')",
        "modality": "json_api",
        "query": "For order ord-9042, find the linked payment charge_id and the merchant refund_window_days policy.",
        "raw_text": json.dumps(
            {
                "orders": [
                    {"order_id": "ord-1001", "charge_id": "ch_111", "merchant_id": "m_alpha", "amount": "19.90"},
                    {"order_id": "ord-9042", "charge_id": "ch_9042", "merchant_id": "m_omega", "amount": "249.00"},
                    {"order_id": "ord-7777", "charge_id": "ch_777", "merchant_id": "m_beta", "amount": "88.50"},
                ],
                "charges": [
                    {"charge_id": "ch_111", "status": "succeeded", "currency": "USD"},
                    {"charge_id": "ch_9042", "status": "disputed", "currency": "USD", "merchant_id": "m_omega"},
                ],
                "merchant_policies": [
                    {"merchant_id": "m_alpha", "refund_window_days": 30},
                    {"merchant_id": "m_beta", "refund_window_days": 14},
                ],
            },
            indent=2,
        ),
        "demo_gold_blocks": ["B001"],
        "demo_state": "partial",
    },
    {
        "name": "3. Pure Noise / Irrelevant Context (Refusal -> relevance='none')",
        "modality": "web_doc",
        "query": "What is the TLS certificate rotation interval configured for cluster prod-eu-west-2?",
        "raw_text": (
            "## Office Cafeteria Menu (Week 12)\n\n"
            "Monday features roasted seasonal vegetables, lentil soup, and grilled salmon.\n\n"
            "## Shuttle Bus Timetable\n\n"
            "Route B departs Building 4 every 15 minutes from 07:30 to 20:00.\n\n"
            "## Ergonomics Reminder\n\n"
            "Adjust monitor height to eye level and take a 5-minute break every hour.\n"
        ),
        "demo_gold_blocks": [],
        "demo_state": "none",
    },
]


def _run_dry_demo() -> None:
    print("=== Ling-Compress Pure-Pointer Dry-Run Demo (Zero GPU) ===")
    for case in DEMO_CASES:
        blocks = chunk_document(case["raw_text"], modality=case["modality"])
        valid_ids = [b.block_id for b in blocks]
        kept = [bid for bid in case["demo_gold_blocks"] if bid in valid_ids]
        out = CompressorOutput(
            modality=case["modality"],
            kept_blocks=kept,
            relevance=case["demo_state"],
            key_facts=[],
            missing_info="missing m_omega policy" if case["demo_state"] == "partial" else (
                "no TLS config in context" if case["demo_state"] == "none" else None
            ),
        )
        reconstructed, stats = reconstruct_context(blocks, out, mode="pure_pointer")
        print(f"\n[{case['name']}]")
        print(f"  Blocks: {len(blocks)} | Kept: {kept} | State: {out.relevance}")
        print(f"  JSON Pointer Output: {out.model_dump_json()}")
        print(f"  Stats: {stats}")
        print(f"  Reconstructed Preview: {reconstructed[:220].replace(chr(10), ' ')!r}")


def _run_openai_demo(base_url: str, model: str, api_key: str) -> None:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    for case in DEMO_CASES:
        blocks = chunk_document(case["raw_text"], modality=case["modality"])
        valid_ids = [b.block_id for b in blocks]
        msgs = build_messages(case["query"], blocks, modality=case["modality"], mode="pure_pointer")
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model,
            messages=msgs,
            temperature=0.0,
            max_tokens=160,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        ms = (time.perf_counter() - t0) * 1000.0
        raw_reply = (resp.choices[0].message.content or "").strip()
        parsed = parse_compressor_output(raw_reply, valid_ids)
        print(f"\n[{case['name']}] ({ms:.0f} ms)")
        print(f"  Raw JSON: {raw_reply}")
        if parsed.is_fully_compliant and parsed.output is not None:
            _, stats = reconstruct_context(blocks, parsed.output, mode="pure_pointer")
            print(f"  Compliant=True | Verbatim={stats['exact_verbatim_match']} | Ratio={stats['compression_ratio']}x")
        else:
            print(f"  Compliant=False (fail-open fallback to raw) | errors={parsed.errors}")


def _run_hf_demo(model_id: str, adapter_dir: Path | None, compare_base: bool) -> None:
    import torch
    from peft import PeftModel

    from train.common import (
        LingHybridCache,
        apply_ling_chat_template,
        check_causal_mask_integrity,
        load_ling_model_and_tokenizer,
    )

    model, tokenizer = load_ling_model_and_tokenizer(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    causal = check_causal_mask_integrity(model, tokenizer)
    if not causal["is_causal"]:
        raise RuntimeError(f"Causal mask check failed: {causal}")
    print(f"Loaded {model_id} in BF16 eager mode (is_causal=True)")

    role_end = tokenizer.convert_tokens_to_ids("<|role_end|>")
    eos_set = {i for i in (tokenizer.eos_token_id, role_end) if isinstance(i, int) and i >= 0}
    softmax_idx = getattr(model.config, "layer_group_size", 4) - 1

    def infer_one(active_model: Any, msgs: list[dict[str, str]], chunk_size: int = 4096) -> tuple[str, float]:
        prompt = apply_ling_chat_template(tokenizer, msgs, add_generation_prompt=True, enable_thinking=False)
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        total_len = int(input_ids.shape[1])
        cache = LingHybridCache(softmax_layer_idx=softmax_idx)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = None
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, total_len, chunk_size):
                end = min(start + chunk_size, total_len)
                pos_ids = torch.arange(start, end, device="cuda", dtype=torch.long).unsqueeze(0)
                out = active_model(input_ids=input_ids[:, start:end], position_ids=pos_ids, past_key_values=cache, use_cache=True)
                if end < total_len:
                    del out
                    out = None
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del out
            gen_ids: list[int] = []
            for step in range(160):
                tid = int(next_tok.item())
                if tid in eos_set:
                    break
                gen_ids.append(tid)
                spos = torch.tensor([[total_len + step]], device="cuda", dtype=torch.long)
                out = active_model(input_ids=next_tok, position_ids=spos, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del out
        torch.cuda.synchronize()
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0

    def run_cases(tag: str, active_model: Any) -> None:
        print(f"\n========== {tag} ==========")
        for case in DEMO_CASES:
            blocks = chunk_document(case["raw_text"], modality=case["modality"])
            valid_ids = [b.block_id for b in blocks]
            msgs = build_messages(case["query"], blocks, modality=case["modality"], mode="pure_pointer")
            reply, ms = infer_one(active_model, msgs)
            parsed = parse_compressor_output(reply, valid_ids)
            print(f"[{case['name']}] ({ms:.0f} ms) compliant={parsed.is_fully_compliant}")
            print(f"  Output: {reply}")

    if compare_base or adapter_dir is None:
        model.eval()
        run_cases("Ling-3.0-tiny Base", model)
    if adapter_dir is not None:
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
        peft_model.eval()
        run_cases(f"Ling-Compress LoRA ({adapter_dir})", peft_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone inference demo for Ling-Compress.")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-GPU chunking + pure-pointer reconstruction demo.")
    parser.add_argument("--openai-url", type=str, default="", help="OpenAI-compatible server URL (e.g. http://127.0.0.1:8080/v1).")
    parser.add_argument("--openai-model", type=str, default="ling-compress")
    parser.add_argument("--openai-api-key", type=str, default="local")
    parser.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--adapter", type=Path, default=None, help="Path to downloaded Ling-Compress LoRA adapter directory.")
    parser.add_argument("--compare-base", action="store_true", help="Also run base model before attaching LoRA adapter.")
    args = parser.parse_args()

    if args.dry_run:
        _run_dry_demo()
    elif args.openai_url:
        _run_openai_demo(args.openai_url, args.openai_model, args.openai_api_key)
    else:
        _run_hf_demo(args.model_id, args.adapter, args.compare_base)


if __name__ == "__main__":
    main()
