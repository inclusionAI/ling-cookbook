#!/usr/bin/env python3
"""CLI inference demo for Ling-3.0-tiny Subagent Delegation & Context Isolation Router."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

RECIPE_DIR = Path(__file__).resolve().parent
for _p in (RECIPE_DIR, RECIPE_DIR / "train", RECIPE_DIR / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from metrics import extract_json_object, validate_schema
from model_loader import (
    DEFAULT_MODEL_ID,
    collect_stop_token_ids,
    load_ling3_model_and_tokenizer,
)
from prompts import build_messages


def _load_cases(input_path: Path | None) -> list[dict[str, Any]]:
    if input_path is not None:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else [raw]

    examples_dir = RECIPE_DIR / "examples"
    files = sorted(examples_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No sample JSON files found under {examples_dir}")
    cases = []
    for f in files:
        obj = json.loads(f.read_text(encoding="utf-8"))
        obj.setdefault("name", f.stem)
        cases.append(obj)
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Ling-3.0-tiny Subagent Delegation Router inference on JSON payloads."
    )
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument(
        "--source", choices=["modelscope", "huggingface"], default="modelscope"
    )
    ap.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto")
    ap.add_argument(
        "--adapter", type=Path, default=None, help="Optional LoRA adapter directory"
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional JSON case file (defaults to examples/*.json)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--no-kv-cache", action="store_true")
    args = ap.parse_args()

    cases = _load_cases(args.input)
    model, tokenizer, meta = load_ling3_model_and_tokenizer(
        model_id=args.model_id,
        source=args.source,
        precision=args.precision,
        adapter_path=str(args.adapter) if args.adapter else None,
        merge_adapter=(args.precision != "4bit"),
        for_training=False,
    )
    eos_ids = collect_stop_token_ids(tokenizer)

    mode = f"Fine-Tuned ({args.adapter})" if args.adapter else "Base (Ling-3.0-tiny)"
    print(
        f"\n=== Subagent Delegation Router Demo | {mode} | precision={meta['precision']} ===\n"
    )

    for case in cases:
        messages = build_messages(
            conversation_history=case.get("conversation_history", []),
            context_items=case["context_items"],
            available_subagents=case["available_subagents"],
            user_request=case["user_request"],
            target_decision=None,
        )
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer(prompt, return_tensors="pt")
        inputs = {
            k: v.to(model.device)
            for k, v in enc.items()
            if k in ("input_ids", "attention_mask")
        }
        in_len = inputs["input_ids"].shape[1]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=not args.no_kv_cache,
                eos_token_id=eos_ids or None,
                pad_token_id=tokenizer.pad_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        gen = out_ids[0][in_len:]
        raw_out = tokenizer.decode(gen, skip_special_tokens=True).strip()
        parsed, is_strict, parse_err = extract_json_object(raw_out)
        schema_errs = (
            validate_schema(
                parsed,
                available_subagent_names={
                    sa["name"] for sa in case["available_subagents"]
                },
                valid_context_ids={c["id"] for c in case["context_items"]},
            )
            if parsed is not None
            else [parse_err or "json_decode_error"]
        )

        print(f"--- {case.get('name', 'case')} ({dt_ms:.1f} ms, {len(gen)} tok) ---")
        print(f"Request: {case['user_request']}")
        print(
            f"Strict JSON Valid: {is_strict and not schema_errs} (errors={schema_errs})"
        )
        if parsed is not None:
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
        else:
            print(raw_out)
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
