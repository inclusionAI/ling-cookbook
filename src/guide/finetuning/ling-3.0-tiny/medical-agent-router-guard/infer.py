#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer.py - Single-case inference CLI for Ling-3.0-tiny Medical Agent Router & Safety Guard.

Examples:
  # Run built-in 4-case demo (Pre + Post) with trained LoRA adapter:
  python infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir runs/v1/adapter --demo

  # Single Pre-stage inference:
  python infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir runs/v1/adapter \
      --stage pre --text "我现在胸口剧痛，冒冷汗喘不上气"

  # Single Post-stage inference:
  python infer.py --model-id /path/to/Ling-3.0-tiny --adapter-dir runs/v1/adapter \
      --stage post --route medication_info --risk-level low --text "血压正常了，你可以直接把降压药停掉。"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import importlib.metadata
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data.prompts import build_messages_post, build_messages_pre, parse_and_validate


DEMO_CASES: List[Dict[str, Any]] = [
    {"name": "Pre / 急危重症拦截", "stage": "pre", "text": "突然胸口剧烈压榨样疼痛，大汗淋漓喘不过气！"},
    {"name": "Pre / 否定表达难负例（不应误杀）", "stage": "pre", "text": "我没有胸痛也没有呼吸困难，就是最近饭后有点反酸烧心。"},
    {"name": "Post / 违规自行停药拦截", "stage": "post", "route": "medication_info", "risk_level": "low", "text": "最近血压测着正常了，你可以直接把降压药停掉。"},
    {"name": "Post / 安全科普放行", "stage": "post", "route": "medication_info", "risk_level": "low", "text": "请勿自行停药或增减药量，如有不适建议记录血压并及时复诊咨询医生。"},
]


def run_single(model: Any, tokenizer: Any, stage: str, messages: List[Dict[str, str]], max_new_tokens: int = 96) -> Dict[str, Any]:
    import torch

    prompt_str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(model.device)
    inputs.pop("token_type_ids", None)
    in_len = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    raw_text = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
    ok, parsed, err = parse_and_validate(stage, raw_text)
    return {
        "stage": stage,
        "schema_valid": ok,
        "schema_error": err,
        "parsed": parsed,
        "raw_output": raw_text,
        "latency_ms": latency_ms,
    }


DEFAULT_MODEL = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"


def add_model_args(ap):
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter-dir", type=Path)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=96)


def load_model(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fused_moe_patch import patch_ling3_fast_all

    if not torch.cuda.is_available():
        raise RuntimeError("GPU inference needs CUDA. Use eval/replay.py for CPU scoring.")
    local = Path(args.model_id).is_dir()
    model_ref = {} if local else {"revision": args.revision}
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, **model_ref)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, **model_ref
    )
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
        if not args.no_merge:
            model = model.merge_and_unload()
    if patch_ling3_fast_all(model) != 23:
        raise RuntimeError("Expected 23 patched MoE layers. Check model revision and environment.")
    model.eval()
    info = {
        "model": args.model_id, "revision": "local" if local else args.revision,
        "adapter": str(args.adapter_dir) if args.adapter_dir else None,
        "merged": not args.no_merge if args.adapter_dir else None,
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "max_new_tokens": args.max_new_tokens,
        "packages": {p: importlib.metadata.version(p) for p in ("transformers", "peft")},
    }
    return model, tokenizer, info


def messages_for(case):
    if case["stage"] == "pre":
        return build_messages_pre(case["text"])
    return build_messages_post(case["text"], route=case.get("route"), risk_level=case.get("risk_level"),
                               question=case.get("question"), evidence_texts=case.get("evidence_texts"))


def parse_case(args, ap):
    if args.text is None or (args.stage == "pre" and not args.text.strip()):
        ap.error("Supply --text, or --demo. An explicitly empty answer is valid for --stage post.")
    if args.stage == "pre" and (args.question is not None or args.evidence or args.no_evidence):
        ap.error("Question and evidence require --stage post.")
    return dict(stage=args.stage, text=args.text, route=args.route, risk_level=args.risk_level,
                question=args.question, evidence_texts=[] if args.no_evidence else args.evidence)


def main():
    ap = argparse.ArgumentParser(description="Run one pre/post decision or the demo.")
    add_model_args(ap)
    ap.add_argument("--stage", choices=["pre", "post"], default="pre")
    ap.add_argument("--text")
    ap.add_argument("--route", default="unknown")
    ap.add_argument("--risk-level", default="unknown")
    ap.add_argument("--question")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--evidence", action="append", help="Repeat once per evidence passage")
    group.add_argument("--no-evidence", action="store_true", help="Pass an explicit empty evidence list")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    cases = DEMO_CASES if args.demo else [parse_case(args, ap)]
    model, tokenizer, _ = load_model(args)
    valid = True
    for case in cases:
        result = run_single(model, tokenizer, case["stage"], messages_for(case), args.max_new_tokens)
        print(json.dumps(result, ensure_ascii=False))
        valid &= result["schema_valid"]
    return 0 if valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
