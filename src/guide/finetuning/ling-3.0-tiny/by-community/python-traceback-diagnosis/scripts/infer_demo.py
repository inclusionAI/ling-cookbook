#!/usr/bin/env python3
"""4-bit NF4 inference demo for local 8GB GPUs (e.g. RTX 4060 Ti 8GB) with live sandbox verification."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RECIPE_DIR = Path(__file__).resolve().parent.parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from scripts.common import (
    apply_single_line_patch,
    build_messages,
    detect_optimal_compute_dtype,
    extract_json_prediction,
    patch_ling3_fast_lm_head,
    render_ling_chat_prompt,
    run_in_sandbox,
    validate_prediction_schema,
)

DEMO_CASES: list[dict[str, str]] = [
    {
        "title": "Demo 1: KeyError (missing_dict_key)",
        "buggy_code": (
            "def resolve_region_rate(region, rate_table):\n"
            "    fallback = 15.0\n"
            "    unit_rate = rate_table[region]\n"
            "    return round(unit_rate * 1.1, 2)\n"
        ),
        "trigger_test": "assert resolve_region_rate('apac', {'us': 10.0}) == 16.5",
        "regression_test": "assert resolve_region_rate('us', {'us': 10.0}) == 11.0",
    },
    {
        "title": "Demo 2: ZeroDivisionError (empty_denominator_length)",
        "buggy_code": (
            "def avg_latency_ms(samples):\n"
            "    valid = [ms for ms in samples if ms > 0]\n"
            "    if not samples:\n"
            "        return 0.0\n"
            "    return round(sum(valid) / len(valid), 2)\n"
        ),
        "trigger_test": "assert avg_latency_ms([0, -5]) == 0.0",
        "regression_test": "assert avg_latency_ms([10, 20]) == 15.0",
    },
    {
        "title": "Demo 3: UnboundLocalError (local_shadowing_before_assignment)",
        "buggy_code": (
            "BASE_DISCOUNT = 0.05\n"
            "\n"
            "def final_price(amount, vip):\n"
            "    rate = BASE_DISCOUNT\n"
            "    if vip:\n"
            "        BASE_DISCOUNT = 0.20\n"
            "    return round(amount * (1.0 - rate), 2)\n"
        ),
        "trigger_test": "assert final_price(100.0, True) == 80.0",
        "regression_test": "assert final_price(100.0, False) == 95.0",
    },
]


def load_local_8gb_runtime(model_id: str, adapter_path: str | None, max_gpu_mib: int = 7200):
    """Load Ling-3.0-tiny in 4-bit NF4 optimized for 8GB consumer GPUs."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "Missing GPU inference dependencies. Install PyTorch CUDA + requirements.txt "
            "(and `pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2`)."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. 4-bit bitsandbytes NF4 inference requires an NVIDIA GPU.")

    compute_dtype = detect_optimal_compute_dtype("auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[Infer] Loading {model_id} in 4-bit NF4 (compute_dtype={compute_dtype}, cap={max_gpu_mib}MiB) ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        max_memory={0: f"{max_gpu_mib}MiB", "cpu": "16GiB"},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    patch_ling3_fast_lm_head(model)

    if adapter_path:
        from peft import PeftModel

        print(f"[Infer] Attaching QLoRA adapter from {adapter_path} ...")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    vram_gb = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"[Infer] Model ready | GPU allocated={vram_gb:.2f} GB")
    return model, tokenizer


def diagnose_traceback(
    model: Any,
    tokenizer: Any,
    buggy_code: str,
    traceback_text: str,
    max_new_tokens: int = 220,
) -> tuple[str, dict[str, Any] | None, bool, float]:
    """Run single-turn low-latency JSON diagnosis (thinking disabled)."""
    import torch

    messages = build_messages(buggy_code, traceback_text, expected=None)
    prompt = render_ling_chat_prompt(messages, tokenizer=tokenizer, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
    prompt_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - t0
    raw = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
    parsed, is_strict = extract_json_prediction(raw)
    return raw, parsed, is_strict, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Local 8GB GPU 4-bit inference demo for Ling-3.0-tiny Traceback2Fix.")
    parser.add_argument("--model-id", default="inclusionAI/Ling-3.0-tiny", help="Base model ID or local path")
    parser.add_argument("--adapter", default=None, help="Path or HF repo ID of trained LoRA adapter")
    parser.add_argument("--code-file", default=None, help="Optional buggy Python file to diagnose")
    parser.add_argument("--traceback-file", default=None, help="Optional traceback text file")
    parser.add_argument("--max-gpu-mib", type=int, default=7200, help="GPU memory ceiling in MiB (7200 for 8GB GPU)")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--verify-fix", action="store_true", help="Apply predicted patch and run sandbox tests (demo suite)")
    args = parser.parse_args()

    model, tokenizer = load_local_8gb_runtime(args.model_id, args.adapter, max_gpu_mib=args.max_gpu_mib)

    if args.code_file:
        buggy_code = Path(args.code_file).read_text(encoding="utf-8")
        if args.traceback_file:
            tb_text = Path(args.traceback_file).read_text(encoding="utf-8")
        else:
            sbx = run_in_sandbox(buggy_code, "", timeout_sec=3.0)
            tb_text = sbx.traceback_text
        raw, parsed, is_strict, elapsed = diagnose_traceback(
            model, tokenizer, buggy_code, tb_text, max_new_tokens=args.max_new_tokens
        )
        print(f"Elapsed: {elapsed:.2f}s | StrictJSON: {is_strict}")
        print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else raw)
        return

    for case in DEMO_CASES:
        print("=" * 72)
        print(case["title"])
        sbx_err = run_in_sandbox(case["buggy_code"], case["trigger_test"], timeout_sec=3.0)
        raw, parsed, is_strict, elapsed = diagnose_traceback(
            model, tokenizer, case["buggy_code"], sbx_err.traceback_text, max_new_tokens=args.max_new_tokens
        )
        num_lines = len(case["buggy_code"].rstrip("\n").splitlines())
        schema_ok, errs = validate_prediction_schema(parsed, max_line=num_lines) if parsed else (False, ["parse failed"])
        print(f"Latency: {elapsed:.2f}s | StrictJSON: {is_strict} | SchemaOK: {schema_ok}")
        print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else raw)
        if not schema_ok:
            print(f"Schema errors: {errs}")
        elif args.verify_fix and parsed is not None:
            patched, p_err = apply_single_line_patch(
                case["buggy_code"], parsed["faulty_line"], parsed["fixed_line"]
            )
            if p_err or patched is None:
                print(f"[Sandbox Verify] Patch syntax FAILED: {p_err}")
            else:
                full_test = case["trigger_test"] + "\n" + case["regression_test"] + "\n"
                verify_res = run_in_sandbox(patched, full_test, timeout_sec=3.0)
                print(f"[Sandbox Verify] Patch Exec Pass: {verify_res.passed}")


if __name__ == "__main__":
    main()
