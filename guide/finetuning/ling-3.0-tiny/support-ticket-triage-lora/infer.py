#!/usr/bin/env python3
"""Run greedy inference for the base model or a trained LoRA adapter.

Outputs JSONL records with ``id``, ``raw`` (leading JSON object if found),
``raw_model_output`` and ``elapsed_s``; feed them directly to
``eval/evaluate.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=os.environ.get("LING_MODEL_DIR", "inclusionAI/Ling-3.0-tiny"))
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the full file")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--use-cache", action="store_true",
                        help="enable KV cache decoding; disabled by default to match the "
                             "pinned checkpoint's full-prefix regression-tested path")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def first_json_object(text: str) -> str | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1:].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    if not stripped.startswith("{"):
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict):
        return None
    return stripped[:end]


def main() -> None:
    args = parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required for inference with this recipe")
    local_only = Path(args.model_dir).exists()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, trust_remote_code=True, local_files_only=local_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {
        "trust_remote_code": True,
        "local_files_only": local_only,
        "torch_dtype": torch.bfloat16,
        "device_map": {"": 0},
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
    }
    if args.precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, **kwargs)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    rows = load_jsonl(args.data)
    if args.limit > 0:
        rows = rows[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started_all = time.monotonic()
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, 1):
            prompt = tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            prompt_tensor = torch.tensor([prompt], device="cuda", dtype=torch.long)
            started = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=prompt_tensor,
                    attention_mask=torch.ones_like(prompt_tensor),
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=args.use_cache,
                )
            elapsed = time.monotonic() - started
            decoded = tokenizer.decode(generated[0][len(prompt):], skip_special_tokens=True)
            record = {
                "id": row["id"],
                "raw": first_json_object(decoded) or decoded,
                "raw_model_output": decoded,
                "elapsed_s": round(elapsed, 4),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 10 == 0 or index == len(rows):
                print(f"[{index}/{len(rows)}] {elapsed:.2f}s {decoded[:100]!r}", flush=True)

    meta = {
        "model_dir": args.model_dir,
        "adapter": str(args.adapter) if args.adapter else None,
        "precision": args.precision,
        "data": str(args.data),
        "rows": len(rows),
        "max_new_tokens": args.max_new_tokens,
        "use_cache": bool(args.use_cache),
        "elapsed_s": round(time.monotonic() - started_all, 2),
    }
    meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({len(rows)} rows) in {meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
