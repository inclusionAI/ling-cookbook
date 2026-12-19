#!/usr/bin/env python3
"""Unified Ling-3.0-tiny loader supporting ModelScope/HuggingFace and BF16/4-bit QLoRA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from fused_moe_patch import patch_ling3_fast_all
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL_ID = "inclusionAI/Ling-3.0-tiny"


def detect_gpu_info() -> dict[str, Any]:
    """Return GPU name and total VRAM in GiB (or CPU fallback metadata)."""
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device_name": "CPU", "vram_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "device_name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
    }


def resolve_precision(requested: str, vram_gb: float) -> str:
    """Resolve `auto` precision to `bf16` (>=20 GiB VRAM) or `4bit` (<20 GiB VRAM)."""
    req = requested.strip().lower()
    if req in ("bf16", "4bit"):
        return req
    if req == "auto":
        return "bf16" if vram_gb >= 20.0 else "4bit"
    raise ValueError(
        f"Unsupported precision={requested!r}; expected one of bf16, 4bit, auto"
    )


def resolve_model_path(
    model_id: str, source: str = "modelscope", cache_dir: str | None = None
) -> str:
    """Resolve local path or download from ModelScope / pass through to Hugging Face Hub."""
    local_candidate = Path(model_id)
    if local_candidate.exists():
        return str(local_candidate.resolve())

    src = source.strip().lower()
    if src == "huggingface":
        return model_id
    if src == "modelscope":
        try:
            from modelscope import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "modelscope package is required for --source modelscope. "
                "Install with `pip install modelscope>=1.20.0` or pass `--source huggingface`."
            ) from exc
        print(f"[ModelLoader] Resolving {model_id} from ModelScope...")
        kwargs: dict[str, Any] = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        local_dir = snapshot_download(model_id, **kwargs)
        print(f"[ModelLoader] Ready at local path: {local_dir}")
        return str(local_dir)
    raise ValueError(
        f"Unsupported source={source!r}; expected 'modelscope' or 'huggingface'"
    )


def collect_stop_token_ids(tokenizer: Any) -> list[int]:
    """Collect Ling-3.0-tiny EOS and role-end token IDs cleanly."""
    eos_ids = [
        tid for tid in [tokenizer.eos_token_id] if isinstance(tid, int) and tid >= 0
    ]
    for tok_name in ("<|role_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if (
            isinstance(tid, int)
            and tid >= 0
            and tid != tokenizer.unk_token_id
            and tid not in eos_ids
        ):
            eos_ids.append(tid)
    return eos_ids


def load_ling3_model_and_tokenizer(
    model_id: str = DEFAULT_MODEL_ID,
    source: str = "modelscope",
    precision: str = "auto",
    adapter_path: str | None = None,
    merge_adapter: bool = False,
    for_training: bool = False,
    cache_dir: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Ling-3.0-tiny tokenizer + model with FusedMoE (BF16) and FastLMHead patches."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    gpu_info = detect_gpu_info()
    resolved_precision = resolve_precision(precision, gpu_info["vram_gb"])
    resolved_path = resolve_model_path(model_id, source=source, cache_dir=cache_dir)

    print(
        f"[ModelLoader] GPU={gpu_info['device_name']} ({gpu_info['vram_gb']} GB) | "
        f"source={source} | precision={resolved_precision}"
    )

    tokenizer = AutoTokenizer.from_pretrained(resolved_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if resolved_precision == "4bit":
        compute_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["torch_dtype"] = compute_dtype
        load_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["device_map"] = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(resolved_path, **load_kwargs)

    if adapter_path:
        from peft import PeftModel

        print(f"[ModelLoader] Loading LoRA adapter from {adapter_path}")
        model = PeftModel.from_pretrained(
            model, str(adapter_path), is_trainable=for_training
        )
        if merge_adapter and resolved_precision == "bf16" and not for_training:
            print(
                "[ModelLoader] Merging LoRA adapter into BF16 base weights for zero-overhead inference"
            )
            model = model.merge_and_unload()

    # Apply FusedMoE only on non-quantized BF16/FP16 weights; FastLMHead works in both modes
    patched_moe = patch_ling3_fast_all(
        model, apply_fused_moe=(resolved_precision == "bf16")
    )

    if for_training:
        model.config.use_cache = False
    else:
        model.eval()
        model.config.use_cache = True

    meta = {
        **gpu_info,
        "model_id": model_id,
        "resolved_path": resolved_path,
        "source": source,
        "precision": resolved_precision,
        "patched_moe_layers": patched_moe,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "merged": bool(adapter_path and merge_adapter and resolved_precision == "bf16"),
    }
    return model, tokenizer, meta
