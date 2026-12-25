"""Shared Ling-3.0-tiny (BailingMoeV3) fine-tuning utilities.

Handles three architecture-specific details critical for stable training:
1. Dynamic LoRA target discovery across KDA layers (q/k/v/o_proj), MLA layers
   (q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, dense), and shared/routed experts,
   while explicitly EXCLUDING and FREEZING MoE router gates to prevent routing collapse.
2. Assistant-only label masking + sliced lm_head Cross-Entropy loss (saves 6-8 GB VRAM
   at 16K-32K sequence lengths on 2x5090).
3. Canonical `enable_thinking=False` chat template formatting.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer
from transformers.cache_utils import DynamicCache


def ensure_bailing_transformers_compat() -> None:
    """Apply lightweight runtime shims so `modeling_bailing_moe_v3.py` works on transformers 5.x."""
    import transformers.modeling_rope_utils as mru
    import transformers.utils.import_utils as iu

    if not hasattr(iu, "is_torch_fx_available"):
        iu.is_torch_fx_available = lambda: False

    if "default" not in mru.ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config, device=None, seq_len=None, **kwargs):
            base = getattr(config, "rope_theta", None) or (
                getattr(config, "rope_parameters", None) or {}
            ).get("rope_theta", 10000.0)
            partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
            head_dim = getattr(config, "head_dim", None) or (
                config.hidden_size // config.num_attention_heads
            )
            dim = int(head_dim * partial_rotary_factor)
            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim)
            )
            return inv_freq, 1.0

        mru.ROPE_INIT_FUNCTIONS["default"] = _default_rope_init


def fix_bailing_rotary_buffers(model: nn.Module) -> None:
    """Recompute non-persistent `rotary_emb.inv_freq` if zeroed by transformers 5.x meta-device init."""
    backbone = getattr(model, "model", model)
    rotary = getattr(backbone, "rotary_emb", None)
    if rotary is None or not hasattr(rotary, "inv_freq"):
        return
    if torch.all(rotary.inv_freq == 0):
        dev = rotary.inv_freq.device
        inv_freq, attn_scale = rotary.rope_init_fn(rotary.config, device=dev)
        rotary.inv_freq = inv_freq.to(torch.float32)
        rotary.attention_scaling = attn_scale


class LingHybridCache(DynamicCache):
    """DynamicCache subclass for 3:1 KDA+MLA models on transformers 5.x.

    KDA layers store a fixed-shape `[B, H, D, D]` recurrent state in `.keys`; calling
    `get_seq_length(layer_idx=0)` would misreport `head_dim` as `seq_len`. This delegates
    default length queries to the first MLA softmax layer (`layer_group_size - 1`).
    """

    def __init__(self, softmax_layer_idx: int = 3) -> None:
        super().__init__()
        self._softmax_layer_idx = softmax_layer_idx

    def get_seq_length(self, layer_idx: int = 0) -> int:
        idx = self._softmax_layer_idx if layer_idx == 0 else layer_idx
        if len(self.layers) <= idx or self.layers[idx].keys is None:
            return 0
        return int(self.layers[idx].keys.shape[-2])


def load_ling_model_and_tokenizer(
    model_id: str,
    dtype: torch.dtype = torch.bfloat16,
    quantization_config: Any | None = None,
    device_map: str | dict | None = "auto",
    attn_implementation: str = "eager",
):
    """Load `inclusionAI/Ling-3.0-tiny` cleanly on both transformers 4.x and 5.x."""
    from huggingface_hub import hf_hub_download

    ensure_bailing_transformers_compat()
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model_type = str(getattr(config, "model_type", "")).lower()
    if attn_implementation == "sdpa" and "bailing" in model_type:
        warnings.warn(
            "Overriding attn_implementation='sdpa' -> 'eager' for BailingMoeV3: "
            "upstream modeling_bailing_moe_v3.py hardcodes eager_attention_forward (L693) "
            "while _prepare_4d_causal_attention_mask_for_sdpa (L1338) returns None without "
            "padding, silently turning MLA layers into bidirectional attention.",
            stacklevel=2,
        )
        attn_implementation = "eager"
    # Prevent transformers 5.x from replacing `rope_scaling: null` with a dict missing `"factor"`
    try:
        cfg_file = Path(model_id) / "config.json"
        if not cfg_file.exists():
            cfg_file = Path(hf_hub_download(model_id, "config.json"))
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if raw_cfg.get("rope_scaling") is None:
            config.rope_scaling = None
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Could not inspect raw config.json for rope_scaling: {exc}", stacklevel=2)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "config": config,
        "trust_remote_code": True,
        "attn_implementation": attn_implementation,
    }
    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config
    else:
        load_kwargs["dtype"] = dtype
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    fix_bailing_rotary_buffers(model)
    backbone = getattr(model, "model", model)
    if getattr(backbone, "_use_sdpa", False):
        warnings.warn(
            "Backbone still reported _use_sdpa=True; forcing _use_sdpa=False for strict causal masking.",
            stacklevel=2,
        )
        backbone._use_sdpa = False
    return model, tokenizer


def check_causal_mask_integrity(
    model: nn.Module,
    tokenizer: Any,
    seq_len: int = 128,
) -> dict[str, Any]:
    """Fail-fast probe verifying position `t` cannot attend to future token `t+1`.

    Detects upstream `modeling_bailing_moe_v3.py` (L693/L1338) bidirectional leaks under
    both `attention_mask=ones` and `attention_mask=None`.
    """
    if seq_len < 4:
        raise ValueError(f"seq_len must be >= 4, got {seq_len}")
    device = next(model.parameters()).device
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 0) or getattr(tokenizer, "vocab_size", 10000))
    hi = min(5000, max(102, vocab_size - 10))
    seed_ids = tokenizer('{"modality": "code_log", "relevance": "high", "kept_blocks": ["B001"]}', add_special_tokens=False)["input_ids"]
    if not seed_ids:
        seed_ids = [100 + (i % max(1, hi - 100)) for i in range(seq_len - 1)]
    prefix_ids = (seed_ids * ((seq_len - 1 + len(seed_ids) - 1) // len(seed_ids)))[: seq_len - 1]
    candidates = [t for t in (314, 271, 577, 123, 456) if t < hi and t != prefix_ids[-1]]
    tok_a, tok_b = candidates[0], candidates[1]

    ids_a = torch.tensor([prefix_ids + [tok_a]], dtype=torch.long, device=device)
    ids_b = torch.tensor([prefix_ids + [tok_b]], dtype=torch.long, device=device)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else contextlib.nullcontext()
    )
    was_training = model.training
    model.eval()
    results: dict[str, dict[str, Any]] = {}
    try:
        for mode in ("ones", "none"):
            mask = torch.ones_like(ids_a) if mode == "ones" else None
            with torch.no_grad(), amp_ctx:
                logits_a = model(input_ids=ids_a, attention_mask=mask, use_cache=False).logits
                logits_b = model(input_ids=ids_b, attention_mask=mask, use_cache=False).logits
            p_a = F.softmax(logits_a[0, -2].float(), dim=-1)
            p_b = F.softmax(logits_b[0, -2].float(), dim=-1)
            p_a_under_a = float(p_a[tok_a].item())
            p_a_under_b = float(p_b[tok_a].item())
            p_b_under_b = float(p_b[tok_b].item())
            p_b_under_a = float(p_a[tok_b].item())
            future_copy_jump = max(abs(p_a_under_a - p_a_under_b), abs(p_b_under_b - p_b_under_a))
            logit_diff_pos_0 = float((logits_a[0, 0].float() - logits_b[0, 0].float()).abs().max().item())
            prob_diff_pos_0 = float(
                (F.softmax(logits_a[0, 0].float(), dim=-1) - F.softmax(logits_b[0, 0].float(), dim=-1)).abs().max().item()
            )
            logit_diff_pos_m2 = float((logits_a[0, -2].float() - logits_b[0, -2].float()).abs().max().item())
            results[f"mask_{mode}"] = {
                "passed": bool(future_copy_jump < 0.05 and prob_diff_pos_0 < 0.02 and logit_diff_pos_0 < 0.5),
                "future_copy_jump": round(future_copy_jump, 6),
                "p_a_under_a": round(p_a_under_a, 6),
                "p_a_under_b": round(p_a_under_b, 6),
                "p_b_under_b": round(p_b_under_b, 6),
                "p_b_under_a": round(p_b_under_a, 6),
                "logit_diff_pos_0": round(logit_diff_pos_0, 6),
                "prob_diff_pos_0": round(prob_diff_pos_0, 6),
                "logit_diff_pos_m2": round(logit_diff_pos_m2, 6),
            }
    finally:
        if was_training:
            model.train()

    backbone = getattr(model, "model", model)
    use_sdpa_flag = bool(getattr(backbone, "_use_sdpa", False))
    return {
        "is_causal": bool(
            not use_sdpa_flag and results["mask_ones"]["passed"] and results["mask_none"]["passed"]
        ),
        "use_sdpa_flag": use_sdpa_flag,
        "seq_len": seq_len,
        "mask_ones": results["mask_ones"],
        "mask_none": results["mask_none"],
    }

# Exact leaf module names that should NEVER receive LoRA adapters
_EXCLUDED_LEAF_NAMES = {
    "lm_head",
    "embed_tokens",
    "gate",      # MoE router gate (e.g. mlp.gate)
    "router",    # Alternative router naming
    "score",
}

# Known KDA + MLA + FFN projection leaf names in BailingMoeV3 / Ling-3.0-tiny
_PREFERRED_LINEAR_LEAVES = {
    # KDA linear-attention projections
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "f_proj",
    "g_proj",
    "a_proj",
    "b_proj",
    # MLA latent-attention projections
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "dense",
    "query_key_value",
    # Shared / un-fused expert MLP projections
    "gate_proj",
    "up_proj",
    "down_proj",
}


def _is_linear_like(module: nn.Module) -> bool:
    if isinstance(module, nn.Linear):
        return True
    cls_name = module.__class__.__name__.lower()
    return "linear4bit" in cls_name or "linear8bit" in cls_name


def discover_bailing_lora_targets(
    model: nn.Module,
    include_fused_experts: bool = True,
    include_routed_experts: bool = False,
) -> tuple[list[str], list[str]]:
    """Inspect a loaded Ling-3.0-tiny model and return (target_modules, target_parameters).

    Returns EXACT full module names (not leaf names) so PEFT never accidentally wraps the
    128 routed experts per layer (`mlp.experts.N.*`), which would inflate trainable params
    from ~0.5% to ~7% and blow up activation memory. Routed experts are only included when
    `include_routed_experts=True`. Always skips `lm_head`, `embed_tokens`, and MoE routers.
    """
    discovered: set[str] = set()
    for full_name, module in model.named_modules():
        if not _is_linear_like(module):
            continue
        leaf = full_name.split(".")[-1]
        if leaf in _EXCLUDED_LEAF_NAMES:
            continue
        # Double-guard against router projections named e.g. `moe_gate`
        if "router" in full_name.lower() or full_name.endswith(".mlp.gate"):
            continue
        if not include_routed_experts and ".experts." in full_name:
            continue
        if leaf in _PREFERRED_LINEAR_LEAVES:
            discovered.add(full_name)

    # Fallback if a revision uses unexpected projection names: grab all non-excluded linears
    if not discovered:
        for full_name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            leaf = full_name.split(".")[-1]
            if leaf in _EXCLUDED_LEAF_NAMES or "router" in full_name.lower():
                continue
            if not include_routed_experts and ".experts." in full_name:
                continue
            discovered.add(full_name)
    discovered_leaves = discovered

    fused_expert_params: list[str] = []
    if include_fused_experts:
        for param_name, param in model.named_parameters():
            if param.ndim == 3 and "experts" in param_name and (
                "gate_up_proj" in param_name or "down_proj" in param_name
            ):
                # Store suffix pattern understood by newer PEFT `target_parameters`
                suffix = ".".join(param_name.split(".")[-3:])
                if suffix not in fused_expert_params:
                    fused_expert_params.append(suffix)

    return sorted(discovered_leaves), sorted(fused_expert_params)


def build_lora_config(
    model: nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    include_fused_experts: bool = True,
):
    """Build a PEFT LoraConfig tailored to the exact loaded Ling-3.0-tiny architecture."""
    from peft import LoraConfig

    target_modules, target_params = discover_bailing_lora_targets(
        model, include_fused_experts=include_fused_experts
    )
    kwargs: dict[str, Any] = {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": target_modules,
    }

    # Only pass `target_parameters` if installed PEFT supports 3D fused MoE expert LoRA
    if target_params and "target_parameters" in inspect.signature(LoraConfig.__init__).parameters:
        kwargs["target_parameters"] = target_params

    # Summarize exact full names by leaf for readable logging
    leaf_summary = sorted({name.split(".")[-1] for name in target_modules})
    print(f"LoRA will wrap {len(target_modules)} modules (leaves: {leaf_summary})", flush=True)
    return LoraConfig(**kwargs), leaf_summary, target_params


def freeze_moe_routers(model: nn.Module) -> int:
    """Ensure all MoE router/gate parameters remain frozen to prevent expert collapse."""
    frozen = 0
    for name, param in model.named_parameters():
        parts = name.split(".")
        is_router = (
            "router" in name.lower()
            or (len(parts) >= 2 and parts[-2] == "gate" and "gate_proj" not in name)
        )
        if is_router and param.requires_grad:
            param.requires_grad = False
            frozen += 1
    return frozen


def apply_ling_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Apply Ling-3.0-tiny chat template with deterministic `enable_thinking` control."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def tokenize_assistant_only_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_seq_length: int,
    enable_thinking: bool = False,
    drop_if_truncated: bool = True,
) -> dict[str, list[int]] | None:
    """Tokenize conversation and mask all non-assistant tokens to -100.

    Returns `None` when `drop_if_truncated=True` and the full sequence exceeds
    `max_seq_length` (never silently truncates gold evidence blocks inside the prompt).
    """
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Training conversation must end with role='assistant'")

    prompt_text = apply_ling_chat_template(
        tokenizer,
        messages[:-1],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    full_text = apply_ling_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )

    if not full_text.startswith(prompt_text):
        raise ValueError("Rendered prompt is not a strict prefix of full conversation")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
        full_ids.append(tokenizer.eos_token_id)

    if len(full_ids) > max_seq_length:
        if drop_if_truncated:
            return None
        assistant_len = max(1, len(full_ids) - len(prompt_ids))
        keep_prompt = max(64, max_seq_length - assistant_len)
        full_ids = prompt_ids[:keep_prompt] + full_ids[len(prompt_ids) :]
        prompt_len = keep_prompt
    else:
        prompt_len = len(prompt_ids)

    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


class AssistantOnlyLossTrainer(Trainer):
    """Memory-efficient SFT Trainer that projects `lm_head` ONLY on non-masked assistant tokens.

    At 32K sequence length with ~150-token JSON targets, this avoids materializing a
    `[1, 32768, vocab_size]` logits tensor (~8-10 GB in FP32/BF16), making 32K BF16 LoRA SFT
    fit comfortably on 2x RTX 5090 (32GB).
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if labels is None or return_outputs:
            return super().compute_loss(model, inputs, return_outputs=return_outputs)

        unwrapped = model.module if hasattr(model, "module") else model
        base_peft = unwrapped.base_model.model if hasattr(unwrapped, "base_model") else unwrapped
        backbone = getattr(base_peft, "model", None)
        lm_head = getattr(base_peft, "lm_head", None)

        if backbone is None or lm_head is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs)

        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        backbone_out = backbone(**model_inputs, use_cache=False)
        hidden_states = backbone_out[0]  # [B, L, H]

        # Next-token shift: predict token t+1 from hidden state t
        shift_hidden = hidden_states[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        active_mask = shift_labels != -100
        if not active_mask.any():
            loss = hidden_states.sum() * 0.0
            return loss

        active_hidden = shift_hidden[active_mask]      # [N_active, H] (~150 tokens!)
        active_labels = shift_labels[active_mask]      # [N_active]
        active_logits = lm_head(active_hidden).float() # [N_active, V]

        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(active_logits.device)
                if isinstance(num_items_in_batch, torch.Tensor)
                else float(num_items_in_batch)
            )
            loss = F.cross_entropy(active_logits, active_labels, reduction="sum") / denom
        else:
            loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
        return loss


def pad_collate_fn(pad_token_id: int):
    """Dynamic batch padding collator for variable-length tokenized SFT samples."""

    def _collate(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate
