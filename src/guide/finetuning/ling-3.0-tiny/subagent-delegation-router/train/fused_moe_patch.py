#!/usr/bin/env python3
"""Zero-CPU-Sync Fused MoE and Masked LM-Head Patch for Ling-3.0-tiny (BailingMoeV3ForCausalLM).

Adapted from the verified open-schema-tool-router optimization for Ling-3.0-tiny:
  1. `patch_ling3_fused_moe`: Packs the 128 frozen BF16/FP16 routed experts per MoE layer
     into contiguous 3D buffers (`w_gate_up`, `w_down`) and executes them via PyTorch native
     `torch._grouped_mm` (with chunked `bmm` fallback), eliminating 2,944 GPU->CPU syncs per
     forward pass with 0 MB extra VRAM.
  2. `patch_ling3_fast_lm_head`: Ling-3.0-tiny has a 157,184-token vocabulary. Slicing
     `hidden_states` before `lm_head` so inference projects only the last token and
     completion-only SFT training projects only supervised (`labels != -100`) tokens cuts
     peak logits VRAM from ~3-5 GB down to <0.2 GB — enabling native BF16 LoRA on a single
     24GB A10/4090/L4 GPU as well as lower peak VRAM for 4-bit QLoRA on 16GB T4 GPUs.
"""

from __future__ import annotations

import gc
import types

import torch
import torch.nn.functional as F
from torch import nn


def _has_grouped_mm() -> bool:
    return hasattr(torch, "_grouped_mm")


def _fused_moe_compute(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    use_grouped_mm: bool = True,
) -> torch.Tensor:
    """Exact math equivalent to BailingMoeV3SparseMoeBlock routed experts."""
    num_tokens, hidden = x.shape
    top_k = topk_idx.shape[1]
    num_experts = w_gate_up.shape[0]
    flat_idx = topk_idx.reshape(-1)
    m_total = flat_idx.shape[0]

    # Fast path for single-token / tiny decode steps (bs=1..2 -> m_total <= 16)
    if m_total <= 16 and not x.requires_grad:
        x_exp = x.repeat_interleave(top_k, dim=0).unsqueeze(1)
        w1 = w_gate_up.index_select(0, flat_idx)
        gate_up = torch.bmm(x_exp, w1)
        gate, up = gate_up.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        w2 = w_down.index_select(0, flat_idx)
        out = torch.bmm(mid, w2).squeeze(1)
        return (
            out.view(num_tokens, top_k, hidden)
            .to(topk_weight.dtype)
            .mul(topk_weight.unsqueeze(-1))
            .sum(dim=1)
            .to(x.dtype)
        )

    # High-throughput path via native PyTorch `torch._grouped_mm` (eval + autograd train)
    if use_grouped_mm:
        order = torch.argsort(flat_idx, stable=False)
        token_order = order // top_k
        sorted_x = x.index_select(0, token_order).contiguous()
        counts = torch.bincount(flat_idx, minlength=num_experts)
        offs = counts.cumsum(dim=0, dtype=torch.int32)

        gate_up = torch._grouped_mm(sorted_x, w_gate_up, offs=offs)
        gate, up = gate_up.chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()
        sorted_out = torch._grouped_mm(mid, w_down, offs=offs)

        unsorted = torch.empty_like(sorted_out)
        unsorted.index_copy_(0, order, sorted_out)
        return (
            unsorted.view(num_tokens, top_k, hidden)
            .to(topk_weight.dtype)
            .mul(topk_weight.unsqueeze(-1))
            .sum(dim=1)
            .to(x.dtype)
        )

    # Safe fallback when _grouped_mm is unavailable: chunked bmm
    x_exp = x.repeat_interleave(top_k, dim=0)
    chunks = []
    step = 32
    for s in range(0, m_total, step):
        e = min(s + step, m_total)
        idx_c = flat_idx[s:e]
        xc = x_exp[s:e].unsqueeze(1)
        gu = torch.bmm(xc, w_gate_up.index_select(0, idx_c))
        g, u = gu.chunk(2, dim=-1)
        mc = F.silu(g) * u
        oc = torch.bmm(mc, w_down.index_select(0, idx_c)).squeeze(1)
        chunks.append(oc)
    out = torch.cat(chunks, dim=0)
    return (
        out.view(num_tokens, top_k, hidden)
        .to(topk_weight.dtype)
        .mul(topk_weight.unsqueeze(-1))
        .sum(dim=1)
        .to(x.dtype)
    )


def _patched_moe_forward(self, hidden_states: torch.Tensor):
    identity = hidden_states
    bsz, seq_len, h = hidden_states.shape
    topk_idx, topk_weight, router_logits = self.gate(hidden_states)
    x_flat = hidden_states.reshape(-1, h)
    y = _fused_moe_compute(
        x_flat,
        topk_idx,
        topk_weight,
        self._fused_w_gate_up,
        self._fused_w_down,
        use_grouped_mm=self._use_grouped_mm,
    ).view(bsz, seq_len, h)
    if self.config.num_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))


def patch_ling3_fused_moe(model: nn.Module, verify_grouped_mm: bool = True) -> int:
    """Replace non-quantized BF16/FP16 BailingMoeV3SparseMoeBlock routed experts with 3D buffers."""
    use_gmm = _has_grouped_mm()
    patched = 0

    for _, module in model.named_modules():
        if module.__class__.__name__ != "BailingMoeV3SparseMoeBlock":
            continue
        if not hasattr(module, "experts") or len(module.experts) == 0:
            continue
        e0 = module.experts[0]
        if not (
            isinstance(e0.gate_proj, nn.Linear)
            and e0.gate_proj.weight.dtype in (torch.bfloat16, torch.float16)
        ):
            continue

        with torch.no_grad():
            w_gate_t = torch.stack(
                [e.gate_proj.weight.data.t() for e in module.experts], dim=0
            )
            w_up_t = torch.stack(
                [e.up_proj.weight.data.t() for e in module.experts], dim=0
            )
            w_gate_up = torch.cat([w_gate_t, w_up_t], dim=-1).contiguous()
            del w_gate_t, w_up_t
            w_down = torch.stack(
                [e.down_proj.weight.data.t() for e in module.experts], dim=0
            ).contiguous()

        if patched == 0 and use_gmm and verify_grouped_mm:
            try:
                test_x = torch.randn(
                    16,
                    w_gate_up.shape[1],
                    device=w_gate_up.device,
                    dtype=w_gate_up.dtype,
                )
                test_offs = torch.zeros(
                    w_gate_up.shape[0], device=w_gate_up.device, dtype=torch.int32
                )
                test_offs[0] = 8
                test_offs[1:] = 16
                _ = torch._grouped_mm(test_x, w_gate_up, offs=test_offs)
                if w_gate_up.is_cuda:
                    torch.cuda.synchronize()
            except (RuntimeError, NotImplementedError, AttributeError) as exc:
                print(
                    f"[FusedMoE] torch._grouped_mm unavailable ({exc}); falling back to chunked bmm."
                )
                use_gmm = False

        module.register_buffer("_fused_w_gate_up", w_gate_up, persistent=False)
        module.register_buffer("_fused_w_down", w_down, persistent=False)
        module._use_grouped_mm = use_gmm
        module.experts = nn.ModuleList()
        module.forward = types.MethodType(_patched_moe_forward, module)
        patched += 1

    if patched > 0:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[FusedMoE] Patched {patched} MoE layers (grouped_mm={use_gmm}, 0 CPU syncs)."
        )
    return patched


def patch_ling3_fast_lm_head(model: nn.Module) -> bool:
    """Slice hidden_states before lm_head for last-token inference and masked-completion training."""
    target = model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        target = model.base_model.model
    if target.__class__.__name__ != "BailingMoeV3ForCausalLM":
        return False
    if getattr(target, "_fast_lm_head_patched", False):
        return True

    orig_forward = target.forward

    def _fast_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
        return_dict=None,
        num_items_in_batch=None,
        **kwargs,
    ):
        if getattr(self, "num_nextn_predict_layers", 0) > 0:
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                output_router_logits=output_router_logits,
                return_dict=return_dict,
                **kwargs,
            )

        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else self.config.output_router_logits
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0]
        loss = None
        logits = None

        if labels is not None:
            shift_hidden = hidden_states[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous().to(hidden_states.device)
            active_mask = shift_labels != -100
            num_active = int(active_mask.sum().item())
            if num_active > 0:
                active_hidden = shift_hidden[active_mask]
                active_labels = shift_labels[active_mask]
                active_logits = self.lm_head(active_hidden).float()
                if num_items_in_batch is not None:
                    loss = (
                        F.cross_entropy(active_logits, active_labels, reduction="sum")
                        / num_items_in_batch
                    )
                else:
                    loss = F.cross_entropy(
                        active_logits, active_labels, reduction="mean"
                    )
                logits = active_logits[:1].unsqueeze(0).detach()
            else:
                dummy_logits = self.lm_head(hidden_states[:, :1, :]).float()
                loss = dummy_logits.sum() * 0.0
                logits = dummy_logits.detach()
        elif not self.training:
            logits_to_keep = kwargs.get("logits_to_keep", 1)
            if (
                isinstance(logits_to_keep, int)
                and logits_to_keep > 0
                and hidden_states.shape[1] > logits_to_keep
            ):
                hidden_states = hidden_states[:, -logits_to_keep:, :]
            logits = self.lm_head(hidden_states).float()
        else:
            logits = self.lm_head(hidden_states).float()

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    target.forward = types.MethodType(_fast_forward, target)
    target._fast_lm_head_patched = True
    print(
        "[FastLMHead] Patched BailingMoeV3ForCausalLM "
        "(last-token inference & masked-completion training)."
    )
    return True


def patch_ling3_fast_all(model: nn.Module, apply_fused_moe: bool = True) -> int:
    """Apply Fused MoE (when BF16/FP16) and Fast LM Head patches."""
    patched = patch_ling3_fused_moe(model) if apply_fused_moe else 0
    patch_ling3_fast_lm_head(model)
    return patched
