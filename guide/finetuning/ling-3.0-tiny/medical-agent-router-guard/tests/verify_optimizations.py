#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_optimizations.py - Phase 2 Numerical Correctness & VRAM/Throughput Verification
for FusedMoE (`patch_ling3_fused_moe`), Masked LM Head (`patch_ling3_fast_lm_head`),
and Completion-Only Label Masking (`PadCollator`).

Modes:
  1. Default (CPU or GPU, runs in <3s):
     Constructs a faithful small-scale Toy `BailingMoeV3ForCausalLM` (exact class names & forward
     contract as Ling-3.0-tiny) with frozen routed experts, frozen router gate, and trainable
     attention/shared-expert LoRA-style linear adapters, then compares:
       - Native vs FusedMoE forward outputs (max/mean abs diff, cosine similarity)
       - Native full lm_head vs Masked LM Head loss (reduction="mean" and num_items_in_batch)
       - End-to-end backward trainable parameter gradients (max/mean abs diff, relative error)
       - Effective token count & Label Mask (-100) / PadCollator alignment verification
     Note: Toy model tests verify mathematical/autograd equivalence ONLY; they are NOT used to
     extrapolate real 7.9B VRAM or throughput gains.

  2. Real-model single-step GPU benchmark (`--real-model-id /path/to/Ling-3.0-tiny`):
     Measures single-step peak VRAM and step throughput of Native vs Optimized on actual A10 GPU.
     If the unpatched native model OOMs on 24GB GPU, catches torch.cuda.OutOfMemoryError and logs
     the exact boundary honestly.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "train"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train.fused_moe_patch import patch_ling3_fast_all
from train.train_lora import PadCollator


# ---------------------------------------------------------------------------
# Faithful small-scale Toy BailingMoeV3 modules (exact class names & contract)
# ---------------------------------------------------------------------------
class _ToyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyGate(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.02)
        self.top_k = top_k

    def forward(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(x.float(), self.weight.float())
        probs = F.softmax(logits, dim=-1)
        topk_weight, topk_idx = torch.topk(probs, self.top_k, dim=-1, sorted=False)
        topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True)
        return topk_idx, topk_weight.to(hidden_states.dtype), logits


class BailingMoeV3SparseMoeBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.config = SimpleNamespace(num_shared_experts=1)
        self.gate = _ToyGate(hidden, num_experts, top_k)
        self.experts = nn.ModuleList([_ToyMLP(hidden, inter) for _ in range(num_experts)])
        self.shared_experts = _ToyMLP(hidden, inter)

    def forward(self, hidden_states: torch.Tensor):
        identity = hidden_states
        bsz, seq_len, h = hidden_states.shape
        topk_idx, topk_weight, router_logits = self.gate(hidden_states)
        x_flat = hidden_states.reshape(-1, h)
        y = torch.zeros_like(x_flat)
        for tok_i in range(x_flat.shape[0]):
            acc = torch.zeros(h, device=x_flat.device, dtype=torch.float32)
            for k in range(topk_idx.shape[1]):
                e_idx = int(topk_idx[tok_i, k].item())
                w = topk_weight[tok_i, k].float()
                acc = acc + w * self.experts[e_idx](x_flat[tok_i : tok_i + 1]).squeeze(0).float()
            y[tok_i] = acc.to(x_flat.dtype)
        y = y.view(bsz, seq_len, h)
        if self.config.num_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y, (router_logits.view(bsz, seq_len, -1), topk_idx.view(bsz, seq_len, -1))


class _ToyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.attn_proj = nn.Linear(hidden, hidden, bias=False)
        self.moe = BailingMoeV3SparseMoeBlock(hidden, inter, num_experts=num_experts, top_k=top_k)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        h = h + self.attn_proj(h)
        moe_out, _ = self.moe(h)
        h = self.norm(h + moe_out)
        return SimpleNamespace(
            last_hidden_state=h,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
            __getitem__=lambda self, idx: h if idx == 0 else None,
        )


class _ToyOutputs:
    def __init__(self, h: torch.Tensor):
        self.last_hidden_state = h
        self.past_key_values = None
        self.hidden_states = None
        self.attentions = None

    def __getitem__(self, idx: int):
        if idx == 0:
            return self.last_hidden_state
        raise IndexError(idx)


class _ToyBackboneClean(nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.attn_proj = nn.Linear(hidden, hidden, bias=False)
        self.moe = BailingMoeV3SparseMoeBlock(hidden, inter, num_experts=num_experts, top_k=top_k)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        h = h + self.attn_proj(h)
        moe_out, _ = self.moe(h)
        h = self.norm(h + moe_out)
        return _ToyOutputs(h)


class BailingMoeV3ForCausalLM(nn.Module):
    def __init__(self, vocab: int = 1024, hidden: int = 64, inter: int = 128, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            output_attentions=False,
            output_hidden_states=False,
            output_router_logits=False,
            use_return_dict=True,
        )
        self.num_nextn_predict_layers = 0
        self.model = _ToyBackboneClean(vocab, hidden, inter, num_experts=num_experts, top_k=top_k)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        return_dict=True,
        num_items_in_batch=None,
        **kwargs,
    ):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states).float()
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.shape[-1])
            shift_labels = labels[:, 1:].contiguous().view(-1).to(logits.device)
            if num_items_in_batch is not None:
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / num_items_in_batch
            else:
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
        return SimpleNamespace(loss=loss, logits=logits)


def freeze_like_surgical_lora(model: BailingMoeV3ForCausalLM) -> None:
    """Freeze routed experts, router gate, embed, lm_head; keep attn_proj & shared_experts trainable."""
    for name, p in model.named_parameters():
        if "attn_proj" in name or "shared_experts" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False


def run_toy_verification(device_str: str = "auto") -> Dict[str, Any]:
    torch.manual_seed(42)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    dtype = torch.bfloat16

    native = BailingMoeV3ForCausalLM(vocab=1024, hidden=64, inter=128, num_experts=8, top_k=2).to(device=device, dtype=dtype)
    freeze_like_surgical_lora(native)
    patched = copy.deepcopy(native)
    freeze_like_surgical_lora(patched)

    n_patched = patch_ling3_fast_all(patched)
    assert n_patched == 1, f"Expected 1 patched toy MoE layer, got {n_patched}"

    # Verify PadCollator & effective token masking
    collator = PadCollator(pad_token_id=0)
    raw_batch = [
        {"input_ids": [5, 6, 7, 8, 9, 10], "attention_mask": [1] * 6, "labels": [-100, -100, -100, 8, 9, 10]},
        {"input_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19], "attention_mask": [1] * 9, "labels": [-100, -100, -100, -100, -100, 16, 17, 18, 19]},
    ]
    batch = collator(raw_batch)
    assert batch["input_ids"].shape[1] == 16, f"Expected multiple-of-8 padded len 16, got {batch['input_ids'].shape[1]}"
    assert int((batch["labels"][:, 1:] != -100).sum().item()) == 7, "Expected exactly 7 shifted supervised completion tokens"
    assert int((batch["labels"][batch["attention_mask"] == 0] != -100).sum().item()) == 0, "Padding leaked into labels!"

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    # 1. Forward MoE output alignment (direct comparison on hidden_states)
    native.eval()
    patched.eval()
    with torch.no_grad():
        x_test = torch.randn(2, 16, 64, device=device, dtype=dtype)
        y_native, _ = native.model.moe(x_test)
        y_patched, _ = patched.model.moe(x_test)
        fwd_diff = (y_native.float() - y_patched.float()).abs()
        fwd_cos = F.cosine_similarity(y_native.float().reshape(-1), y_patched.float().reshape(-1), dim=0).item()

        # Inference last-token logits alignment
        logits_nat_last = native(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1:, :]
        logits_pat_last = patched(input_ids=input_ids, attention_mask=attention_mask).logits
        infer_logits_diff = (logits_nat_last - logits_pat_last).abs().max().item()

    # 2 & 3. Training loss & gradient alignment (both reduction="mean" and num_items_in_batch)
    native.train()
    patched.train()
    native.zero_grad()
    patched.zero_grad()

    out_nat = native(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    out_pat = patched(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss_diff_mean = abs(float(out_nat.loss.item()) - float(out_pat.loss.item()))

    out_nat.loss.backward()
    out_pat.loss.backward()

    grad_diffs = {}
    max_grad_abs = 0.0
    max_grad_rel = 0.0
    for (n1, p1), (n2, p2) in zip(native.named_parameters(), patched.named_parameters()):
        if not p1.requires_grad:
            continue
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        g1, g2 = p1.grad.float(), p2.grad.float()
        abs_err = (g1 - g2).abs().max().item()
        rel_err = ((g1 - g2).norm() / (g1.norm() + 1e-8)).item()
        grad_diffs[n1] = {"max_abs_err": round(abs_err, 6), "rel_l2_err": round(rel_err, 6)}
        max_grad_abs = max(max_grad_abs, abs_err)
        max_grad_rel = max(max_grad_rel, rel_err)

    # Also test num_items_in_batch token-normalized loss path
    num_items = torch.tensor(14, device=device)
    loss_nat_norm = native(input_ids=input_ids, attention_mask=attention_mask, labels=labels, num_items_in_batch=num_items).loss
    loss_pat_norm = patched(input_ids=input_ids, attention_mask=attention_mask, labels=labels, num_items_in_batch=num_items).loss
    loss_diff_num_items = abs(float(loss_nat_norm.item()) - float(loss_pat_norm.item()))

    report = {
        "scope": "Toy BailingMoeV3ForCausalLM (vocab=1024, hidden=64, experts=8, top_k=2, bf16) — numerical/autograd equivalence ONLY; does NOT extrapolate 7.9B VRAM/throughput.",
        "device": str(device),
        "dtype": str(dtype),
        "label_mask_and_padding_check": {
            "padded_seq_len": int(batch["input_ids"].shape[1]),
            "multiple_of_8": True,
            "shifted_supervised_tokens": 7,
            "padding_leaked_into_labels": 0,
            "status": "PASS",
        },
        "moe_forward_alignment": {
            "max_abs_diff": round(float(fwd_diff.max().item()), 6),
            "mean_abs_diff": round(float(fwd_diff.mean().item()), 6),
            "cosine_similarity": round(float(fwd_cos), 6),
            "infer_last_token_logits_max_abs_diff": round(float(infer_logits_diff), 6),
        },
        "loss_alignment": {
            "native_loss_mean": round(float(out_nat.loss.item()), 6),
            "patched_loss_mean": round(float(out_pat.loss.item()), 6),
            "abs_diff_mean": round(loss_diff_mean, 6),
            "abs_diff_num_items_in_batch": round(loss_diff_num_items, 6),
        },
        "trainable_gradient_alignment": {
            "max_abs_err_across_params": round(max_grad_abs, 6),
            "max_rel_l2_err_across_params": round(max_grad_rel, 6),
            "per_param": grad_diffs,
        },
        "status": "PASS" if (loss_diff_mean < 5e-2 and max_grad_rel < 5e-2 and fwd_cos > 0.999) else "FAIL",
    }
    return report


def run_real_model_single_step_bench(model_id: str, seq_len: int = 512, batch_size: int = 2) -> Dict[str, Any]:
    """Compare real Ling-3.0-tiny Native vs FusedMoE+MaskedLMHead single training step on GPU."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from train.train_lora import SURGICAL_TARGET_MODULES

    if not torch.cuda.is_available():
        return {"status": "SKIPPED_NO_CUDA"}

    results: Dict[str, Any] = {
        "scope": f"Real {model_id} single fwd+bwd step (bs={batch_size}, seq_len={seq_len}, 32 supervised tokens, bf16, grad_ckpt=True)",
        "gpu": torch.cuda.get_device_name(0),
    }

    input_ids = torch.randint(100, 5000, (batch_size, seq_len), device="cuda")
    attention_mask = torch.ones_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    labels[:, -32:] = input_ids[:, -32:]

    for mode in ("native_unpatched", "optimized_fused_moe_masked_lm_head"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
            )
            model.config.use_cache = False
            if mode == "optimized_fused_moe_masked_lm_head":
                patch_ling3_fast_all(model)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            model = get_peft_model(
                model,
                LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=SURGICAL_TARGET_MODULES),
            )
            model.train()

            # 1 warmup + 3 timed steps
            step_times = []
            for step in range(4):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                out.loss.backward()
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if step >= 1:
                    step_times.append(dt)

            peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            mean_s = round(sum(step_times) / len(step_times), 3)
            tok_s = round((batch_size * seq_len) / mean_s, 1)
            results[mode] = {
                "status": "OK",
                "peak_vram_gb": peak_gb,
                "mean_step_sec": mean_s,
                "tokens_per_sec": tok_s,
                "loss": round(float(out.loss.item()), 4),
            }
            del model
        except torch.cuda.OutOfMemoryError as exc:
            results[mode] = {
                "status": "OOM",
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                "error": str(exc)[:300],
            }
        except Exception as exc:
            results[mode] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify FusedMoE + Masked LM Head numerical correctness and VRAM/throughput.")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--real-model-id", type=str, default=None, help="Optional real Ling-3.0-tiny path for GPU single-step benchmark.")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report: Dict[str, Any] = {"toy_numerical_verification": run_toy_verification(args.device)}
    if args.real_model_id:
        report["real_model_single_step_benchmark"] = run_real_model_single_step_bench(
            args.real_model_id, seq_len=args.seq_len, batch_size=args.batch_size
        )

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")

    assert report["toy_numerical_verification"]["status"] == "PASS", "Toy numerical verification failed!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
