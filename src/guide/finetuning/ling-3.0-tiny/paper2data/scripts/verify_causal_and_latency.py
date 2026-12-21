#!/usr/bin/env python3
"""Diagnostic verification suite for Paper2Data PR evidence:
1. Causal mask prefix-invariance test: compares transformers default `sdpa` vs `eager`
   by sharing an identical 128-token prefix with two distinct 64-token suffixes.
2. Exact parameter audit BEFORE FusedMoE buffer packing (full 7.9B denominator).
3. Strict same-batch `bs=1` latency probe (20 test requests, 2 warmups) for A, B, and C.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2data.fused_moe_patch import patch_ling3_fast_all
from paper2data.prompts import SYSTEM_PROMPT


def percentile(values: List[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def run_causal_invariance_test(model_dir: str) -> Dict[str, Any]:
    """Same-prefix, different-suffix logits invariance check for `sdpa` vs `eager`."""
    torch.manual_seed(42)
    prefix = torch.randint(1000, 30000, (1, 128), device="cuda")
    suffix_a = torch.randint(1000, 30000, (1, 64), device="cuda")
    suffix_b = torch.randint(30001, 60000, (1, 64), device="cuda")
    seq_a = torch.cat([prefix, suffix_a], dim=1)
    seq_b = torch.cat([prefix, suffix_b], dim=1)
    am = torch.ones_like(seq_a)

    results: Dict[str, Any] = {
        "prefix_len": 128,
        "suffix_len": 64,
        "batch_size": 1,
        "modes": {},
    }

    for attn_impl in ("sdpa", "eager"):
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map={"": 0},
            trust_remote_code=True,
        )
        model.eval()
        with torch.no_grad():
            la = model(input_ids=seq_a, attention_mask=am).logits[:, :128, :].float()
            lb = model(input_ids=seq_b, attention_mask=am).logits[:, :128, :].float()
        diff_all = (la - lb).abs()
        diff_last = (la[:, -1, :] - lb[:, -1, :]).abs()
        top1_match = float((la.argmax(dim=-1) == lb.argmax(dim=-1)).float().mean().item())
        results["modes"][attn_impl] = {
            "resolved_attn_impl": model.config._attn_implementation,
            "model_use_sdpa": bool(getattr(model.model, "_use_sdpa", False)),
            "prefix_all_max_abs_diff": round(float(diff_all.max().item()), 6),
            "prefix_all_mean_abs_diff": round(float(diff_all.mean().item()), 6),
            "prefix_last_token_max_abs_diff": round(float(diff_last.max().item()), 6),
            "prefix_top1_agreement": round(top1_match, 6),
            "strictly_causal": float(diff_all.max().item()) == 0.0,
        }
        print(f"[causal-test] {attn_impl}: {results['modes'][attn_impl]}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return results


def run_param_audit(model_dir: str, adapter_dir: str) -> Dict[str, Any]:
    """Count exact full-model parameters BEFORE FusedMoE buffer conversion."""
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": 0},
        trust_remote_code=True,
    )
    full_base_params = sum(p.numel() for p in base.parameters())
    peft_m = PeftModel.from_pretrained(base, adapter_dir)
    lora_params = sum(p.numel() for n, p in peft_m.named_parameters() if "lora_" in n)
    lora_tensors = sum(1 for n, _ in peft_m.named_parameters() if "lora_" in n)
    routed_lora = sum(1 for n, _ in peft_m.named_parameters() if "lora_" in n and (".experts." in n or ".gate." in n))
    pct = lora_params / (full_base_params + lora_params) * 100.0
    out = {
        "full_base_params": full_base_params,
        "lora_adapter_params": lora_params,
        "lora_tensor_count": lora_tensors,
        "routed_expert_or_gate_lora_count": routed_lora,
        "full_total_with_lora": full_base_params + lora_params,
        "lora_pct_of_full_model": round(pct, 4),
    }
    print(f"[param-audit] {out}", flush=True)
    del peft_m, base
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_bs1_latency_probe(
    model_dir: str,
    adapter_dir: str,
    requests_file: Path,
    few_shot_file: Path,
    n_probe: int = 20,
) -> Dict[str, Any]:
    """Measure strictly matched bs=1 latency across A, B, and C on identical 20 requests."""
    reqs = [json.loads(l) for l in requests_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Deterministic evenly spaced 20 requests across the 563 test requests
    step = max(1, len(reqs) // n_probe)
    probe_reqs = [reqs[i * step] for i in range(n_probe)]
    few_shot = json.loads(few_shot_file.read_text(encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_ids = list(dict.fromkeys(tid for tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|role_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if tid is not None))
    pad_id = tok.pad_token_id

    def build_prompt(user_prompt: str, fs):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        if fs:
            for ex in fs:
                msgs.append({"role": "user", "content": ex["user"]})
                msgs.append({"role": "assistant", "content": ex["assistant"]})
        msgs.append({"role": "user", "content": user_prompt})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    arm_specs = [
        ("A_base_zs", None, None),
        ("B_base_fs", None, few_shot),
        ("C_lora_fixed", adapter_dir, None),
    ]
    probe_out: Dict[str, Any] = {
        "n_requests": n_probe,
        "batch_size": 1,
        "warmup_requests": 2,
        "request_ids": [r["request_id"] for r in probe_reqs],
        "gpu_name": torch.cuda.get_device_name(0),
        "arms": {},
    }

    for arm_name, adp, fs in arm_specs:
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map={"": 0},
            trust_remote_code=True,
        )
        if adp:
            model = PeftModel.from_pretrained(model, adp)
            model = model.merge_and_unload()
        patch_ling3_fast_all(model)
        model.eval()

        # 2 warmups
        for w in range(2):
            wp = build_prompt(probe_reqs[w]["user_prompt"], fs)
            wenc = tok(wp, return_tensors="pt", return_token_type_ids=False).to("cuda")
            with torch.no_grad():
                _ = model.generate(**wenc, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=eos_ids, pad_token_id=pad_id)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        lats, in_toks, out_toks = [], [], []
        for r in probe_reqs:
            p = build_prompt(r["user_prompt"], fs)
            enc = tok(p, return_tensors="pt", return_token_type_ids=False).to("cuda")
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=384, do_sample=False, use_cache=True, eos_token_id=eos_ids, pad_token_id=pad_id)
            torch.cuda.synchronize()
            dt = time.time() - t0
            in_n = int(enc["input_ids"].shape[1])
            out_n = int(gen.shape[1] - in_n)
            lats.append(dt)
            in_toks.append(in_n)
            out_toks.append(out_n)

        total_t = sum(lats)
        probe_out["arms"][arm_name] = {
            "latency_median_sec": round(statistics.median(lats), 3),
            "latency_mean_sec": round(total_t / len(lats), 3),
            "latency_p95_sec": round(percentile(lats, 95), 3),
            "total_wall_sec": round(total_t, 2),
            "input_tokens_median": round(statistics.median(in_toks), 1),
            "output_tokens_median": round(statistics.median(out_toks), 1),
            "output_tokens_mean": round(sum(out_toks) / len(out_toks), 1),
            "decode_tok_per_sec_overall": round(sum(out_toks) / max(total_t, 1e-6), 2),
            "peak_vram_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        }
        print(f"[bs1-probe] {arm_name}: {probe_out['arms'][arm_name]}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return probe_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--adapter-dir", type=str, required=True)
    ap.add_argument("--requests-file", type=Path, required=True)
    ap.add_argument("--few-shot-file", type=Path, required=True)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--n-probe", type=int, default=20)
    args = ap.parse_args()

    out = {
        "causal_prefix_invariance": run_causal_invariance_test(args.model_dir),
        "exact_parameter_audit": run_param_audit(args.model_dir, args.adapter_dir),
        "matched_bs1_latency_probe": run_bs1_latency_probe(
            args.model_dir, args.adapter_dir, args.requests_file, args.few_shot_file, n_probe=args.n_probe
        ),
    }
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[verify] Saved full diagnostics -> {args.out_file}", flush=True)


if __name__ == "__main__":
    main()
