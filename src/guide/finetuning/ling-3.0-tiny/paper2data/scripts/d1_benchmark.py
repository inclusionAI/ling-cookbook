#!/usr/bin/env python3
"""D1 Feasibility Benchmark: 4-bit NF4 QLoRA vs Native BF16 Surgical MoE LoRA on Ling-3.0-tiny.

Runs both routes sequentially in isolated subprocesses on the same GPU and identical
short/long/negative training samples (10 parameter updates, bs=1, r=8, alpha=16, max_len=2048),
verifying finite loss, non-zero adapter gradients, peak VRAM, step time, adapter save/reload,
and inference latency.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Surgical MoE LoRA target modules: KDA/MLA attention + shared experts + layer-0 dense MLP (0 routed experts, 0 gates)
BF16_SURGICAL_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "f_proj",
    "b_proj",
    "g_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "dense",
    "shared_experts.gate_proj",
    "shared_experts.up_proj",
    "shared_experts.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

# Conservative attention-only targets for 4-bit NF4 QLoRA (matches PR #27)
QLORA_ATTN_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "dense",
]


def select_probe_samples(sft_path: Path, n_samples: int = 10) -> List[Dict[str, Any]]:
    """Select deterministic probe samples covering short positive, long positive, and all-negative."""
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pos = [r for r in rows if not r["is_negative_group"]]
    neg = [r for r in rows if r["is_negative_group"]]
    pos.sort(key=lambda r: len(r["messages"][1]["content"]))
    neg.sort(key=lambda r: len(r["messages"][1]["content"]))

    chosen: List[Dict[str, Any]] = []
    # 3 shortest positives, 4 longest positives, 3 negatives
    chosen.extend(pos[:3])
    chosen.extend(pos[-4:])
    chosen.extend(neg[:3])
    return chosen[:n_samples]


def build_completion_only_item(tokenizer, messages: List[Dict[str, str]], max_len: int) -> Dict[str, Any]:
    """Tokenize chat with enable_thinking=False and mask prompt tokens with -100."""
    prompt_msgs = messages[:-1]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "prompt_tokens": prompt_len,
        "completion_tokens": len(full_ids) - prompt_len,
    }


def run_single_route(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from paper2data.fused_moe_patch import patch_ling3_fast_all

    route = args.route
    model_dir = args.model_dir
    out_dir = Path(args.out_dir) / route
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Verify chat_template enable_thinking=False rendering
    sample_rows = select_probe_samples(Path(args.sft_train), n_samples=args.steps)
    items = [build_completion_only_item(tokenizer, r["messages"], args.max_len) for r in sample_rows]
    template_preview = tokenizer.apply_chat_template(
        sample_rows[0]["messages"][:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    seq_lens = [len(it["input_ids"]) for it in items]

    result: Dict[str, Any] = {
        "route": route,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "max_len": args.max_len,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "steps": args.steps,
        "probe_seq_lens": seq_lens,
        "probe_completion_lens": [it["completion_tokens"] for it in items],
        "template_tail_preview": template_preview[-120:],
        "status": "started",
    }

    try:
        t_load0 = time.time()
        if route == "qlora_nf4":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                quantization_config=bnb_cfg,
                attn_implementation="eager",
                device_map={"": 0},
                trust_remote_code=True,
            )
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            target_modules = QLORA_ATTN_TARGETS
        elif route == "bf16_lora":
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                device_map={"": 0},
                trust_remote_code=True,
            )
            patch_ling3_fast_all(model)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            target_modules = BF16_SURGICAL_TARGETS
        else:
            raise ValueError(f"Unknown route: {route}")

        model.config.use_cache = False
        load_sec = time.time() - t_load0
        static_vram_gb = torch.cuda.memory_allocated() / (1024**3)

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)

        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        routed_trainable = [n for n in trainable_names if ".experts." in n or ".gate." in n]
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())

        result.update(
            {
                "load_sec": round(load_sec, 2),
                "static_vram_gb": round(static_vram_gb, 3),
                "trainable_tensor_count": len(trainable_names),
                "routed_expert_or_gate_trainable": len(routed_trainable),
                "trainable_params": n_trainable,
                "total_params": n_total,
            }
        )

        # 10 parameter updates (bs=1, grad_accum=1 here to verify 10 optimizer steps cleanly on all 10 diverse samples)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        model.train()
        losses: List[float] = []
        step_times: List[float] = []
        nonzero_grad_tensors = 0

        for step_idx, it in enumerate(items):
            ts = time.time()
            optimizer.zero_grad(set_to_none=True)
            input_ids = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda")
            attention_mask = torch.tensor([it["attention_mask"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([it["labels"]], dtype=torch.long, device="cuda")

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            loss_val = float(loss.detach().cpu().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss at step {step_idx}: {loss_val}")
            loss.backward()

            if step_idx == 0:
                nonzero_grad_tensors = sum(
                    1
                    for _, p in model.named_parameters()
                    if p.requires_grad and p.grad is not None and float(p.grad.abs().max().item()) > 0
                )

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            torch.cuda.synchronize()
            dt = time.time() - ts
            losses.append(round(loss_val, 5))
            step_times.append(round(dt, 3))
            print(
                f"[{route}] step {step_idx+1}/{len(items)} | len={len(it['input_ids'])} | "
                f"loss={loss_val:.4f} | dt={dt:.2f}s | peak_alloc={torch.cuda.max_memory_allocated()/1024**3:.2f}GB",
                flush=True,
            )

        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)

        # Save adapter & verify clean reload + inference latency
        adapter_dir = out_dir / "probe_adapter"
        model.save_pretrained(adapter_dir)
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()

        t_reload0 = time.time()
        if route == "qlora_nf4":
            base2 = AutoModelForCausalLM.from_pretrained(
                model_dir,
                quantization_config=bnb_cfg,
                attn_implementation="eager",
                device_map={"": 0},
                trust_remote_code=True,
            )
            # Note: PR #27 documented NF4 use_cache=True drift; measure both or default use_cache=False
            use_cache_flag = False
        else:
            base2 = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                device_map={"": 0},
                trust_remote_code=True,
            )
            patch_ling3_fast_all(base2)
            use_cache_flag = True

        reloaded = PeftModel.from_pretrained(base2, adapter_dir)
        reloaded.eval()
        reload_sec = time.time() - t_reload0

        # Run 1 short inference probe (max_new_tokens=96)
        prompt_text = tokenizer.apply_chat_template(
            sample_rows[0]["messages"][:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tokenizer(prompt_text, return_tensors="pt", return_token_type_ids=False).to("cuda")
        eos_ids = list(dict.fromkeys(tid for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|role_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")) if tid is not None))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
        t_gen0 = time.time()
        with torch.no_grad():
            gen = reloaded.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                use_cache=use_cache_flag,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
            )
        torch.cuda.synchronize()
        gen_sec = time.time() - t_gen0
        gen_tokens = int(gen.shape[1] - enc["input_ids"].shape[1])
        gen_text = tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)

        result.update(
            {
                "status": "passed",
                "losses": losses,
                "all_losses_finite": True,
                "nonzero_grad_tensors_step0": nonzero_grad_tensors,
                "step_times_sec": step_times,
                "mean_step_sec": round(sum(step_times) / len(step_times), 3),
                "peak_vram_alloc_gb": round(peak_alloc_gb, 3),
                "peak_vram_reserved_gb": round(peak_res_gb, 3),
                "reload_ok": True,
                "reload_sec": round(reload_sec, 2),
                "infer_use_cache": use_cache_flag,
                "infer_gen_tokens": gen_tokens,
                "infer_sec": round(gen_sec, 3),
                "infer_tok_per_sec": round(gen_tokens / max(gen_sec, 1e-6), 2),
                "infer_preview": gen_text[:300],
                "total_wall_sec": round(time.time() - t_start, 2),
            }
        )
    except Exception as e:
        result["status"] = "failed"
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[{route}] FAILED: {result['error']}", flush=True)

    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--sft-train", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--route", type=str, choices=["both", "bf16_lora", "qlora_nf4"], default="both")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.route == "both":
        summary = {}
        for r in ("bf16_lora", "qlora_nf4"):
            print(f"\n================ D1 Benchmark Route: {r} ================", flush=True)
            cmd = [
                sys.executable,
                __file__,
                "--model-dir",
                args.model_dir,
                "--sft-train",
                args.sft_train,
                "--out-dir",
                args.out_dir,
                "--route",
                r,
                "--max-len",
                str(args.max_len),
                "--lora-r",
                str(args.lora_r),
                "--lora-alpha",
                str(args.lora_alpha),
                "--steps",
                str(args.steps),
            ]
            subprocess.run(cmd, check=False)
            rf = out_dir / r / "result.json"
            if rf.exists():
                summary[r] = json.loads(rf.read_text(encoding="utf-8"))
        (out_dir / "d1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== D1 Benchmark Summary ===")
        for r, d in summary.items():
            print(
                f"  {r:10s}: status={d.get('status')} | peak_alloc={d.get('peak_vram_alloc_gb')}GB "
                f"| peak_res={d.get('peak_vram_reserved_gb')}GB | mean_step={d.get('mean_step_sec')}s "
                f"| infer={d.get('infer_sec')}s ({d.get('infer_tok_per_sec')} tok/s, cache={d.get('infer_use_cache')}) "
                f"| grad_ok={d.get('nonzero_grad_tensors_step0')}/{d.get('trainable_tensor_count')}"
            )
    else:
        run_single_route(args)


if __name__ == "__main__":
    main()
