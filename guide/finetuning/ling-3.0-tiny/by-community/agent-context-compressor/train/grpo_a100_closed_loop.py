"""Single-A100 80GB Pure-PyTorch BF16 GRPO (RLVR) Closed-Loop Trainer for Ling-Compress.

Zero TRL/vLLM version-conflict risk; engineered specifically for Ling-3.0-tiny (KDA+MLA MoE):
1. Enforces `attn_implementation="eager"` + `check_causal_mask_integrity` + `check_cache_parity`.
2. Loads SFT LoRA adapter twice on the SAME base weights: `"default"` (trainable) and `"ref"`
   (frozen, only ~43 MB extra VRAM) for exact KL regularization back to the SFT anchor.
3. Computes policy & reference token log-probs ONLY on completion slices through `lm_head`
   (~650x less VRAM than full-sequence logits — handles 10K-12K prompts on a single A100-80GB).
4. Uses `reward_profile="recall_rlvr"` (+0.25 All-Hop Exact bonus, -0.20 Overclaim penalty,
   softer compression pressure) to push RULER `vt` and LongBench `2wikimqa`/`musique` recall up
   without regressing Unseen OOD 100% accuracy or 0% overclaim.
5. Saves standalone `"default"` LoRA adapter (`adapter/`), verifies `reload_parity`, archives
   `_mid_adapter.tar.gz` + `ADAPTER_SAVED`, runs the full 230-sample 5-suite eval (reusing
   `eval_base.json`), and packages `<run_id>.tar.gz` + `RUN_COMPLETE`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import statistics
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from peft import PeftModel

from eval.metrics import strip_trailing_assistant
from ling_compress.rewards import RewardProfile, score_single_completion
from train.common import (
    LingHybridCache,
    apply_ling_chat_template,
    check_causal_mask_integrity,
    freeze_moe_routers,
    load_jsonl,
    load_ling_model_and_tokenizer,
)
from train.run_a100_closed_loop import (
    _get_eos_ids,
    _record_gold_state,
    check_cache_parity,
    collect_env_manifest,
    evaluate_bm25_packs,
    evaluate_packs,
    generate_reply,
    stratified_cap,
    stratified_cap_per_key,
    write_comparison_markdown,
)


def _completion_logprobs(
    peft_model: PeftModel,
    full_ids: torch.Tensor,  # [1, L_total]
    prompt_len: int,
    with_grad: bool,
) -> torch.Tensor:
    """Return per-token log-probabilities `[L_comp]` for completion tokens only (sliced lm_head)."""
    backbone = peft_model.base_model.model.model
    lm_head = peft_model.base_model.model.lm_head
    attn_mask = torch.ones_like(full_ids)
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        hidden = backbone(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)[0]
        # Token at index `t` is predicted by hidden state at `t - 1`
        comp_h = hidden[:, prompt_len - 1 : -1, :].contiguous()
        comp_targets = full_ids[:, prompt_len:].contiguous()
        logits = lm_head(comp_h).float()  # [1, L_comp, vocab]
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1).squeeze(0)
    return gathered  # [L_comp]


def _sample_next_token(logits_1d: torch.Tensor, temperature: float, top_p: float) -> int:
    """Temperature + top-p nucleus sampling from a `[vocab]` logits vector."""
    scaled = logits_1d.float() / max(float(temperature), 1e-5)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        total = sorted_probs.sum()
        if total > 0:
            sorted_probs = sorted_probs / total
            choice = int(torch.multinomial(sorted_probs, num_samples=1).item())
            return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _expand_hybrid_cache(cache: LingHybridCache, num_generations: int) -> None:
    """Repeat batch=1 tensors in `LingHybridCache` along dim=0 for batched G-way decoding."""
    for layer in cache.layers:
        for attr, val in list(vars(layer).items()):
            if torch.is_tensor(val) and val.ndim >= 1 and val.shape[0] == 1:
                setattr(layer, attr, val.repeat_interleave(num_generations, dim=0).contiguous())
            elif isinstance(val, tuple):
                setattr(
                    layer,
                    attr,
                    tuple(
                        x.repeat_interleave(num_generations, dim=0).contiguous()
                        if (torch.is_tensor(x) and x.ndim >= 1 and x.shape[0] == 1)
                        else x
                        for x in val
                    ),
                )


def _sample_rollouts(
    peft_model: PeftModel,
    tokenizer: Any,
    prompt_ids: torch.Tensor,  # [1, L_prompt]
    num_generations: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    use_cache: bool,
    batched: bool = True,
) -> list[tuple[torch.Tensor, str]]:
    """Sample `num_generations` completions via 1x `LingHybridCache` prefill + batched G-way decode."""
    del batched
    peft_model.eval()
    peft_model.config.use_cache = use_cache
    p_len = int(prompt_ids.shape[1])
    eos_set = set(_get_eos_ids(tokenizer))
    eos_id = tokenizer.eos_token_id or 0
    softmax_idx = getattr(peft_model.config, "layer_group_size", 4) - 1
    out_pairs: list[tuple[torch.Tensor, str]] = []

    if use_cache:
        # 1. Prefill long prompt ONCE at bs=1 (low VRAM) into LingHybridCache
        cache = LingHybridCache(softmax_layer_idx=softmax_idx)
        pos_ids = torch.arange(p_len, device=prompt_ids.device, dtype=torch.long).unsqueeze(0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            prefill_out = peft_model(
                input_ids=prompt_ids,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            )
            first_logits = prefill_out.logits[0, -1, :].detach()
        del prefill_out

        # 2. Expand compact cache to batch=G and decode all G rollouts in parallel!
        if num_generations > 1:
            _expand_hybrid_cache(cache, num_generations)

        finished = [False] * num_generations
        seqs: list[list[int]] = [[] for _ in range(num_generations)]
        next_toks = [_sample_next_token(first_logits, temperature=temperature, top_p=top_p) for _ in range(num_generations)]
        del first_logits

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for step in range(max_new_tokens):
                for g in range(num_generations):
                    if not finished[g]:
                        seqs[g].append(next_toks[g])
                        if next_toks[g] in eos_set:
                            finished[g] = True
                if all(finished) or step + 1 >= max_new_tokens:
                    break
                inp = torch.tensor(
                    [[eos_id if finished[g] else next_toks[g]] for g in range(num_generations)],
                    device=prompt_ids.device,
                    dtype=torch.long,
                )
                step_pos = torch.full((num_generations, 1), p_len + step, device=prompt_ids.device, dtype=torch.long)
                out = peft_model(
                    input_ids=inp,
                    position_ids=step_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                logits_g = out.logits[:, -1, :]
                next_toks = [
                    eos_id if finished[g] else _sample_next_token(logits_g[g], temperature=temperature, top_p=top_p)
                    for g in range(num_generations)
                ]
                del out
        del cache
        for seq in seqs:
            comp = torch.tensor(seq or [eos_id], device=prompt_ids.device, dtype=torch.long)
            full = torch.cat([prompt_ids[0], comp], dim=0).unsqueeze(0)
            text = tokenizer.decode(comp, skip_special_tokens=True).strip()
            out_pairs.append((full, text))
        return out_pairs

    # Fallback uncached sampling loop (only used if cache_parity failed)
    for _ in range(num_generations):
        cur_ids = prompt_ids
        gen_ids = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(max_new_tokens):
                out = peft_model(input_ids=cur_ids, use_cache=False)
                tok_id = _sample_next_token(out.logits[0, -1, :], temperature=temperature, top_p=top_p)
                del out
                gen_ids.append(tok_id)
                if tok_id in eos_set:
                    break
                cur_ids = torch.cat(
                    [cur_ids, torch.tensor([[tok_id]], device=prompt_ids.device, dtype=torch.long)],
                    dim=1,
                )
        comp = torch.tensor(gen_ids, device=prompt_ids.device, dtype=torch.long)
        full = torch.cat([prompt_ids[0], comp], dim=0).unsqueeze(0)
        text = tokenizer.decode(comp, skip_special_tokens=True).strip()
        out_pairs.append((full, text))
    return out_pairs


def _save_default_adapter_only(peft_model: PeftModel, tokenizer: Any, out_dir: Path) -> None:
    """Save ONLY the trainable `default` adapter cleanly as a standalone LoRA directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.set_adapter("default")
    peft_model.save_pretrained(out_dir, selected_adapters=["default"])
    # PEFT may place selected adapter directly at out_dir or out_dir/default depending on version
    nested = out_dir / "default"
    if nested.is_dir() and (nested / "adapter_model.safetensors").exists():
        for item in nested.iterdir():
            dest = out_dir / item.name
            if dest.exists():
                dest.unlink()
            shutil.move(str(item), str(dest))
        nested.rmdir()
    tokenizer.save_pretrained(out_dir)


def run_grpo_closed_loop(args: argparse.Namespace) -> None:
    run_id = args.run_id or f"a100_grpo_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = Path("outputs/runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapter"

    # Load eval packs (exact same 230-sample stratification as v5 SFT!)
    test_raw = load_jsonl(args.test_file)
    diag_raw = load_jsonl(args.diag_file) if (args.diag_file and args.diag_file.exists()) else []
    ruler_raw = load_jsonl(args.ruler_file) if (args.ruler_file and args.ruler_file.exists()) else []
    lb_raw = load_jsonl(args.longbench_file) if (args.longbench_file and args.longbench_file.exists()) else []
    ood_raw = load_jsonl(args.unseen_ood_file) if (args.unseen_ood_file and args.unseen_ood_file.exists()) else []

    test_pack = stratified_cap(test_raw, args.max_test_samples, lambda r: (r["modality"], _record_gold_state(r)), seed=42)
    diag_pack = list(diag_raw)
    ruler_pack = stratified_cap_per_key(ruler_raw, args.max_ruler_per_slice, lambda r: (r["subtask"], r["length_bucket"]), seed=42)
    lb_pack = stratified_cap_per_key(lb_raw, args.max_longbench_per_subtask, lambda r: r["subtask"], seed=42)
    ood_pack = stratified_cap(ood_raw, args.max_unseen_ood, lambda r: (r["modality"], _record_gold_state(r)), seed=42)

    pack_manifest = {
        "test_ids": [r["id"] for r in test_pack],
        "diag_ids": [r["id"] for r in diag_pack],
        "ruler_ids": [r["id"] for r in ruler_pack],
        "longbench_ids": [r["id"] for r in lb_pack],
        "unseen_ood_ids": [r["id"] for r in ood_pack],
        "counts": {
            "test": len(test_pack),
            "diag_9": len(diag_pack),
            "ruler_4k8k": len(ruler_pack),
            "longbench": len(lb_pack),
            "unseen_ood": len(ood_pack),
        },
        "max_eval_input_tokens": args.max_eval_input_tokens,
    }
    (run_dir / "eval_pack_manifest.json").write_text(json.dumps(pack_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "env_manifest.json").write_text(json.dumps(collect_env_manifest(args.model_id), indent=2), encoding="utf-8")
    print(f"GRPO run_id={run_id} | eval packs={pack_manifest['counts']}", flush=True)

    bm25_report = evaluate_bm25_packs(
        tag="bm25",
        intrinsic_pack=test_pack,
        diag_pack=diag_pack,
        ruler_pack=ruler_pack,
        longbench_pack=lb_pack,
        run_dir=run_dir,
        prompt_mode="pure_pointer",
        unseen_ood_pack=ood_pack,
    )
    (run_dir / "eval_bm25.json").write_text(json.dumps(bm25_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Load base model strictly in BF16 eager + enforce causal & cache gates
    model, tokenizer = load_ling_model_and_tokenizer(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    causal_check = check_causal_mask_integrity(model, tokenizer)
    (run_dir / "causal_integrity.json").write_text(json.dumps(causal_check, indent=2), encoding="utf-8")
    print(f"Causal integrity check: {causal_check}", flush=True)
    if not causal_check["is_causal"]:
        raise RuntimeError(f"CAUSAL MASK LEAK DETECTED: {causal_check}")
    parity = check_cache_parity(model, tokenizer)
    use_cache = bool(parity["exact_match"])
    (run_dir / "cache_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"Cache parity: exact_match={use_cache}", flush=True)

    if args.reuse_base_eval is not None and args.reuse_base_eval.exists():
        base_report = json.loads(args.reuse_base_eval.read_text(encoding="utf-8"))
        (run_dir / "eval_base.json").write_text(json.dumps(base_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Reused pre-SFT base eval from {args.reuse_base_eval}", flush=True)
    else:
        base_report = evaluate_packs(
            model=model,
            tokenizer=tokenizer,
            tag="base",
            intrinsic_pack=test_pack,
            diag_pack=diag_pack,
            ruler_pack=ruler_pack,
            longbench_pack=lb_pack,
            use_hybrid_cache=use_cache,
            max_input_tokens=args.max_eval_input_tokens,
            run_dir=run_dir,
            prompt_mode="pure_pointer",
            unseen_ood_pack=ood_pack,
        )
        (run_dir / "eval_base.json").write_text(json.dumps(base_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Load trainable SFT adapter as "default" AND frozen SFT anchor as "ref" (zero base copy!)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    peft_model = PeftModel.from_pretrained(model, str(args.sft_adapter), adapter_name="default", is_trainable=True)
    peft_model.load_adapter(str(args.sft_adapter), adapter_name="ref", is_trainable=False)
    for name, param in peft_model.named_parameters():
        if ".ref." in name:
            param.requires_grad = False
    # Disable LoRA dropout during RL so pol==ref gives exact KL=0 at step 0 while keeping grad_ckpt active
    for mod in peft_model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    peft_model.set_adapter("default")
    frozen_routers = freeze_moe_routers(peft_model)
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    print(
        f"Loaded SFT adapter into 'default' (trainable={sum(p.numel() for p in trainable_params):,}) "
        f"& frozen 'ref' | frozen_routers={frozen_routers}",
        flush=True,
    )

    # Prepare tokenized GRPO prompts
    grpo_raw = load_jsonl(args.grpo_train_file)
    rng = random.Random(args.seed)
    rng.shuffle(grpo_raw)
    grpo_prompts: list[tuple[dict[str, Any], list[int]]] = []
    dropped = 0
    for rec in grpo_raw:
        prompt_msgs = strip_trailing_assistant(rec["messages"])
        text = apply_ling_chat_template(tokenizer, prompt_msgs, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > args.max_prompt_length:
            dropped += 1
            continue
        grpo_prompts.append((rec, ids))
    print(f"GRPO prompts kept={len(grpo_prompts)}, dropped_overlength={dropped}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, fused=True)
    max_opt_steps = max(1, args.max_steps)
    warmup_steps = min(6, max(1, max_opt_steps // 12))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, max_opt_steps - warmup_steps)))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    reward_profile: RewardProfile = args.reward_profile
    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()
    deadline_sec = args.max_train_minutes * 60.0
    opt_step = 0
    prompt_cursor = 0
    batched_gen = not args.sequential_gen

    while opt_step < max_opt_steps and (time.perf_counter() - t_train0) < deadline_sec:
        optimizer.zero_grad(set_to_none=True)
        step_rewards: list[float] = []
        step_recalls: list[float] = []
        step_kls: list[float] = []
        step_losses: list[float] = []
        step_zero_var = 0
        accum_prompts = 0

        t_step0 = time.perf_counter()
        t_gen_tot = 0.0
        t_ref_tot = 0.0
        t_pol_tot = 0.0
        for _ in range(args.grad_accum):
            if (time.perf_counter() - t_train0) >= deadline_sec:
                break
            rec, p_ids_list = grpo_prompts[prompt_cursor % len(grpo_prompts)]
            prompt_cursor += 1
            prompt_ids = torch.tensor([p_ids_list], dtype=torch.long, device="cuda")
            p_len = len(p_ids_list)

            # 1. Sample G rollouts from current policy ("default") using LingHybridCache
            t_g0 = time.perf_counter()
            peft_model.set_adapter("default")
            rollouts = _sample_rollouts(
                peft_model,
                tokenizer,
                prompt_ids,
                num_generations=args.num_generations,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_cache=use_cache,
                batched=batched_gen,
            )
            t_gen_tot += time.perf_counter() - t_g0

            # 2. Score rollouts deterministically with Recall-RLVR reward
            valid_ids = rec["valid_block_ids"]
            gold_blocks = rec["gold_blocks"]
            gold_state = _record_gold_state(rec)
            is_neg = gold_state == "none"
            tok_counts = rec.get("block_token_counts")

            scored = [
                score_single_completion(
                    completion_text=txt,
                    valid_block_ids=valid_ids,
                    gold_blocks=gold_blocks,
                    is_negative=is_neg,
                    gold_state=gold_state,  # type: ignore[arg-type]
                    block_token_counts=tok_counts,
                    reward_profile=reward_profile,
                )
                for _, txt in rollouts
            ]
            r_vals = [s["total"] for s in scored]
            step_rewards.extend(r_vals)
            step_recalls.extend([s["recall"] for s in scored])

            r_mean = statistics.mean(r_vals)
            r_std = statistics.pstdev(r_vals) if len(r_vals) > 1 else 0.0
            # Deduplicate identical completions with exact summed advantages & KL weights
            grouped: list[tuple[torch.Tensor, float, float]] = []  # (full_ids, adv_sum, weight_cnt)
            if r_std < 1e-4:
                step_zero_var += 1
                # Anchor KL on 1 representative rollout instead of all G equal-reward rollouts
                grouped.append((rollouts[0][0], 0.0, 1.0))
                group_denom = float(max(1, args.grad_accum))
            else:
                advs = [(r - r_mean) / (r_std + 1e-4) for r in r_vals]
                dedup: dict[tuple[int, ...], tuple[torch.Tensor, float, float]] = {}
                for (full_ids, _), adv in zip(rollouts, advs):
                    key = tuple(full_ids[0, p_len:].tolist())
                    if key in dedup:
                        prev_t, prev_adv, prev_cnt = dedup[key]
                        dedup[key] = (prev_t, prev_adv + float(adv), prev_cnt + 1.0)
                    else:
                        dedup[key] = (full_ids, float(adv), 1.0)
                grouped = list(dedup.values())
                group_denom = float(max(1, args.grad_accum * len(rollouts)))

            # 3. Reference log-probs from frozen SFT adapter ("ref") on unique completions only
            t_r0 = time.perf_counter()
            peft_model.eval()
            peft_model.config.use_cache = False
            peft_model.set_adapter("ref")
            ref_lps: list[torch.Tensor] = []
            for full_ids, _, _ in grouped:
                ref_lp = _completion_logprobs(peft_model, full_ids, prompt_len=p_len, with_grad=False)
                ref_lps.append(ref_lp.detach())
            t_ref_tot += time.perf_counter() - t_r0

            # 4. Policy forward+backward per unique completion (exact weighted GRPO + Schulman KL!)
            t_p0 = time.perf_counter()
            peft_model.set_adapter("default")
            peft_model.train()
            for (full_ids, adv_sum, w_cnt), ref_lp in zip(grouped, ref_lps):
                pol_lp = _completion_logprobs(peft_model, full_ids, prompt_len=p_len, with_grad=True)
                # Non-negative Schulman KL approximation: exp(ref - pol) - (ref - pol) - 1
                log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
                kl_mean = kl_tok.mean()
                pg_loss = (-adv_sum * pol_lp.mean()) if abs(adv_sum) > 1e-6 else (0.0 * pol_lp.mean())
                loss = (pg_loss + w_cnt * args.kl_beta * kl_mean) / group_denom
                if torch.isfinite(loss):
                    loss.backward()
                    step_losses.append(float(loss.item() * group_denom / max(1.0, w_cnt)))
                    step_kls.append(float(kl_mean.item()))
                del pol_lp, log_ratio, kl_tok, kl_mean, pg_loss, loss
            t_pol_tot += time.perf_counter() - t_p0

            del prompt_ids, rollouts, ref_lps
            accum_prompts += 1

        if accum_prompts == 0:
            break

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        cur_lr = args.lr * _lr_scale(opt_step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        if math.isfinite(gnorm):
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1

        dt_step = time.perf_counter() - t_step0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        rec_log = {
            "step": opt_step,
            "prompts_seen": prompt_cursor,
            "sec": round(dt_step, 1),
            "t_gen": round(t_gen_tot, 1),
            "t_ref": round(t_ref_tot, 1),
            "t_pol": round(t_pol_tot, 1),
            "peak_gb": round(peak_gb, 2),
            "lr": round(cur_lr, 8),
            "mean_reward": round(statistics.mean(step_rewards), 4) if step_rewards else 0.0,
            "mean_recall_term": round(statistics.mean(step_recalls), 4) if step_recalls else 0.0,
            "mean_kl": round(statistics.mean(step_kls), 5) if step_kls else 0.0,
            "mean_loss": round(statistics.mean(step_losses), 4) if step_losses else 0.0,
            "grad_norm": round(gnorm, 4),
            "zero_var_groups": step_zero_var,
        }
        history.append(rec_log)
        if opt_step <= 3 or opt_step % 5 == 0:
            print(f"[GRPO step {opt_step}/{max_opt_steps}] {rec_log}", flush=True)

        if args.save_steps > 0 and opt_step % args.save_steps == 0:
            ckpt_dir = run_dir / "checkpoints" / f"checkpoint-{opt_step}"
            _save_default_adapter_only(peft_model, tokenizer, ckpt_dir)
            print(f"Saved GRPO checkpoint to {ckpt_dir}", flush=True)

        if opt_step % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    train_mins = (time.perf_counter() - t_train0) / 60.0
    _save_default_adapter_only(peft_model, tokenizer, adapter_dir)
    (run_dir / "train_history.json").write_text(
        json.dumps(
            {
                "train_minutes": round(train_mins, 2),
                "global_step": opt_step,
                "prompts_seen": prompt_cursor,
                "reward_profile": reward_profile,
                "kl_beta": args.kl_beta,
                "num_generations": args.num_generations,
                "log_history": history,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Unload adapters, disable grad_ckpt, reload standalone GRPO adapter cleanly, verify reload parity!
    parity_sample = diag_pack[0] if diag_pack else test_pack[0]
    peft_model.set_adapter("default")
    peft_model.eval()
    peft_model.config.use_cache = use_cache
    pre_reply, _, _ = generate_reply(
        peft_model, tokenizer, parity_sample["messages"], max_new_tokens=160,
        max_input_tokens=args.max_eval_input_tokens, use_hybrid_cache=use_cache,
    )

    base_model = peft_model.unload()
    base_model.gradient_checkpointing_disable()
    del peft_model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = PeftModel.from_pretrained(base_model, str(adapter_dir))
    reloaded.eval()
    reloaded.config.use_cache = use_cache
    post_reply, _, _ = generate_reply(
        reloaded, tokenizer, parity_sample["messages"], max_new_tokens=160,
        max_input_tokens=args.max_eval_input_tokens, use_hybrid_cache=use_cache,
    )
    reload_parity = {
        "sample_id": parity_sample["id"],
        "exact_match": pre_reply == post_reply,
        "pre_reload_reply": pre_reply,
        "post_reload_reply": post_reply,
    }
    (run_dir / "reload_parity.json").write_text(json.dumps(reload_parity, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reload parity: exact_match={reload_parity['exact_match']}", flush=True)

    def _exclude_checkpoints(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if ti.name.endswith("/checkpoints") or "/checkpoints/" in ti.name:
            return None
        return ti

    mid_tar_path = run_dir.parent / f"{run_dir.name}_mid_adapter.tar.gz"
    with tarfile.open(mid_tar_path, "w:gz") as tf:
        tf.add(run_dir, arcname=run_dir.name, filter=_exclude_checkpoints)
    (run_dir / "ADAPTER_SAVED").write_text("OK\n", encoding="utf-8")
    print(f"Mid-run GRPO archive saved to {mid_tar_path} ({mid_tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if not args.skip_post_eval:
        sft_report = evaluate_packs(
            model=reloaded,
            tokenizer=tokenizer,
            tag="sft",
            intrinsic_pack=test_pack,
            diag_pack=diag_pack,
            ruler_pack=ruler_pack,
            longbench_pack=lb_pack,
            use_hybrid_cache=use_cache,
            max_input_tokens=args.max_eval_input_tokens,
            run_dir=run_dir,
            prompt_mode="pure_pointer",
            unseen_ood_pack=ood_pack,
        )
        (run_dir / "eval_sft.json").write_text(json.dumps(sft_report, indent=2, ensure_ascii=False), encoding="utf-8")
        md = write_comparison_markdown(bm25_report, base_report, sft_report, run_dir / "comparison_report.md")
        print("\n" + md, flush=True)

    tar_path = run_dir.parent / f"{run_dir.name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(run_dir, arcname=run_dir.name, filter=_exclude_checkpoints)
    print(f"Packaged GRPO run directory to {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    (run_dir / "RUN_COMPLETE").write_text("OK\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-A100 80GB BF16 GRPO (RLVR) closed-loop trainer.")
    parser.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--grpo-train-file", type=Path, default=Path("data/processed/grpo_v6_prompts.jsonl"))
    parser.add_argument("--test-file", type=Path, default=Path("data/processed/splits_v5/test.jsonl"))
    parser.add_argument("--diag-file", type=Path, default=Path("data/diagnostic/diag_9.jsonl"))
    parser.add_argument("--ruler-file", type=Path, default=Path("data/benchmarks/ruler_v2_4k8k.jsonl"))
    parser.add_argument("--longbench-file", type=Path, default=Path("data/benchmarks/longbench_qa_16k.jsonl"))
    parser.add_argument("--unseen-ood-file", type=Path, default=Path("data/benchmarks/unseen_tool_ood.jsonl"))
    parser.add_argument("--reuse-base-eval", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--max-prompt-length", type=int, default=11264)
    parser.add_argument("--max-eval-input-tokens", type=int, default=16384)
    parser.add_argument("--max-test-samples", type=int, default=90)
    parser.add_argument("--max-ruler-per-slice", type=int, default=10)
    parser.add_argument("--max-longbench-per-subtask", type=int, default=20)
    parser.add_argument("--max-unseen-ood", type=int, default=36)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-train-minutes", type=float, default=75.0)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--reward-profile", choices=["default", "recall_rlvr"], default="recall_rlvr")
    parser.add_argument("--sequential-gen", action="store_true")
    parser.add_argument("--skip-post-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=2029)
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    run_grpo_closed_loop(args)


if __name__ == "__main__":
    main()
