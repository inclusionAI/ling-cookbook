---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

- Thanks to [@Asterldz](https://github.com/Asterldz) for providing this fine-tuning recipe.

Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# Lossless Pure-Pointer Agent Context Compressor (`Ling-Compress`): Native BF16 LoRA SFT + Recall-RLVR GRPO on Ling-3.0-tiny

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/Asterldz/ling-compress"><img src="https://img.shields.io/badge/Project_Repo-Asterldz%2Fling--compress-2563eb?style=flat-square&logo=github" alt="Project Repo" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI/Ling-3.0-tiny"><img src="https://img.shields.io/badge/Base_Model-Ling--3.0--tiny-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Base Model" /></a>
  </td>
</table>

<br><br>

+++

## 1. What This Recipe Does

Production AI Agent tool calls (code search & CI tracebacks, K8s/CI/billing/IAM JSON API responses, long RAG documents) routinely return **4K–16K tokens** of noisy text per turn. Passing raw payloads to flagship LLMs inflates cost and latency and increases distractor-induced hallucinations, whereas abstractive summarization risks mutating code indentation, line numbers, keys, and numeric precision.

With thinking disabled (`enable_thinking=False`) for low latency, this recipe applies **two-stage native BF16 post-training (Stage-1 Pure-Pointer LoRA SFT → Stage-2 Recall-RLVR GRPO)** to [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny), specializing it as a **lossless pure-pointer context compression sidecar**:

- **100% Verbatim Byte-Exact Reconstruction**: Deterministic modality-aware chunkers assign `[B001]..[Bnnn]`; the model outputs ~45 tokens of strict JSON pointers (`kept_blocks`, `relevance`, `missing_info`), and middleware slices the exact original source bytes back together (with fail-open fallback on any parse/OOB anomaly).
- **3-State Evidence Integrity (`high` / `partial` / `none`)**: Explicitly signals complete multi-hop evidence, broken evidence chains with missing fields, or pure-noise refusal so downstream models do not fabricate absent values.
- **90.68% Real Token Savings & Strong RLVR Gains**: Across **131 zero-leakage end-to-end samples** (Unseen-Schema/Stack Tool OOD 36 + RULER v2 4K/8K 40 + LongBench 16K 55) evaluated on flagship `glm-5.4` (0 API errors), total real API prompt tokens drop from `802,548` to **`74,797` (-90.68% / 10.73×, 0.0% Fallback)**; Unseen OOD achieves **100.0% accuracy / 0.0% hallucination** (-42% P95 latency); and Stage-2 Recall-RLVR GRPO lifts LongBench 16K `qa_f1` by **`+17.53%` over Stage-1 SFT (`34.02% → 51.55%`, with `2WikiMQA +38.33%`)**, outperforming BM25 using 45% fewer tokens.

![End-to-End 5-Arm Benchmark on Flagship glm-5.4](../../../../resources/assets/agent-context-compressor/e2e_5arm_glm54_comparison.png)

+++

## 2. Practical Scope & Limitations

- **Recommended Workloads**: Structured tool payloads (JSON APIs, DevOps/CI logs), multi-file code tracebacks & call-chain localization, and RAG noise filtering with evidence completeness gating (on lightweight `glm-4.5-flash`, Unseen OOD accuracy rises from `83.33%` raw to `100.0%`, cutting missing-field hallucination from `25.0%` to `0.0%`).
- **Known Limitations**: On 4-hop symbol-only variable tracking without semantic cues (RULER `vt@4k/8k`: `62.5%` vs `95%–100%` raw) and 4-hop open-domain Wikipedia QA (LongBench `musique`: `31.0%` vs `54.55%` raw), 10×–34× compression still trails full raw context.
- **Precision Note**: L4 A/B testing showed `bitsandbytes` 4-bit NF4 severely degrades 128-expert MoE JSON compliance (`Fallback = 88.9%`). Native **BF16 `eager` LoRA** is strongly recommended on ≥ 24GB GPUs.

+++

## 3. Architecture Fit & Engineering Solutions

`Ling-3.0-tiny` (7.9B total / 1.3B active, 18 KDA linear attention + 6 MLA layers + 128-expert MoE) matches long-context heterogeneous compression well. On Google Colab NVIDIA A100 (80GB / 40GB) with `Transformers 5.x` + `PEFT`, this recipe resolves three critical engineering issues:

| Issue | Root Cause | Solution in This Recipe | Verified Result |
| :--- | :--- | :--- | :--- |
| **Silent `sdpa` Causal Mask Leak** | On unpadded batches with `attn_implementation="sdpa"`, `modeling_bailing_moe_v3.py` returns `attention_mask=None`, which `BailingMoeV3MLAttention` passes into `eager_attention_forward`, silently enabling bidirectional attention | `train/common.py` overrides `"sdpa"` to `attn_implementation="eager"` and enforces a fail-fast `check_causal_mask_integrity()` gate on load | Eliminates label leakage; genuine SFT `val_loss` converges to `0.0119` |
| **`transformers 5.x` Hybrid Cache Mismatch** | KDA layers store fixed `[B, H, D, D]` recurrent states in `cache.layers[0].keys`, causing `DynamicCache.get_seq_length(0)` to misreport `head_dim` | `LingHybridCache` delegates `get_seq_length(0)` to the first MLA layer; GRPO runs single-pass prefill + 4-way batched decode; 16K eval uses 4K chunked prefill | `cache_parity=True`, `reload_parity=True`; GRPO ~38s/step, zero OOM at 16K on 40GB GPU |
| **Long-Context `lm_head` VRAM & MoE Stability** | 157,184-vocab full-sequence logits exceed 10 GB at 8K–10K tokens; adapting 128 routed experts destabilizes routing | Completion-sliced `lm_head` loss/log-probs; freeze all routers & routed experts, apply `r=16` LoRA (10.8M params) to attention/shared experts; dual-adapter GRPO (`default` trainable + `ref` frozen on shared base weights) | Native BF16 9K GRPO fits on a single A100-40GB (37.65 GB peak) |

### Public Assets & Links

| Asset | Link & Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| Full Repository | [Asterldz/ling-compress (GitHub)](https://github.com/Asterldz/ling-compress) |
| LoRA Adapter Weights (41.4 MB) | [GitHub Release v1.0.0 — `ling-compress-lora-adapter-v1.0.0.tar.gz`](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| Zero-Leakage Benchmark Pack (5.6 MB) | [GitHub Release v1.0.0 — `ling-compress-benchmarks-v1.0.0.tar.gz`](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| Configs & AI Usage Policy | [`train/sft_config.yaml`](train/sft_config.yaml) / [`train/grpo_config.yaml`](train/grpo_config.yaml) / [AI_USAGE_POLICY.md](https://github.com/Asterldz/ling-compress/blob/main/AI_USAGE_POLICY.md) |

+++

## 4. Environment Setup & Zero-GPU Quick Verification

Run the deterministic chunking and pure-pointer reconstruction dry-run on any CPU machine (macOS / Linux):

```{code-cell} ipython3
# Install full dependencies on a GPU host:
# !pip install -q -r requirements.txt

# Zero-GPU verification of 3-modality chunking, strict JSON pointers, and byte-exact reconstruction:
!python3 infer.py --dry-run
```

+++

## 5. Two-Stage Post-Training Pipeline (Stage-1 BF16 SFT → Stage-2 Recall-RLVR GRPO)

### 5.1 Build Zero-Leakage Multi-Schema Data & 5 Evaluation Suites

The pipeline mixes HotpotQA multi-hop passages, 4 production JSON API schemas (K8s incidents, GitHub CI MCP, SQL query traces, Stripe billing), 3 code/log formats (AST Pytest tracebacks, Git Diff CI logs, HTTP service traces), and 3/4-hop reference chains with entity-group split isolation and strict query exclusion against all benchmarks:

```{code-cell} ipython3
# Build 3,200 3-state SFT samples + Unseen OOD (36) + RULER v2 (4K/8K) + LongBench QA:
# !PYTHONPATH=. python3 train/run_a100_closed_loop.py --mode build-data
```

### 5.2 Stage-1: Native BF16 `eager` LoRA SFT (272 Steps, A100-80GB)

See [`train/sft_config.yaml`](train/sft_config.yaml) for all hyperparameters. Causal integrity, cache parity, and reload parity are verified automatically.

```{code-cell} ipython3
# !PYTHONPATH=. python3 train/run_a100_closed_loop.py \
#   --mode run-loop --batch-size 2 --grad-accum 2 --max-seq-length 8192 --epochs 1
```

![Stage 1 BF16 Eager LoRA SFT Training Dynamics](../../../../resources/assets/agent-context-compressor/sft_training_curve.png)

### 5.3 Stage-2: Single-GPU Dual-Adapter Recall-RLVR GRPO (65 Steps / 520 Rollouts, A100-40GB)

While Stage-1 SFT already reached 100% recall on structured OOD tools, it tended to over-compress 16K free-text multi-hop QA (`2WikiMQA`). We construct 380 zero-leakage long-context GRPO prompts (`2WikiMultiHopQA` + `MuSiQue` + long `HotpotQA` train + 3/4-hop chains + 3-state `code_log`/`json_api` anchors) and optimize with `reward_profile="recall_rlvr"` (all-hop recall up to `0.55`, overclaim penalty `-0.20`, anti-cheating compression cliff at `keep_frac >= 0.45`) anchored to the frozen Stage-1 SFT adapter via Schulman KL (`kl_beta=0.04`). See [`train/grpo_config.yaml`](train/grpo_config.yaml).

```{code-cell} ipython3
# 1. Build zero-leakage long-context GRPO prompts:
# !PYTHONPATH=. python3 data_pipeline/build_grpo_dataset.py \
#   --sft-train-file data/processed/splits_v5/train_5090.jsonl \
#   --exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/longbench_qa_16k.jsonl \
#                   data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl \
#                   data/processed/splits_v5/test.jsonl \
#   --max-approx-tokens 8800 --output data/processed/grpo_prompts.jsonl

# 2. Run dual-adapter Recall-RLVR GRPO + full 230-sample evaluation:
# !PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python3 train/grpo_a100_closed_loop.py \
#   --sft-adapter outputs/runs/<stage1_sft_run>/adapter \
#   --reuse-base-eval outputs/runs/<stage1_sft_run>/eval_base.json \
#   --grpo-train-file data/processed/grpo_prompts.jsonl \
#   --longbench-file data/benchmarks/longbench_qa_16k.jsonl \
#   --num-generations 4 --grad-accum 2 --max-steps 65 \
#   --lr 1.5e-5 --kl-beta 0.04 --reward-profile recall_rlvr
```

![Stage 2 Recall-RLVR GRPO Training Dynamics](../../../../resources/assets/agent-context-compressor/grpo_training_curve.png)

+++

## 6. Evaluation Protocol & Benchmark Results

All evaluations use strictly deterministic graders (zero LLM-as-a-judge):
1. **Compressor Layer (140 exact-ID-matched OOD/public/diagnostic samples)**: Strict JSON compliance, fallback rate, verbatim byte-exact rate, Block Recall, All-Hop EM, 3-state Macro F1, overclaim rate, and micro token savings ([`results/compressor_eval_summary.json`](results/compressor_eval_summary.json)).
2. **End-to-End Downstream Replay Layer (131 samples, 0 API errors)**: Replays saved predictions against real downstream models using official `grade_structured_response`, `ruler_match_score`, and `qa_f1_score` with Paired Bootstrap 95% CIs ([`results/e2e_glm54_summary.json`](results/e2e_glm54_summary.json), [`results/e2e_glm45flash_summary.json`](results/e2e_glm45flash_summary.json)).

### 6.1 Compressor-Level Comparison

| Suite | Metric | BM25 | `Ling-3.0-tiny` Base | Stage-1 SFT | **SFT + GRPO (Ours)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Unseen OOD (36)** | Block Recall / All-Hop EM | 55.55% / 33.33% | 79.86% / 38.89% | **100.0% / 100.0%** | **100.0% / 100.0%** |
| **Unseen OOD (36)** | 3-State F1 / Overclaim ↓ | 16.67% / 100.0% | 19.05% / 75.0% | **97.22% / 0.0%** | **97.22% / 0.0%** |
| **LongBench 16K (55)** | Overall Survival (Saved%) | 61.11% (83.1%) | 33.33% (74.8%) | 48.15% (90.7%) | **61.11% (91.0%)** |
| ↳ `2wikimqa` / `hotpotqa` / `musique` | Answer Survival% | 63.2 / 60.0 / 60.0 | 47.4 / 35.0 / 13.3 | 36.8 / 65.0 / 40.0 | **63.2 / 70.0 / 46.7** |
| **LongBench 16K (55)** | Fallback% ↓ | 0.00% | 9.09% | 1.82% | **0.00%** |
| **RULER v2 (40)** | Overall Survival (Saved%) | 75.00% (91.5%) | 76.25% (99.2%) | **83.12% (99.1%)** | 82.50% (99.1%) |

### 6.2 Flagship Downstream Model `glm-5.4` (`reasoning_effort=low`) — 131 Samples, 0 Errors

| Suite | Metric | `raw` | `bm25` | `base` | `Stage-1 SFT` | **`SFT + GRPO`** | Paired 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unseen OOD (36)** | Accuracy / Hallucination ↓ | 100.0% / 0.0% | 66.7% / 4.2% | 72.2% / 0.0% | **100.0% / 0.0%** | **100.0% / 0.0%** | `Ours−raw: +0.0% [+0.0%, +0.0%]` (85.4% saved, P95 -42%) |
| **LongBench 16K (55)** | Official `qa_f1`% | 70.59% | 51.48% | 31.40% | 34.02% | **51.55%** | **`GRPO−SFT: +17.53% [+7.79%, +27.71%]`** (89.8% saved) |
| ↳ `2wikimqa` / `hotpotqa` / `musique` | `qa_f1`% | 79.2 / 74.1 / 54.6 | 46.0 / 61.1 / 46.0 | 31.8 / 46.1 / 11.2 | 14.3 / 55.5 / 31.7 | **52.7 / 65.9 / 31.0** | `2wikimqa +38.3%`, `hotpotqa +10.4%` (both beat BM25) |
| **RULER v2 (40)** | Official `ruler_match`% | 98.75% | 65.62% | 75.00% | 81.88% | **81.25%** | `Ours−bm25: +15.6% [+9.4%, +22.5%]` (97.1% saved / 34.2×) |

> On lightweight `glm-4.5-flash` (non-thinking), **Unseen OOD (36)** accuracy improves from `83.33%` (25.0% hallucination) raw to **`100.0%` (0.0% hallucination, `+16.67% [+5.56%, +30.56%]`)** while saving 85.43% API prompt tokens.

```{code-cell} ipython3
# Reproduce zero-GPU offline E2E replay (configure GLM_BASE_URL / GLM_API_KEY in local .env):
# !PYTHONPATH=. python3 eval/run_e2e_replay_suite.py \
#   --run-dir outputs/runs/<grpo_run_id> \
#   --suites unseen_ood,ruler_4k8k,longbench \
#   --arms raw,bm25,base,sft \
#   --downstream-model glm-5.4 --reasoning-effort low --max-tokens 1536
```

+++

## 7. Standalone Inference Demo (Base vs Fine-Tuned LoRA)

Download and extract `ling-compress-lora-adapter-v1.0.0.tar.gz` from the GitHub Release, then run [`infer.py`](infer.py) to compare Base vs Ling-Compress across all three integrity states (`high`, `partial`, `none`):

```{code-cell} ipython3
# !curl -fL -o ling-compress-lora-adapter-v1.0.0.tar.gz \
#   https://github.com/Asterldz/ling-compress/releases/download/v1.0.0/ling-compress-lora-adapter-v1.0.0.tar.gz
# !tar -xzf ling-compress-lora-adapter-v1.0.0.tar.gz
# !PYTHONPATH=. python3 infer.py --adapter ./adapter --compare-base
```

+++

## 8. AI Usage Policy

During architecture design, programmatic data synthesis, training/evaluation scripting, and bilingual documentation, the author collaborated with an AI coding assistant (Antigravity / Gemini) to iterate on the pure-pointer JSON contract, 32 pure-Python regression tests, and offline E2E replay harness.

Several early AI-suggested defaults failed under real GPU execution—most notably using `attn_implementation="sdpa"` (triggering the upstream unpadded bidirectional attention leak in `modeling_bailing_moe_v3.py`), calling HF's default `generate()`/`DynamicCache` on KDA layers, and applying 4-bit NF4 QLoRA to a 128-expert MoE. Every architectural fix and reported metric was verified through fail-fast unit/causal/cache/reload parity gates and real zero-leakage GPU/API experiments. See [AI_USAGE_POLICY.md](https://github.com/Asterldz/ling-compress/blob/main/AI_USAGE_POLICY.md).

+++

## 9. Troubleshooting

- **Suspiciously low SFT loss (`~1e-4`) paired with broken inference**: Verify `attn_implementation="eager"` via `train/common.py` and confirm `check_causal_mask_integrity` returns `is_causal=True`.
- **OOM during 16K LongBench eval on 40GB GPUs**: Full-sequence `eager` softmax requires ~10 GB at 16K; use the built-in **4K chunked prefill + `LingHybridCache`** in [`infer.py`](infer.py) (`exact_match=True`, ~22 GB peak) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **`DynamicCache` length mismatch or missing EOS stop on `transformers 5.x`**: Ensure `LingHybridCache` is passed to `past_key_values` and `<|role_end|>` is included alongside `tokenizer.eos_token_id`.
