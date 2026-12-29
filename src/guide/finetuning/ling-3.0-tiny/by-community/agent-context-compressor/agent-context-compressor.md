---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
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

# Lossless Block-Pointer Agent Context Compression: BF16 LoRA Fine-Tuning for Ling-3.0-tiny

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI"><img src="https://img.shields.io/badge/Hugging_Face-inclusionAI-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  </td>
  <td>
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" alt="ModelScope" /></a>
  </td>
</table>

<br><br>

+++

## 1. What This Task Does

In AI Agent workflows involving code debugging, Kubernetes or billing JSON APIs, and multi-document retrieval, a single tool response often carries 4K to 16K tokens of noisy text. Feeding raw tool payloads directly into the main reasoning model increases API cost, time-to-first-token, and distractor-induced errors, whereas abstractive summarization frequently corrupts code indentation, line numbers, field keys, or numeric precision.

With thinking disabled (`enable_thinking=False`) for low latency, this recipe applies two-stage native BF16 LoRA post-training (Stage-1 supervised fine-tuning followed by Stage-2 Recall-RLVR GRPO) to [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny), turning it into a lossless block-pointer compression sidecar:

- Deterministic modality-aware chunkers split code logs, JSON payloads, or web documents into numbered blocks `[B001]..[Bnnn]`. The model outputs roughly 45 tokens of strict JSON block pointers, and host code slices the exact original byte spans back together (automatically falling back to the raw text on any parse or bounds error).
- Alongside `kept_blocks`, the model classifies evidence sufficiency into `high`, `partial`, or `none`, flagging missing intermediate hops via `missing_info` so downstream agents fetch additional context instead of guessing.
- Across the author's 131-case end-to-end benchmark (36 unseen tool OOD + 40 RULER 4K/8K + 55 LongBench 16K) paired with downstream `glm-5.4`, total prompt tokens drop by 90.68% (from 802,548 to 74,797) while maintaining 100.0% accuracy on unseen tool schemas. In an independent 54-case cloud verification (28 held-out benchmark items + 26 new multi-hop and broken-chain synthetic items), 3-state evidence sufficiency Macro-F1 rises from 40.7% to 87.5%, all-hop block recall rises from 61.1% to 81.5% (92.3% on new multi-hop items), broken-chain overclaiming drops from 58.6% to 10.3%, and micro-averaged context tokens drop by 80.4%.

![Ling-3.0-tiny Lossless Block-Pointer Context Compression Evaluation Before and After Fine-Tuning](../../../../../resources/assets/agent-context-compressor/evaluation-before-after.png)

+++

## 2. Important Notes

- During context reconstruction, only the verbatim byte slices indexed by `kept_blocks` are concatenated (`key_facts` remains an empty array `[]`), and model-generated `missing_info` strings are never injected into the reconstructed document body. This guarantees zero mutation of source line numbers, hashes, or numeric literals.
- When `relevance` returns `partial` or `none`, at least one required hop is absent from the current tool output (for example, a lock-wait error appears without the database lock-holder table). The calling agent should issue a follow-up tool query rather than answering prematurely.
- On 4-hop symbol-only variable tracking without semantic cues (RULER `vt@4k/8k`: 62.5% vs 95%–100% raw) and 4-hop open-domain Wikipedia QA (LongBench `musique`: 31.0% vs 54.55% raw), aggressive 10x–34x compression still loses long-chain hops. Relax the retention budget or bypass compression for deep open-domain multi-hop QA.
- The published v1.0.0 adapter was saved with `peft 0.22.0`; loading it under `peft 0.18.1` prints an informational notice ignoring newer empty config keys without affecting weights or outputs.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` (7.9B total parameters, 1.3B active per token) combines 18 KDA linear-attention layers, 6 MLA latent-attention layers, and 23 128-expert MoE layers. Built on `Transformers + PEFT`, [`train/common.py`](train/common.py) addresses three architecture-specific requirements:

- Forces `attn_implementation="eager"` and runs a fail-fast `check_causal_mask_integrity()` probe on load so unpadded batches never trigger the `sdpa` `attention_mask=None` bidirectional leak in MLA layers.
- Provides `LingHybridCache`, delegating `get_seq_length(0)` to the first MLA layer (Layer 3) rather than KDA's fixed-shape `[B, H, D, D]` recurrent state, and supports 4K chunked prefill for 16K inference without OOM.
- Freezes all 128 routed experts and router gates, attaching `r=16, lora_alpha=32` LoRA adapters strictly to 234 non-router modules (all attention projections, 23 shared experts, and Layer-0 dense MLP; 10,825,728 trainable parameters) with completion-only `lm_head` projection. Stage-2 GRPO mounts both the trainable `default` adapter and frozen Stage-1 `ref` adapter on a single base model in memory.

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| LoRA Adapter Archive (40.6 MiB) | [GitHub Release v1.0.0 (`ling-compress-lora-adapter-v1.0.0.tar.gz`)](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| Zero-Leakage Benchmark Suite (5.6 MiB) | [GitHub Release v1.0.0 (`ling-compress-benchmarks-v1.0.0.tar.gz`)](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| Training Configurations | [`train/sft_config.yaml`](train/sft_config.yaml), [`train/grpo_config.yaml`](train/grpo_config.yaml) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference Configuration |
| :--- | :--- |
| Training GPUs | Stage-1 8K SFT on 1x NVIDIA A100 (80 GB) or 2x RTX 5090 (32 GB); Stage-2 9K dual-adapter GRPO on 1x A100 (40 GB, peak 37.65 GB VRAM) |
| Inference GPUs | Single 24 GB GPU (RTX 4090 / L4) uses ~15.5 GB in native BF16 (`<=8K` context) and fits 16K via 4K chunked prefill |
| Runtime | ~35 min for 272-step BF16 SFT; ~38 s/step for 65-step (520-rollout) GRPO |
| Software Stack | Linux, Python 3.11+, PyTorch 2.6+, `transformers>=4.57.6`, `peft>=0.18.1`, `flash-linear-attention==0.4.2` (see [`requirements.txt`](requirements.txt)) |

The table above reflects the author's long-context native BF16 setup. For single 24 GB consumer GPUs or 15 GB Colab T4 / 16 GB Apple Silicon Mac adaptation, see Section 8.

+++

## 5. Task Analysis

### Multi-Hop Input and Pointer Output Walkthrough

Suppose an incident-response agent asks why pod `checkout-7d9b` crashed on startup and what timeout is configured in its production ConfigMap. The tool returns 20 log and YAML blocks where `[B004]` contains the crash panic citing `PAYMENT_RPC_TIMEOUT_MS`, `[B009]` is a `staging` ConfigMap decoy, and `[B013]` is the `prod` ConfigMap:

```text
Query: What caused pod checkout-7d9b to crash on startup, and what timeout value is set in its production ConfigMap?

Chunks:
[B001] 2026-11-18T09:11:02Z INFO node-agent healthz ok ...
...
[B004] 2026-11-18T09:11:09Z FATAL checkout-7d9b env=prod panic: invalid PAYMENT_RPC_TIMEOUT_MS (exceeds upstream deadline)
...
[B009] apiVersion: v1 kind: ConfigMap metadata: {name: checkout-cfg, namespace: staging} data: {PAYMENT_RPC_TIMEOUT_MS: "3000"}
...
[B013] apiVersion: v1 kind: ConfigMap metadata: {name: checkout-cfg, namespace: prod} data: {PAYMENT_RPC_TIMEOUT_MS: "45000"}
```

Before fine-tuning, the base model frequently drops hop-2 block `[B013]` or overclaims `"relevance": "high"` even when `[B013]` is missing. After fine-tuning, the model selects both exact blocks when evidence is complete:

```json
{"modality":"code_log","kept_blocks":["B004","B013"],"relevance":"high","key_facts":[],"missing_info":null}
```

When `[B013]` is absent from the retrieved payload, the fine-tuned model keeps `[B004]` and reports incomplete evidence:

```json
{"modality":"code_log","kept_blocks":["B004"],"relevance":"partial","key_facts":[],"missing_info":"prod_checkout_cfg_timeout_value"}
```

### Directory Structure

```text
agent-context-compressor/
├── agent-context-compressor.ipynb      # English compiled notebook
├── agent-context-compressor-zh.ipynb   # Chinese compiled notebook
├── requirements.txt                    # Python package dependencies
├── infer.py                            # Zero-GPU dry-run and GPU Base-vs-LoRA comparison CLI
├── src/ling_compress/
│   ├── chunkers/                       # Deterministic byte-offset chunkers (code_log, json_api, web_doc)
│   ├── schema.py                       # Strict pointer JSON validator and fail-open reconstructor
│   ├── prompts.py                      # Non-thinking system and user prompt templates
│   ├── rewards.py                      # Recall-RLVR GRPO reward functions
│   ├── middleware.py                   # Agent tool-output compression wrapper
│   └── server.py                       # Optional local HTTP sidecar service
├── data_pipeline/                      # Multi-hop dataset and zero-leakage split builders
├── train/
│   ├── common.py                       # Eager causal mask check, LingHybridCache & masked LM head
│   ├── sft_config.yaml                 # Stage-1 BF16 LoRA SFT hyperparameters
│   ├── grpo_config.yaml                # Stage-2 dual-adapter Recall-RLVR GRPO hyperparameters
│   ├── run_a100_closed_loop.py         # Stage-1 data build, SFT training & evaluation driver
│   └── grpo_a100_closed_loop.py        # Stage-2 GRPO training & benchmark evaluation driver
├── eval/                               # Deterministic compressor & downstream E2E replay evaluators
└── results/                            # Archived SFT/GRPO curves and benchmark summaries
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/agent-context-compressor/`.

### Step 1: Install Dependencies and Run Zero-GPU Reconstruction Self-Check

On any CPU machine (macOS or Linux), run `--dry-run` first to verify all three modality chunkers, pointer schema checks, and byte-exact reconstruction:

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU machine: install pinned dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Verify 3-modality chunking, pointer schema validation, and byte-exact reconstruction on CPU
python3 infer.py --dry-run
```

### Step 2: Build Zero-Leakage Multi-Hop Training and Evaluation Splits

`run_a100_closed_loop.py --mode build-data` combines multi-hop passages, 4 JSON API schemas, and 3 code/log formats into 3,200 3-state SFT samples with entity-disjoint train/val/test partitions:

```{code-cell} ipython3
%%bash
# Build 3,200 3-state SFT examples and zero-leakage evaluation splits
# PYTHONPATH=. python3 train/run_a100_closed_loop.py --mode build-data
```

### Step 3: Run Stage-1 BF16 LoRA SFT and Stage-2 Recall-RLVR GRPO

Stage 1 teaches strict pointer JSON formatting and 3-state sufficiency classification; Stage 2 runs 65 steps of dual-adapter GRPO with `reward_profile="recall_rlvr"` (up-weighting all-hop recall while zeroing reward above 45% block retention) to recover secondary hops on 16K long-context QA:

```{code-cell} ipython3
%%bash
# Stage 1: Native BF16 eager-attention LoRA SFT (see train/sft_config.yaml)
# PYTHONPATH=. python3 train/run_a100_closed_loop.py \
#   --mode run-loop --batch-size 2 --grad-accum 2 --max-seq-length 8192 --epochs 1

# Stage 2: Build 380 long-context GRPO prompts and launch single-GPU dual-adapter GRPO
# PYTHONPATH=. python3 data_pipeline/build_grpo_dataset.py \
#   --sft-train-file data/processed/splits_v5/train_5090.jsonl \
#   --exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/longbench_qa_16k.jsonl \
#                   data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl \
#                   data/processed/splits_v5/test.jsonl \
#   --max-approx-tokens 8800 --output data/processed/grpo_prompts.jsonl

# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python3 train/grpo_a100_closed_loop.py \
#   --sft-adapter outputs/runs/<stage1_sft_run>/adapter \
#   --grpo-train-file data/processed/grpo_prompts.jsonl \
#   --longbench-file data/benchmarks/longbench_qa_16k.jsonl \
#   --num-generations 4 --grad-accum 2 --max-steps 65 \
#   --lr 1.5e-5 --kl-beta 0.04 --reward-profile recall_rlvr
```

### Step 4: Run Standalone Inference Demo and Inspect Archived Results

Download the v1.0.0 LoRA archive from GitHub Releases and run `infer.py --compare-base` to compare Base vs Fine-Tuned predictions across `high`, `partial`, and `none` cases:

```{code-cell} ipython3
%%bash
# Download published v1.0.0 LoRA adapter and compare Base vs Fine-Tuned on GPU
# curl -fL -o ling-compress-lora-adapter-v1.0.0.tar.gz \
#   https://github.com/Asterldz/ling-compress/releases/download/v1.0.0/ling-compress-lora-adapter-v1.0.0.tar.gz
# tar -xzf ling-compress-lora-adapter-v1.0.0.tar.gz
# PYTHONPATH=. python3 infer.py --adapter ./adapter --compare-base
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "compressor_eval_summary.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "agent-context-compressor"
    if cand.exists():
        root = cand

comp = json.loads((root / "results" / "compressor_eval_summary.json").read_text(encoding="utf-8"))
print("Loaded archived compressor benchmark suites:", list(comp.keys()))
```

+++

## 7. Typical Results

### Independent 54-Case Cloud Verification (28 Held-Out + 26 Multi-Hop & Broken-Chain Cases)

| Metric | Base `Ling-3.0-tiny` | Fine-Tuned (`SFT + GRPO`) | Delta |
| :--- | :---: | :---: | :---: |
| Strict JSON & Pointer Bounds Compliance (54 cases) | 94.4% | 98.1% | +3.7 pp |
| 3-State Evidence Sufficiency Macro-F1 (`high`/`partial`/`none`) | 40.7% | 87.5% | +46.8 pp |
| All-Hop Evidence Block Exact Recall (all 54 cases) | 61.1% | 81.5% | +20.4 pp |
| All-Hop Evidence Block Exact Recall (26 synthetic multi-hop) | 61.5% | 92.3% | +30.8 pp |
| Broken-Chain Overclaim Rate as `high` (lower is better) | 58.6% | 10.3% | -48.3 pp |
| Micro-Averaged Context Token Savings | 76.2% | 80.4% | +4.2 pp |

### Author End-to-End Benchmark Results (131 Zero-Leakage Cases)

| Benchmark Suite | Metric | Raw Context | BM25 | Base Model | Stage-1 SFT | Stage-2 SFT + GRPO |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Unseen Tool OOD (36, compressor layer) | All-Hop EM / 3-State F1 | — | 33.3% / 16.7% | 38.9% / 19.1% | 100.0% / 97.2% | 100.0% / 97.2% |
| Unseen Tool OOD (downstream `glm-5.4`) | Accuracy / Hallucination | 100.0% / 0.0% | 66.7% / 4.2% | 72.2% / 0.0% | 100.0% / 0.0% | 100.0% / 0.0% (85.4% tokens saved) |
| LongBench 16K (55, downstream `glm-5.4`) | Official `qa_f1` | 70.59% | 51.48% | 31.40% | 34.02% | 51.55% (+17.53 pp vs SFT, 89.8% saved) |
| RULER v2 4K/8K (40, downstream `glm-5.4`) | Official `ruler_match` | 98.75% | 65.62% | 75.00% | 81.88% | 81.25% (97.1% tokens saved) |

+++

## 8. Troubleshooting and Further Exploration

### Lightweight Hardware Adaptation

1. Reproducing Native BF16 on a Single 24 GB GPU (RTX 3090 / 4090 / L4)
   - Native BF16 inference uses ~15.5 GB VRAM up to 8K context; for 16K inputs, enable the 4K chunked prefill path in `infer.py` with `LingHybridCache` (~22 GB peak).
   - For single-24GB Stage-1 BF16 LoRA SFT, set `--max-seq-length 4096 --batch-size 1 --grad-accum 8` with gradient checkpointing and `paged_adamw_8bit` (~20.5 GB peak).
2. Running on a Free 15 GB Colab T4 or 16 GB Apple Silicon Mac (4-bit Quantization)
   - For everyday `<=4K` tool payloads, 4-bit NF4 inference (paired with `attn_implementation="eager"` and pure-PyTorch FP32 causal KDA on T4) occupies only ~4.5 GB VRAM and achieves 98.1% schema compliance on our 54-case verification suite. For 16K long-context serving, stick to native BF16 on 24 GB+ GPUs.

### Common Troubleshooting

- Training loss drops immediately to `1e-4` while inference outputs garbage: Ensure `attn_implementation="eager"` is enforced via `train/common.py` and `check_causal_mask_integrity()` passes.
- `DynamicCache` sequence-length errors or non-terminating generation: Pass `LingHybridCache` to `past_key_values` and include both `<|role_end|>` and `tokenizer.eos_token_id` in `eos_token_id`.
