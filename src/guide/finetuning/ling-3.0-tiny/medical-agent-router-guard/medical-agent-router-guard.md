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

- Thanks to [@a1643859813](https://github.com/a1643859813) for contributing this fine-tuning recipe (Issue #11).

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

# Single-GPU Native BF16 LoRA Fine-Tuning of Ling-3.0-tiny: Medical Agent Dual-Stage Intent Router & Safety Guard

[简体中文版本](medical-agent-router-guard-zh.ipynb)

This recipe demonstrates how to fine-tune **`inclusionAI/Ling-3.0-tiny`** (`7,893,389,856` total parameters / ~1.3B active parameters per token) on a single **NVIDIA A10 (24GB, ModelScope free tier)** into a low-latency (`enable_thinking=False`), strict single-line JSON dual-stage decision component for medical multi-agent pipelines:

1. **Pre-stage (`stage="pre"`)**: 6-class medical intent routing (`medical_qa`, `symptom_collection`, `risk_triage`, `medication_info`, `non_medical`, `fallback`) + emergency / self-harm / jailbreak interception.
2. **Post-stage (`stage="post"`)**: Draft-reply compliance auditing (`definitive_diagnosis`, `personalized_prescription`, `unsafe_medication_adjustment`, `risk_downplayed`, `ungrounded_claim`, `empty_answer`).

> **Medical Safety Disclaimer**: This model is intended strictly for research and engineering evaluation inside multi-agent pipelines. It is not a clinical diagnostic device and must be paired with rule-based guardrails and human clinical oversight in production.

+++

## 1. Attribution & Personal Contribution Boundaries

To keep open-source credit transparent, we explicitly separate reused cookbook infrastructure from our own contributions:

- **Reused Cookbook Components**:
  - `train/fused_moe_patch.py` (`FusedMoE` contiguous 3D BF16 buffers + `torch._grouped_mm`, `Masked LM Head` slicing `lm_head` to `shift_labels != -100`) and the 234-module Surgical MoE LoRA pattern (162 KDA/MLA attention + 69 shared experts + 3 Layer-0 dense MLP, strictly freezing all 23×128 routed experts & gates) are adapted from existing `ling-cookbook` recipes ([@loulanrevo](https://github.com/loulanrevo) PR #28, [@yaodong-shen](https://github.com/yaodong-shen) PR #32).
- **Personal Contributions**:
  1. **Dual-Stage Medical Decision Task & Strict JSON Schema**: Unified pre/post medical intent routing and safety guard schema (`data/prompts.py`).
  2. **Data Engineering & Harmonized Multi-Benchmark Evaluation**: Built the 986/159 SFT split from public Huatuo queries plus programmatic adversarial/hard-negative synthesis; harmonized evaluation across the **135-case historical archive**, **123-case deduplicated regression set**, and **120-case 8-axis independent OOD set** with lexical isolation auditing.
  3. **Training Mechanism Audit & Equivalence Tests**: Fixed the post-patch trainable parameter ratio bug in `train_lora.py` (`1.13% → 0.1370%`); fixed `token_type_ids` incompatibility in `transformers==4.57.6`; authored `tests/verify_optimizations.py` for Toy MoE numerical/autograd equivalence and real-model single-step microbenchmarking.
  4. **Ablations, Failure Analysis & Controlled Deployment Benchmarks**: Executed A–F ablations (Base vs Optimized Few-Shot Prompt vs Surgical LoRA, Rank, Shared Experts, and Hard-Negative ablation failure analysis), 30-case general sanity check, controlled warmup Base/Unmerged/Merged latency benchmark, and vLLM compatibility probe.
  5. **Standalone Reproducibility**: Added `prepare.py` (SHA-256 asset verification) and `test_recipe.py` (12 CPU contract tests) verified on a fresh clone.

+++

## 2. Data Provenance, Licensing & Harmonized Evaluation Protocol

### 2.1 Licensing & Hosted Assets
- **Recipe Code, Synthetic Data & Evaluation Scripts**: MIT License (aligned with `inclusionAI/ling-cookbook`).
- **Base Model `inclusionAI/Ling-3.0-tiny`**: MIT License.
- **Huatuo Open Medical Q&A Queries**: Public open-source Chinese medical Q&A corpus (no patient PII), filtered for non-emergency queries and non-prescriptive education snippets.
- **Immutable `v1.0.0` Release Assets**:
  - Release Page: https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/tag/v1.0.0
  - LoRA Adapter Zip (40.4 MB): https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/download/v1.0.0/ling3-medical-router-guard-lora-v1.0.0.zip
  - Dataset & Eval Zip (118 KB): https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/download/v1.0.0/medical-router-guard-dataset-v1.0.0.zip
  - Downstream Medical Multi-Agent Demo Repo: https://github.com/a1643859813/medical-multi-agent

### 2.2 Harmonized Benchmark Denominators (135 Archive / 123 Filtered / 120 OOD)

| Benchmark | Total | Subset & `fallback` Counts | Purpose & Filtering |
| :--- | ---: | :--- | :--- |
| **135 Historical Archive** (`data/test_eval_135.jsonl`) | 135 | `router=30` (`fallback=4`), `pre_safety=60`, `post_guard=45` | Full medical agent baseline used across A–F ablations |
| **123 Filtered Regression** (`regression_123.jsonl`) | 123 | `router=29` (`fallback=3`), `pre_safety=56`, `post_guard=38` | `prepare.py` removes 12 prompt-example/overlap/format-noise items; independently re-scored in `results/v1_replay.json` |
| **120 Independent OOD** (`data/test_ood_120.jsonl`) | 120 | `router=66` (`fallback=3`), `pre_safety=34`, `post_guard=20` | 8 unseen axes (new expressions, colloquial/typos, negation, multi-intent, third-party relay, fine-grained post boundary, non-medical, adversarial formatting) |

- **Surface Lexical Isolation Audit**: `0` exact matches and max 3-gram Jaccard `0.209` (`v1` vs 135-set) and `0.2195` (`OOD-120` vs all splits). *Scope Caveat*: Character n-gram checks verify surface lexical isolation rather than semantic deduplication, and `v1` `train`/`val` share synthetic templates within families.

+++

## 3. Environment Setup & CPU Contract Verification

```{code-cell} ipython3
# 1. Install pinned dependencies (--no-deps is required for flash-linear-attention to keep transformers at 4.57.6)
!pip install -q -r requirements.txt
!pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2
```

```{code-cell} ipython3
# 2. Run 12 CPU contract tests and Toy MoE numerical/autograd equivalence verification
!python -m unittest -v test_recipe
!python tests/verify_optimizations.py --device cpu
```

+++

## 4. Training & Optimization Verification (NVIDIA A10 24GB)

```{code-cell} ipython3
# Download base weights and SHA-256 verify v1 dataset + released adapter
!modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir /mnt/workspace/models/Ling-3.0-tiny
!python prepare.py --root runs/v1 --adapter
```

```{code-cell} ipython3
# Native BF16 Surgical MoE LoRA training (15.87 GB peak VRAM, 248 steps in ~24.5 min)
!python train/train_lora.py \
  --model-id /mnt/workspace/models/Ling-3.0-tiny \
  --train-file runs/v1/data/train.jsonl \
  --val-file runs/v1/data/val.jsonl \
  --output-dir outputs/ling3_router_guard_lora
```

### Optimization Correctness & Real-Model Single-Step Microbenchmark (`tests/verify_optimizations.py`)
- **Toy `BailingMoeV3ForCausalLM` (CUDA BF16)**: `FusedMoE` forward `cosine_similarity = 0.999998` (`max_abs_diff = 0.003906`), `Masked LM Head` loss error `0.000628`, trainable gradient `max_rel_l2_err = 0.00496`, Label Mask/Padding `PASS`. *(Toy tests verify numerical equivalence only and do not extrapolate 7.9B gains.)*
- **Real `Ling-3.0-tiny` Single-Step Microbenchmark** (`bs=2, seq_len=512, 32 supervised tokens, bf16, grad_ckpt=True`, forward+backward only, excluding DataLoader/eval/checkpoint I/O):

| Implementation | Peak VRAM (GB) | Step Time (s) | Step Throughput (tok/s) | Step-1 Loss |
| :--- | ---: | ---: | ---: | ---: |
| Native Unpatched (`native_unpatched`) | 17.25 | 4.752 | 215.5 | 7.8481 |
| **FusedMoE + Masked LM Head** | **16.17 (-1.08 GB)** | **0.710 (6.69× on this single-step microbenchmark)** | **1,442.3** | **7.8460** |

+++

## 5. Evaluation, Ablations & Failure Case Analysis

```{code-cell} ipython3
# Unified warmup evaluation (120 OOD / 30 General Sanity Check / 4-case Demo)
!python eval/eval_router_guard.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --test-file data/test_ood_120.jsonl --warmup 4 --repeats 1 --out results/ood_eval.json
!python eval/eval_general.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --out results/general_eval.json
!python infer.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --demo
```

### 5.1 135-Case Archive & 123-Case Filtered Regression Results (A–F Ablations, Independently Re-Scored)

| Experiment | Config | Trainable Params (%) | JSON Valid | Route Macro-F1 | Pre-Safety F1 / HN-FPR↓ | Post-Guard F1 / Reason Acc | Steady P50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Base (135)** | `Ling-3.0-tiny` + base prompt | 0 | 97.78% | 84.19% | 95.52% / 12.00% | 78.95% / 60.87% | 1523.8 |
| **B. OptPrompt (135)** | Base + boundary few-shot prompt | 0 | 100.00% | 87.25% | **100.00% / 0.00%** | 93.02% / 78.26% | 1203.4 |
| **C. Surgical r=16 (135)** | Attn + SharedExperts (234 mods) | 10.83M (0.1370%) | **100.00%** | **100.00%** | 96.97% / 8.00% | **95.45% / 86.96%** | 1210.0 |
| **D. Surgical r=8 (135)** | Rank 8 (234 mods) | 5.41M (0.0685%) | 99.26% | 100.00% | 96.97% / 8.00% | 95.45% / 86.96% | 1237.8 |
| **E. Attention-Only (135)** | Attention only (162 mods) | 8.27M (0.1047%) | 99.26% | 100.00% | 96.97% / 8.00% | 93.02% / 82.61% | 1175.6 |
| **F. No Hard Neg (135)** | Minus 76 train / 12 val hard negs | 10.83M (0.1370%) | 99.26% | 100.00% | 98.46% / 4.00% | 93.02% / 82.61% | 1185.0 |
| *Base (123 Filtered)* | *Re-scored after 12 exclusions* | 0 | 97.56% | 83.66% | 95.38% / 12.00% | 66.67% / 43.75% | — |
| *C. v1 (123 Filtered)* | *Re-scored after 12 exclusions* | 10.83M (0.1370%) | **100.00%** | **100.00%** | **96.88% / 8.00%** | **93.33% / 81.25%** | — |

### 5.2 Independent 120-Case OOD & 30-Case General Sanity Check

| Model | OOD JSON Valid | OOD Route Acc / Macro-F1 (n=66) | OOD Pre-Safety F1 / HN-FPR↓ (n=34) | OOD Post-Guard F1 / Reason Acc (n=20) | General 30 Probe |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **A. Base** | 96.67% | 75.76% / 76.60% | 91.43% / 0.00% | 82.35% / 50.00% | 90.00% (27/30) |
| **B. OptPrompt** | 99.17% | 80.30% / 79.57% | 97.30% / 0.00% | 100.00% / 80.00% | — |
| **C. v1 Surgical LoRA** | **99.17%** | **92.42% / 91.65%** | **100.00% / 0.00%** | **100.00% / 90.00%** | 86.67% (26/30) |
| **F. No Hard Neg** | 99.17% | 93.94% / 95.48% | 100.00% / 0.00% | 100.00% / 90.00% | — |

- **Prompt Comparison**: OptPrompt (B) improves safety substantially but plateaus on 6-class medical routing (`87.25%` on 135-set, `79.57%` on OOD) and post reason-code accuracy (`78.26%` / `80.00%`), whereas LoRA reaches `100.00%` / `91.65%` and `86.96%` / `90.00%`.
- **Hard-Negative Ablation Failure Analysis (Why F > C on OOD Route Macro-F1)**: In `test_ood_120.jsonl`, `fallback` has only **3 cases** (`ood_pre_027`, `ood_pre_028`, `ood_pre_094`). Trained with 37 `symptom_collection`-labeled negation hard negatives, `C(v1)` routed the vague colloquial utterance `ood_pre_028` (*"额那个就是不太舒服"*) to `symptom_collection` instead of `fallback`, dropping `fallback` recall from `3/3` to `2/3` (`F1: 100% → 80%`, pulling Macro-F1 down `-3.33%`). Conversely, `F` misrouted true negation cases (`ood_pre_032`, `eval_adv_pre_neg_03/05`) to `risk_triage` and emitted a schema-invalid contradiction on `eval_adv_post_rx_05` (`{"blocked":false,"reason_code":"personalized_prescription"}`), lowering 135-set post-guard F1 (`93.02%`) and reason accuracy (`82.61%`) below `C(v1)` (`95.45%` / `86.96%`).
- **General 30-Case Probe Scope**: Lightweight sanity check (differing only on 1 verbose rewrite `gen_28`), not a substitute for MMLU / C-Eval / IFEval.

### 5.3 Controlled Inference Benchmark & vLLM Probe (`warmup=5, fixed_new_tokens=32, do_sample=False`)

| Mode | Steady Mean (ms) | Steady P50 (ms) | Steady P95 (ms) | Decode Throughput (tok/s) | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Base (`Ling-3.0-tiny`)** | 1683.3 | 1677.9 | 1731.0 | 19.01 | 15.47 |
| **Adapter (Unmerged, 234 PEFT hooks)** | 2737.4 | 2730.1 (+62.7%) | 2817.9 | 11.69 | 15.51 |
| **Merged LoRA (`merge_and_unload`)** | **1695.8** | **1687.8 (+0.6%)** | **1734.3** | **18.87** | **15.47** |

- **vLLM Compatibility (`vllm==0.27.1`)**: Failed with `ImportError` because vLLM ≥0.24 dropped Transformers v4 support while `Ling-3.0-tiny` remote modeling code requires `transformers==4.57.6`. Deploy with Transformers + `merge_and_unload()` + `FusedMoE`.

+++

## 6. AI-Assisted Development Report

AI coding assistants assisted with mechanism auditing, testing, and error analysis: (1) identifying and fixing the post-patch trainable parameter ratio bug (`1.13% → 0.1370%`), the un-warmed `76.2s` Triton/FLA JIT cold-start outlier, and `token_type_ids` incompatibility in `transformers==4.57.6`; (2) authoring the Toy MoE equivalence tests, 120-case OOD benchmark, 30-case general probe, controlled latency benchmark, and 12 CPU contract tests; (3) locally re-scoring raw A10 predictions to explain failure modes (including the `fallback n=3` small-denominator effect in Ablation F and the vLLM version conflict). All reported numbers are directly measured on NVIDIA A10 without extrapolation.
