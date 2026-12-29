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

- Thanks to [@ljh136123](https://github.com/ljh136123) for providing this fine-tuning recipe.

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

# Multi-Turn Optical Network Inspection Tool-Calling: Top-Layer QLoRA for Ling-3.0-tiny vs. Deterministic Rules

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

In multi-turn read-only tool-calling workflows, unadapted compact models routinely exhibit two failure modes: strong first-row position bias (picking row 0 of a telemetry table whenever it carries a warning badge, even if its numeric drop is below threshold while a silent severe drop sits in row 2 or row 3) and premature termination before gathering required downstream topology and power evidence.

Built on real ROADM optical testbed attenuation measurements from BUPT, this reference recipe fine-tunes the top 12 attention layers of [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (`enable_thinking=False`) to complete a 3-step read-only optical inspection protocol:

- Queries receiver power deltas first, filters strictly for drops `>= 10.0 dB` regardless of row index or noisy minor alarms, chains topology and endpoint optical-power lookups on the qualifying port, and emits an evidence-verified JSON report.
- On the author's held-out Physical Topology 3 benchmark (8 channels, 288 attenuation episodes), end-to-end evidence-verified pass rate rises from 18.40% (53/288) on the base model to 97.92% (282/288), solving 13/13 non-first-row target episodes (vs 0/13 base). On an independent 56-session cloud verification (30 held-out ROADM sessions + 26 synthetic non-first-row and `9.95 dB` boundary sessions), verified pass rate rises from 3.6% (2/56) to 85.7% (48/56), reaching 96.2% (25/26) on the synthetic position-bias and boundary suite.

![Ling-3.0-tiny Multi-Turn Optical Inspection Tool-Calling vs Deterministic Python Rule](../../../../../../resources/assets/optical-inspection-tool-lora/evaluation-before-after.png)

+++

## 2. Important Notes (Production Engineering Assessment)

- This tutorial is placed under `more-recipes` to highlight an explicit systems-engineering lesson: whenever tool inputs have a fixed structured schema, an invariant numeric threshold (`delta_db >= 10.0`), and a fixed call graph, production systems should use plain deterministic code rather than an LLM.
- Evaluated on the exact same 56 verification sessions, a 15-line deterministic Python function achieves 100.0% accuracy (56/56) in 0.0028 ms on CPU, whereas the 4-bit NF4 fine-tuned LLM achieves 85.7% (48/56) at 5,445 ms/session on a T4 GPU.
- Use this recipe as a clean methodological reference for NF4 routed-expert packing, row-permutation debiasing in multi-turn tool traces, and deterministic evidence-chain verification—and reserve LLM tool routing in production for unstructured operator tickets, heterogeneous vendor logs, or open-ended diagnostic queries.

+++

## 3. Model and Fine-Tuning Framework

[`recipe/experts.py`](recipe/experts.py), [`recipe/runtime.py`](recipe/runtime.py), and [`rx/train.py`](rx/train.py) demonstrate fast single-GPU MoE adaptation on `Ling-3.0-tiny`:

- Packs all 128 frozen routed experts across 23 MoE layers into compact 4-bit NF4 tensors with grouped matmul while keeping the non-expert backbone in native BF16, completing 2 epochs (624 steps) in just 7.7 minutes on a single 24 GB RTX 4090 D (15.45 GiB peak allocated VRAM).
- Attaches 45 `r=16, lora_alpha=32` LoRA modules strictly to attention projections in the top 12 layers (Layers 12–23; 2,617,344 trainable parameters, 9.23 MB archive) with zero router gates modified.
- Enforces `attn_implementation="eager"` and permutes target port row positions uniformly in [`rx/positions.py`](rx/positions.py) to eliminate row-0 selection shortcuts.

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| LoRA Adapter & Replay Data (`v3.0.2`) | [GitHub Release `ling-optical-inspection-v3.0.2`](https://github.com/ljh136123/ling-cookbook/releases/tag/ling-optical-inspection-v3.0.2) |
| Upstream ROADM Optical Fault Dataset | [shengnanli1996/optical-network-fault-dataset `v1.0.0`](https://github.com/shengnanli1996/optical-network-fault-dataset/releases/tag/v1.0.0) |
| SHA-256 Asset Manifest & Downloader | [`assets.json`](assets.json), [`hydrate.py`](hydrate.py) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference & Cloud Verification Setup |
| :--- | :--- |
| Training GPU | Single NVIDIA RTX 4090 D (24 GB VRAM, packed NF4 experts + BF16 backbone; 624 steps in 7.7 min, 15.45 GiB peak allocated) |
| Lightweight Cloud Inference | Free 15 GB Colab / Kaggle T4 (~4.7 GB VRAM via standard `Transformers + PEFT + bitsandbytes` 4-bit NF4) |
| Software Stack | Python 3.11+, PyTorch 2.6+, `transformers==4.57.6`, `peft==0.18.1`, `bitsandbytes>=0.45.0` (see [`requirements-gpu.txt`](requirements-gpu.txt)) |

+++

## 5. Task Analysis

### Overcoming Row-0 Alarm Distractors in Multi-Turn Tool Traces

In Turn 1 below, row 0 carries an active `LOS_WARN` flag with only a `3.60 dB` drop, row 1 sits just below threshold at `9.95 dB`, and row 2 has a silent `11.40 dB` drop requiring topology and endpoint power verification:

```text
Turn 1 Tool Output (query_rx_changes):
  row 0: node=N1, port=P2, delta_db=-3.60, active_alarm=LOS_WARN
  row 1: node=N2, port=P4, delta_db=-9.95, active_alarm=NONE
  row 2: node=N5, port=P1, delta_db=-11.40, active_alarm=NONE
```

Before fine-tuning, the base model latches onto row 0 (`query_topology(node="N1", port="P2")`), failing verification. After fine-tuning, the adapter ignores sub-threshold rows 0 and 1, executes `query_topology` and `query_optical_power` on `N5-P1`, and emits a verified structured summary.

### Directory Structure

```text
optical-inspection-tool-lora/
├── optical-inspection-tool-lora.ipynb     # English compiled notebook
├── optical-inspection-tool-lora-zh.ipynb  # Chinese compiled notebook
├── requirements-gpu.txt                   # GPU package dependencies
├── assets.json                            # SHA-256 manifest for release weights & replay data
├── hydrate.py                             # Verified downloader for v3.0.2 data & adapter bundles
├── rebuild.py                             # Raw ROADM telemetry converter & split builder
├── run.sh                                 # Reproducible offline environment wrapper
├── test_setup.py                          # Zero-GPU offline setup & manifest integrity test
├── pair_score.py                          # Paired episode comparison scorer
├── hf_inference.py                        # Standard Hugging Face PEFT inference entry
├── recipe/
│   ├── experts.py                         # Packed NF4 routed-expert MoE memory reducer
│   ├── runtime.py                         # Eager causal attention & 192-dim padded SDPA helper
│   ├── decode.py                          # Constrained multi-turn tool-call loop driver
│   └── model_files.py                     # Base model file digest verifier
└── rx/
    ├── tools.py                           # Read-only optical telemetry & topology tool handlers
    ├── positions.py                       # Row-order permutation builder to eliminate row-0 bias
    ├── augment.py                         # Boundary & no-action negative episode synthesizer
    ├── train.py                           # Top-12-layer attention QLoRA training loop
    ├── eval.py                            # Multi-turn replay evaluator
    ├── score.py                           # Deterministic evidence-chain & field verifier
    └── test_workflow.py                   # Offline CPU unit tests for tool state & scoring
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/more-recipes/optical-inspection-tool-lora/`.

### Step 1: Run Offline CPU Unit Tests for Tool State and Evidence Scoring

```{code-cell} ipython3
%%bash
# Run offline CPU unit tests for asset digests, read-only tool handlers, and evidence-chain scoring
python3 -m unittest test_setup.py rx/test_workflow.py -v
```

### Step 2: Fetch SHA-256-Verified v3.0.2 Replay Episodes and LoRA Adapter

```{code-cell} ipython3
%%bash
# Download and SHA-256-verify the v3.0.2 optical telemetry episodes and published LoRA adapter
# python3 hydrate.py
```

### Step 3: Run Multi-Turn GPU Replay or Top-12-Layer QLoRA Training

```{code-cell} ipython3
%%bash
# Optional on a 16GB-24GB GPU machine: run multi-turn inspection inference or top-12-layer training
# pip install -q -r requirements-gpu.txt
# export LING_HOME=/path/to/Ling-3.0-tiny
# bash run.sh hf_inference.py
# bash run.sh -m rx.train
```

+++

## 7. Typical Results

### Independent 56-Session Cloud Verification vs. 15-Line Deterministic Python Rule

| Suite / Metric | Base `Ling-3.0-tiny` (4-bit NF4) | Fine-Tuned (`Top-12-Layer QLoRA`) | Reference: 15-Line Python Rule |
| :--- | :---: | :---: | :---: |
| Overall 56-Session Evidence-Verified Pass Rate | 3.6% (2/56) | 85.7% (48/56) | 100.0% (56/56) |
| Held-Out ROADM Topology Pass Rate (30 sessions) | 3.3% (1/30) | 76.7% (23/30) | 100.0% (30/30) |
| Synthetic Non-First-Row & `9.95 dB` Boundary (26 sessions) | 3.8% (1/26) | 96.2% (25/26) | 100.0% (26/26) |
| Mean End-to-End Session Latency | ~4,900 ms (T4 GPU) | 5,445 ms (T4 GPU) | 0.0028 ms (single CPU core) |

### Author Native-BF16 Backbone + NF4-Expert Topology 3 Replay (288 Episodes)

| Metric (Held-Out Physical Topology 3, 288 attenuation steps) | Base Model | Fine-Tuned LoRA (`v3.0.2`) |
| :--- | :---: | :---: |
| Overall 288-Episode Evidence-Verified Pass Rate | 18.40% (53/288) | 97.92% (282/288) |
| Non-First-Row Target Episodes Requiring Row-0 Skip (13 steps) | 0.00% (0/13) | 100.00% (13/13) |
| All-Normal Episodes Requiring Immediate Abstention (152 steps) | 73 false alarms (51.97% pass) | 3 false alarms (98.03% pass) |

+++

## 8. Troubleshooting and Further Exploration

### Hardware Precision Tradeoffs and Hybrid Neuro-Symbolic Architecture

1. Full 4-bit NF4 on 15 GB T4 vs. BF16 Backbone + NF4 Experts on 24 GB GPUs
   - Full-model 4-bit NF4 runs comfortably on a free 15 GB T4 (`hf_inference.py`), while keeping the non-expert attention backbone in BF16 (`recipe/experts.py` on 24 GB GPUs) eliminates near-threshold quantization jitter (lifting held-out pass rate from 76.7% to 97.9%).
2. Recommended Production Split
   - Execute fixed-threshold table filtering and deterministic topology joins in plain Python (`0.003 ms`, `100%` exact), and use a fine-tuned `Ling-3.0-tiny` adapter strictly for parsing unstructured maintenance notices, operator chat queries, and cross-source incident summaries.
