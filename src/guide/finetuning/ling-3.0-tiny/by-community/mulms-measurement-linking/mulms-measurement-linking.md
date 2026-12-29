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

- Thanks to [@0iostream](https://github.com/0iostream) for providing this fine-tuning recipe.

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

# High-Throughput Relation Decision Model (Materials Measurement Linking): Last-Layer QLoRA for Ling-3.0-tiny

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

Scientific sentences in materials engineering frequently pack multiple `Measurement` methods, physical `Property` mentions, and numeric `Value` spans into a single clause—for example pairing an ambient `450 K` test condition alongside `410 MPa` and `565 MPa` strength readings ordered by `respectively`. Once entity character spans are identified, linking directed measurement relations (`propertyValue`, `measuresProperty`, `conditionProperty`) via autoregressive JSON generation wastes dozens of decoding steps per sentence and suffers from nearby-value cross-linking errors.

With thinking disabled (`enable_thinking=False`), this recipe turns [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) into a zero-decoding, single-forward binary relation Decision Model using last-layer QLoRA:

- Formats each type-compatible candidate entity pair as a binary prompt and executes a single forward pass—never calling `model.generate()`—to read the next-token logit margin `delta = logit('A') - logit('B')` (`'A'` = linked, `'B'` = unlinked; accept edge iff `delta > 0`).
- Freezes Layers 0–22 of the 4-bit NF4 base model completely and attaches `r=8` LoRA adapters exclusively to the 6 MLA attention projections of the final layer (Layer 23), yielding just 135,808 trainable parameters (0.52 MB adapter). Caching frozen Layer-22 hidden states to disk lets each 10,504-decision training epoch update only Layer 23 + LM head in minutes on a single 16 GB GPU.
- Across 7 held-out test papers (241 sentences, 1,795 binary decisions) from the public [MuLMS](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS) materials corpus, strict directed Edge Micro-F1 rises from 61.83% on the base model (64.03% after threshold calibration) to 79.28% (79.68% 3-seed mean; 99.89% agreement between full 24-layer direct forward and cached evaluation). On an independent 36-sentence / 177-decision cloud verification (124 official held-out decisions + 53 synthetic `respectively` and condition-vs-result probes), Edge F1 improves from 71.6% to 88.1%, reaching 98.0% on the synthetic multi-property suite.

![Ling-3.0-tiny High-Throughput Materials Measurement Relation Linking Evaluation](../../../../../resources/assets/mulms-measurement-linking/evaluation-before-after.png)

+++

## 2. Important Notes

- Scope covers directed intra-sentence relation linking given gold or upstream-predicted entity spans (`Measurement`, `Property`, `Value`). End-to-end literature extraction pipelines require an upstream entity recognizer whose span errors will bound overall recall.
- On local numeric pairing (`propertyValue`), the author's CPU bag-of-words + layout logistic regression baseline (`logit`) already reaches 79.91% F1 (slightly above Layer-23 LoRA's 78.48%); Layer-23 LoRA's primary gain comes from long-range semantic role disambiguation on `measuresProperty` and `conditionProperty` (overall Micro-F1 79.28% vs 73.23% logistic regression). Always benchmark lightweight feature baselines alongside LLM adapters.
- Disk prefix caching relies on Layers 0–22 remaining completely frozen. If you extend LoRA adapters to intermediate layers, switch back to standard full-model forward/backward passes.

+++

## 3. Model and Fine-Tuning Framework

Layer 23 (the final transformer block) of `Ling-3.0-tiny` is an MLA latent-attention + MoE layer. [`attention.py`](attention.py), [`extract.py`](extract.py), and [`train.py`](train.py) implement single-position binary logit-margin training on top of it:

- Attaches `r=8, alpha=16` LoRA matrices to the 6 MLA projections in Layer 23 (`q_a_proj` `1536->256`, `q_b_proj` `256->3072`, `kv_a_proj_with_mqa` `1536->576`, `kv_b_proj` `512->4096`, `g_proj` `1536->16`, and `dense` `2048->1536`), totaling exactly `8 * [(1536+256) + (256+3072) + (1536+576) + (512+4096) + (1536+16) + (2048+1536)] = 135,808` parameters with zero routed experts or gates touched.
- Optimizes binary logistic cross-entropy on `delta = logit('A') - logit('B')` weighted by the inverse square root of same-sentence candidate count, then reloads the saved 0.52 MB adapter onto the full uncached 24-layer model via [`evaluate_adapter.py`](evaluate_adapter.py) to verify end-to-end equivalence (only 2 disagreements across 1,795 test decisions).
- Uses 50 real materials science papers from `timo-pierre-schrader/MuLMS` across 7 sub-domains, split strictly by paper into 36 train (10,504 decisions), 7 validation (290 deduplicated sentences), and 7 test papers (241 sentences, 1,795 decisions).

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| Layer-23 LoRA Adapter (0.52 MB) | [GitHub Release `mulms-v1.0.0`](https://github.com/0iostream/ling-cookbook/releases/tag/mulms-v1.0.0) |
| Upstream Materials Corpus | [timo-pierre-schrader/MuLMS (Hugging Face Datasets)](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS) |
| Hyperparameters & Audit Artifacts | [`recipe.json`](recipe.json), [`results/`](results/), [`verify_results.py`](verify_results.py) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference Configuration |
| :--- | :--- |
| Training & Extraction GPU | Single NVIDIA RTX 5070 Ti (16 GB VRAM, 4-bit NF4 frozen Layers 0–22; 7.85 GiB peak during prefix extraction, 6.24 GiB peak during Layer-23 training) |
| Inference GPU | Free 15 GB Colab / Kaggle T4 or any NVIDIA GPU with >= 8 GB VRAM (full 24-layer single-forward scoring) |
| Disk & Runtime | ~10 GB temporary disk for Layer-22 training cache; a few minutes per Layer-23 fit; ~2 s for CPU offline result verification |
| Software Stack | Python 3.11+, PyTorch 2.6+, `transformers==4.57.6`, `peft==0.18.1`, `bitsandbytes>=0.45.0` (locked list in [`requirements-linux-py311-cu130.txt`](requirements-linux-py311-cu130.txt)) |

+++

## 5. Task Analysis

### Single-Forward `logit('A') - logit('B')` Walkthrough

Consider a sentence pairing two properties and two measurements via `respectively` (4 candidate `propertyValue` probes):

```text
Sentence:
The length and width of the electrode strip were 18 mm and 4 mm, respectively.

Marked Entities (0-based character spans):
[0] Property [4, 10):  "length"
[1] Property [15, 20): "width"
[2] Value    [49, 54): "18 mm"
[3] Value    [59, 63): "4 mm"
```

A nearest-distance heuristic links `width` to the adjacent `18 mm` (a competitive hard negative). On probe #3 (`propertyValue: width -> 18 mm`), a single forward pass compares next-token logits `'A'` vs `'B'`:

- Before fine-tuning, proximity and unit compatibility pull the base model into `logit('A') - logit('B') > 0` (false positive cross-link).
- After fine-tuning, Layer-23 LoRA scores `width -> 18 mm` strongly negative (`delta < 0`, rejected) while scoring `width -> 4 mm` strongly positive (`delta > 0`, accepted).

### Directory Structure

```text
mulms-measurement-linking/
├── mulms-measurement-linking.ipynb     # English compiled notebook
├── mulms-measurement-linking-zh.ipynb  # Chinese compiled notebook
├── requirements-linux-py311-cu130.txt  # Locked GPU software environment
├── recipe.json                         # Hyperparameters (Layer-23 MLA r=8, lr=4.5e-4, batch=32)
├── run.sh                              # Staged offline CPU & GPU pipeline runner
├── corpus.py                           # MuLMS BRAT/Parquet parser & binary probe constructor
├── download.py                         # SHA-256-verified base model downloader
├── ling.py                             # Pinned Ling-3.0-tiny loader (eager attention, 4-bit NF4)
├── attention.py                        # Layer-23 MLA LoRA module & single-query forward pass
├── extract.py                          # Frozen Layer 0..22 prefix state extractor
├── train.py                            # Sqrt-weighted binary logit-margin trainer
├── evaluate_adapter.py                 # Full 24-layer direct forward verification against cache
├── baselines.py                        # Nearest-distance & regularized logistic regression baselines
├── infer.py                            # Single-forward relation linking CLI on JSONL sentences
├── tests.py                            # Zero-GPU unit tests for spans, metrics, and loss math
└── results/                            # Complete reproducible audit logs, ablations & examples
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/mulms-measurement-linking/`.

### Step 1: Verify Parameter Math, Logit Margins, and Full Test Metrics on CPU

Without a GPU or model download, run `tests.py` and recompute exact parameter counts and 1,795-decision test F1 from the archived `results/` artifacts:

```{code-cell} ipython3
%%bash
# Run zero-GPU unit tests covering entity span indexing, binary cross-entropy, and strict edge F1
python3 tests.py
```

```{code-cell} ipython3
import json
import math
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "test_tuned.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "mulms-measurement-linking"
    if cand.exists():
        root = cand

# 1. Verify exact Layer-23 MLA LoRA parameter count: sum of r * (in_features + out_features)
dims = [(1536, 256), (256, 3072), (1536, 576), (512, 4096), (1536, 16), (2048, 1536)]
history = json.loads((root / "results" / "history.json").read_text(encoding="utf-8"))["tuned"]
rank = history["config"]["rank"]
trainable_params = sum(rank * (m + n) for m, n in dims)
assert trainable_params == history["trainable"] == 135808
print(f"Verified Layer-23 MLA r={rank} trainable parameters: {trainable_params:,} (~0.52 MB)")

# 2. Recompute strict micro-F1 across all 1,795 test decisions (7 held-out papers)
for tag in ("base", "calibrated", "logit", "tuned"):
    m = json.loads((root / "results" / f"test_{tag}.json").read_text(encoding="utf-8"))["metrics"]
    a = m["all"]
    f1 = 2 * a["tp"] / (2 * a["tp"] + a["fp"] + a["fn"])
    assert math.isclose(f1, a["f1"], abs_tol=1e-7)
    print(
        f"{tag:12s} | Overall Edge F1: {f1:.2%} "
        f"| propertyValue: {m['propertyValue']['f1']:.2%} "
        f"| measuresProperty: {m['measuresProperty']['f1']:.2%} "
        f"| conditionProperty: {m['conditionProperty']['f1']:.2%}"
    )
```

### Step 2: Extract Frozen Layer 0..22 Prefix States and Fit Layer-23 LoRA on GPU

On a 16 GB GPU machine with MuLMS data prepared, run the staged `run.sh` pipeline:

```{code-cell} ipython3
%%bash
# Optional on a GPU workstation: download base model, extract frozen Layer 0..22 states, and fit Layer-23 LoRA
# python3 download.py --model Ling-3.0-tiny
# bash run.sh prepare
# bash run.sh extract
# bash run.sh fit
```

### Step 3: Run Full 24-Layer Direct Single-Forward Inference with the 0.52 MB Adapter

Download the published `mulms-v1.0.0` adapter from GitHub Releases and run `infer.py` directly on the full 24-layer model without needing prefix caches:

```{code-cell} ipython3
%%bash
# Download the 0.52 MB Layer-23 LoRA adapter and run full 24-layer single-forward inference on GPU
# curl -fL -o mulms-adapter.tar.gz \
#   https://github.com/0iostream/ling-cookbook/releases/download/mulms-v1.0.0/mulms-layer23-lora-v1.0.0.tar.gz
# mkdir -p adapter && tar -xzf mulms-adapter.tar.gz -C adapter
# python3 infer.py --model inclusionAI/Ling-3.0-tiny --adapter ./adapter --input examples.jsonl --out runs/pred.jsonl
```

+++

## 7. Typical Results

### Independent 177-Decision Cloud Verification (36 Sentences: Held-Out MuLMS + Synthetic Probes)

| Metric | Base `Ling-3.0-tiny` (Single-Forward Margin) | Fine-Tuned (`Layer-23 MLA QLoRA`) | Delta |
| :--- | :---: | :---: | :---: |
| Overall Directed Relation Edge F1 (177 decisions, 36 sentences) | 71.6% | 88.1% | +16.5 pp |
| Held-Out Official MuLMS Test Slice Edge F1 (124 decisions) | 68.8% | 83.8% | +15.0 pp |
| Synthetic `respectively` & Condition/Result Edge F1 (53 decisions) | 78.4% | 98.0% | +19.6 pp |
| Overall Binary Decision Precision (177 decisions) | 66.7% | 89.2% | +22.5 pp |
| Overall Binary Decision Recall (177 decisions) | 77.3% | 87.1% | +9.8 pp |

### Author Full MuLMS Held-Out Benchmark and Competitive-Negative Ablation (1,795 Decisions)

| Method (7 held-out test papers, 644 gold directed edges) | Overall Strict Micro-F1 | `propertyValue` F1 | `conditionProperty` F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Base `Ling-3.0-tiny` (zero margin threshold) | 61.83% | 69.28% | 45.10% | High nearby-value cross-link false positives |
| Base + Validation Threshold Calibration | 64.03% | 71.15% | 48.04% | Scalar shift cannot fix positional ordering |
| CPU Bag-of-Words + Layout Logistic Regression (`logit`) | 73.23% | 79.91% | 55.47% | Strong local baseline; weaker on condition clauses |
| Layer-23 MLA QLoRA (full 24-layer direct forward) | 79.28% | 78.48% | 68.97% | 0.52 MB adapter; 99.89% agreement with cache |

Across 3 random seeds, removing 2,417 same-value competitive negatives (`no_competitors`) causes competitive false-positive cross-links to more than double from `14.18% ± 0.96%` to `36.42% ± 1.65%` (whereas randomly dropping 2,417 ordinary negatives yields `15.35%`), confirming that within-sentence competitive negatives drive positional disambiguation.

+++

## 8. Troubleshooting and Further Exploration

### Consumer 8 GB GPU Serving and Shared-Prefix Acceleration

1. High-Throughput Serving on 8 GB Consumer GPUs or Free T4
   - Because the adapter adds only 0.52 MB and requires zero autoregressive `generate()` steps, a single 8 GB GPU in 4-bit NF4 scores batches of binary relation probes an order of magnitude faster than JSON generation.
2. Shared Sentence-Prefix KV Caching and Multi-Layer Scaling
   - Place the shared sentence context before candidate-pair query suffixes so all candidate probes in a sentence reuse one prefilled KV prefix.
   - For harder cross-sentence relation tasks, extend the exact same single-step `logit('A') - logit('B')` cross-entropy objective to the top 4–8 layers using standard uncached 4-bit QLoRA.

### Common Troubleshooting

- Mismatched `'A'` / `'B'` token IDs: Leading-space `' A'` and bare `'A'` map to distinct vocabulary IDs; always verify target token IDs against `apply_chat_template(..., add_generation_prompt=True)` as done in `ling.py` and `scoring.py`.
- Drift between cached and direct 24-layer evaluation: Enforce `attn_implementation="eager"` and identical 4-bit NF4 double-quantization flags across extraction and evaluation.
