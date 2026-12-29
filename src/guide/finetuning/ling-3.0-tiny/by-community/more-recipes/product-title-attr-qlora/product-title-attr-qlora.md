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

- Thanks to [@startover666](https://github.com/startover666) for providing this fine-tuning recipe.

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

# Chinese Product-Title Attribute Extraction: Single-T4 QLoRA for Ling-3.0-tiny and Open-Vocabulary Generalization Analysis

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

Chinese e-commerce listings pack category, brand, model, sizing/capacity specs, and promotional boilerplate (*"Subsidy Deal"*, *"Free Express Shipping"*, *"Gift Box"*) into dense unsegmented title strings with inconsistent unit shorthands (`16+512G`, `250mlx12`, `1.5P`). An attribute extractor must populate category-specific JSON slots, strip promotional noise, and normalize units (`16GB`, `512GB`).

Fine-tuning [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (`enable_thinking=False`) via 4-bit NF4 QLoRA on a single free Tesla T4 (16 GB), this reference recipe pairs an in-vocabulary synthetic benchmark with a real unseen-brand open-vocabulary stress test:

- On the author's 400-case synthetic test split, strict schema compliance improves from 82.75% to 100.00%, attribute Micro-F1 rises from 65.70% to 98.85%, and record-level exact match rises from 4.75% to 91.25%.
- On our independent 55-case dual-distribution cloud verification, record-level exact match jumps from 44.0% to 96.0% (99.7% Micro-F1) on 25 in-vocabulary synthetic titles, whereas on 30 real Taobao/JD titles featuring unseen brands ([`data/test_open_brand_ood_30.jsonl`](data/test_open_brand_ood_30.jsonl)), unseen-brand accuracy improves from 83.3% to 93.3% and Micro-F1 rises from 74.4% to 79.8%, while full-record exact match drops to 20.0% (vs 13.3% base)—cleanly illustrating the generalization boundary of small closed-dictionary synthetic datasets when confronted with real long-tail cosmetic shade codes and multi-pack specs.

![Ling-3.0-tiny Chinese Product-Title Attribute Extraction Dual-Distribution Evaluation](../../../../../../resources/assets/product-title-attr-qlora/evaluation-before-after.png)

+++

## 2. Important Notes (Closed-Dictionary Synthetic Bias & Eager Attention Patch)

- Guarding against closed-vocabulary synthetic optimism: Although [`data/build_dataset.py`](data/build_dataset.py) deduplicates full entity-tuple hashes across train/val/test, each category samples from only 15–22 hardcoded brand names and 15 basic color words (*"White"*, *"Black"*). On real marketplace titles containing marketing shade codes (`#1966 Unrepeatable Red-Brown`) or compound multi-pack expressions, models trained purely on small slot dictionaries truncate unfamiliar value patterns. Always pair synthetic training with a brand-disjoint real-world evaluation set like [`data/test_open_brand_ood_30.jsonl`](data/test_open_brand_ood_30.jsonl).
- During cookbook curation we patched `attn_implementation="eager"` into [`train/train_qlora.py`](train/train_qlora.py), [`eval/evaluate_attr.py`](eval/evaluate_attr.py), and [`infer.py`](infer.py) so unpadded inputs never trigger bidirectional MLA attention under `sdpa`. On older SM75 T4 environments lacking Triton `fla` wheels, you can also import [`../cve-triage-qlora/torch_kda.py`](../cve-triage-qlora/torch_kda.py).

+++

## 3. Model and Fine-Tuning Framework

Built on `Transformers + PEFT + bitsandbytes` in 4-bit NF4 double quantization:

- Attaches `r=8, lora_alpha=16, lora_dropout=0.05` LoRA modules to `["q_proj", "k_proj", "v_proj", "o_proj"]`, hitting the 72 KDA linear-attention projections across 18 KDA layers (2,064,384 trainable parameters, 8.08 MB adapter) while keeping all 6 MLA layers and 128 routed MoE experts frozen.
- Masks system and user title tokens to `-100`, supervising only the compact JSON completion and `<|role_end|>`.

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| Published QLoRA Adapter Repo (8.08 MB) | [startover666/ling-3.0-tiny-product-title-attr-qlora-adapter](https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter) |
| Synthetic Dataset Builder & Stats | [`data/build_dataset.py`](data/build_dataset.py), [`data/dataset_stats.json`](data/dataset_stats.json) |
| Dual-Distribution Test Suites | [`data/test.jsonl`](data/test.jsonl) (400 in-vocab), [`data/test_open_brand_ood_30.jsonl`](data/test_open_brand_ood_30.jsonl) (30 real unseen-brand titles) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference Configuration |
| :--- | :--- |
| Training GPU | Single free Kaggle / Colab NVIDIA Tesla T4 (16 GB VRAM, 4-bit NF4, 13.22 GB peak VRAM; ~8.3 h for 2,000 samples x 3 epochs on T4, or ~35 min on L4 / RTX 4090) |
| Inference GPU | Any NVIDIA GPU with >= 8 GB VRAM (~4.6 GB VRAM in 4-bit NF4) |
| Software Stack | Python 3.10+, PyTorch 2.4+, `transformers>=4.57.6`, `peft>=0.18.1`, `bitsandbytes>=0.45.0` (see [`requirements.txt`](requirements.txt)) |

+++

## 5. Task Analysis

### Unit Normalization vs. Open-Vocabulary Shade Truncation

On standard electronics titles, the adapter strips promotional tags and normalizes `16+512G` cleanly:

```text
Input Title:
【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机

Base Output (unnormalized shorthand G):
{"品类":"手机","品牌":"小米","型号":"Redmi K80","运行内存":"16G","存储容量":"512G","颜色":"白色"}

Fine-Tuned QLoRA Output (normalized GB):
{"品类":"手机","品牌":"小米","型号":"Redmi K80","运行内存":"16GB","存储容量":"512GB","颜色":"白色"}
```

On a real cosmetics title (`YSL圣罗兰小金条细管口红 #1966无法复刻红棕 哑光显白 2.2g 七夕礼盒装`), the adapter generalizes well to the unseen brand `YSL圣罗兰`, finish `哑光`, and weight `2.2g`, but truncates the shade code `#1966无法复刻红棕` to `"红棕"` because `#number + marketing shade` patterns never appeared in the synthetic color list.

### Directory Structure

```text
product-title-attr-qlora/
├── product-title-attr-qlora.ipynb      # English compiled notebook
├── product-title-attr-qlora-zh.ipynb   # Chinese compiled notebook
├── requirements.txt                    # Python package dependencies
├── infer.py                            # 5-category demo & custom title GPU CLI
├── data/
│   ├── build_dataset.py                # Deterministic multi-category synthetic title builder
│   ├── dataset_stats.json              # Category & split counts
│   ├── val.jsonl                       # 250 validation records
│   ├── test.jsonl                      # 400 in-vocabulary synthetic test records
│   └── test_open_brand_ood_30.jsonl    # 30 real e-commerce titles with unseen brands & shades
├── train/
│   └── train_qlora.py                  # Single-GPU 4-bit NF4 completion-only QLoRA trainer
├── eval/
│   └── evaluate_attr.py                # Schema, attribute Micro-F1 & record exact-match scorer
└── results/
    └── eval_results.json               # Archived 400-case Base vs QLoRA evaluation output
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/more-recipes/product-title-attr-qlora/`.

### Step 1: Rebuild the 2,000-Row Training Split on CPU and Inspect Archived Metrics

```{code-cell} ipython3
%%bash
# Deterministically rebuild data/train.jsonl (2,000 samples) on CPU
python3 data/build_dataset.py
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_results.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "more-recipes" / "product-title-attr-qlora"
    if cand.exists():
        root = cand

res = json.loads((root / "results" / "eval_results.json").read_text(encoding="utf-8"))
for key in ("base_metrics", "qlora_metrics", "base", "qlora"):
    if key in res and isinstance(res[key], dict):
        m = res[key].get("overall", res[key])
        if "micro_f1" in str(m):
            print(key, {k: m[k] for k in list(m)[:6]})
```

### Step 2: Launch Single-GPU 4-bit QLoRA Training

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU instance: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Launch single-GPU 4-bit QLoRA training (use --batch-size 4 --grad-accum 4 on 24GB L4/4090)
# python3 train/train_qlora.py --train-file data/train.jsonl --val-file data/val.jsonl --output-dir runs/ling/adapter
```

### Step 3: Evaluate on Both In-Vocabulary and Real Unseen-Brand Suites

```{code-cell} ipython3
%%bash
# Clone the published 8.08 MB QLoRA adapter and run both in-vocab and real unseen-brand evaluations
# git clone --depth 1 https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git ./published_adapter
# python3 infer.py --adapter ./published_adapter
# python3 eval/evaluate_attr.py --adapter ./published_adapter --test-file data/test_open_brand_ood_30.jsonl
```

+++

## 7. Typical Results

### Independent 55-Case Dual-Distribution Cloud Verification (25 In-Vocab vs. 30 Real Unseen-Brand)

| Split and Metric | Base `Ling-3.0-tiny` (4-bit NF4) | Fine-Tuned (`QLoRA r=8`) | Delta |
| :--- | :---: | :---: | :---: |
| In-Vocab Synthetic (25): Record-Level Exact Match | 44.0% | 96.0% | +52.0 pp |
| In-Vocab Synthetic (25): Attribute Micro-F1 | 88.2% | 99.7% | +11.5 pp |
| Real Unseen-Brand Titles (30): Strict Schema Compliance | 90.0% | 100.0% | +10.0 pp |
| Real Unseen-Brand Titles (30): Unseen Brand Extraction Acc | 83.3% | 93.3% | +10.0 pp |
| Real Unseen-Brand Titles (30): Attribute Micro-F1 | 74.4% | 79.8% | +5.4 pp |
| Real Unseen-Brand Titles (30): Record-Level Exact Match | 13.3% | 20.0% | +6.7 pp |

+++

## 8. Troubleshooting and Further Exploration

### Cutting T4 Training Runtime by 5x and Scaling Open-Vocabulary Generalization

1. Reducing Single-T4 Runtime from 8.3 Hours to Under 1.5 Hours
   - Lower `--max-length` from `896` to `448` (titles + single-line JSON fit under 380 tokens) and apply completion-only LM-head projection (`patch_ling3_fast_lm_head` from [`../../python-traceback-diagnosis/scripts/common.py`](../../python-traceback-diagnosis/scripts/common.py)) to avoid computing 157,184-vocab logits over prompt padding.
2. Improving Real Marketplace Generalization
   - Augment synthetic templates with 1,000–2,000 real marketplace titles (e.g., from public MUGE / OpenBG e-commerce corpora) covering `#code + shade` strings, nested multipacks (`250ml*12*2`), and bilingual model SKUs, enforcing strict brand-disjoint train/test splits.
