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

- Thanks to [@123456789532](https://github.com/123456789532) for providing this fine-tuning recipe.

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

# Chinese Notice-to-Calendar JSON Extraction: Fine-Tuning Ling-3.0-tiny with Deterministic Date Lookup Tables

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

Group-chat announcements in campus or workplace channels frequently mix colloquial greetings, last-minute rescheduling overrides (*"Thursday's 14:00 compiler Q&A is moved to next Tuesday 15:30–17:00"*), and dated postponement notices (*"Due to typhoon warnings, Friday's 19:00 Gala is suspended until further notice"*). Asking a compact LLM to perform raw calendar arithmetic in its weights often produces ±1-day or ±7-day offsets across month/year boundaries, whereas regex rules struggle to separate superseded dates and cancelled events from active schedules.

With thinking disabled (`enable_thinking=False`), this reference recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) via native BF16 LoRA on a single Google Colab NVIDIA L4 (22 GB VRAM), pairing deterministic host-side calendar generation with learned semantic disambiguation:

- [`common.py`](common.py) deterministically computes a 14-day weekday-alias-to-ISO-date lookup table from the message's `reference_time` and prepends it to the prompt, offloading calendar arithmetic to plain Python while letting the fine-tuned model resolve reschedule overrides, durations, and 7-field JSON extraction.
- Rejects dated non-events (postponements without a new date, holiday announcements, post-event recaps) cleanly with null slots, backed by conservative post-inference consistency checks in [`time_check.py`](time_check.py).
- On the author's 150-case reviewed test split and 26 real anonymized campus group notices, positive start+end exact match rises from 29.1% / 31.6% zero-shot (59.1% / 57.9% 3-shot) to 96.9% / 84.2%. On an independent 56-case cloud verification (26 real campus notices + 6 held-out + 24 synthetic cross-year reschedules and negative notices), positive both-time exact match rises from 46.2% to 87.2% (100.0% on the 14 synthetic reschedule/cross-year items) and non-event rejection rises from 82.4% to 94.1%.

![Ling-3.0-tiny Chinese Notice-to-Calendar JSON Extraction Evaluation](../../../../../../resources/assets/notice-to-calendar-lora/evaluation-before-after.png)

+++

## 2. Important Notes

- On open-ended free-text slots (`title` and `action_required`) in the 26 real colloquial campus notices, benign span-boundary differences (such as *"Compiler Q&A"* vs *"Compiler Course Q&A"*) cap strict 7-field character-identical record match at 34.6%, even though start/end time extraction and event filtering are high. Evaluate colloquial extraction quality with field-level character similarity (which improves from 69.4% to 82.6%) alongside exact timestamp match.
- Keep `CALENDAR_STYLE="table"` (the default in [`common.py`](common.py)) at inference time so prompt formatting matches the published `v1.1` adapter; omitting the lookup table re-introduces relative weekday arithmetic errors.
- [`time_check.py`](time_check.py) intentionally abstains on recurring expressions (*"every Wednesday"*) and academic week numbers (*"Week 17 Saturday"*); bind an institution-specific semester calendar table if your notices use academic week numbering.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` (7.9B total parameters, 1.3B active per token) combines 18 KDA linear-attention layers, 6 MLA latent-attention layers, and 23 128-expert MoE layers. [`model_utils.py`](model_utils.py) and [`train/train_lora.py`](train/train_lora.py) implement three key safeguards:

- Enforces `attn_implementation="eager"` and runs an automated `assert_causal()` suffix-perturbation check before training so MLA layers never degrade into bidirectional attention under all-ones `sdpa` masks.
- Freezes all 128 routed experts and router gates, attaching native BF16 `r=16, lora_alpha=32` LoRA adapters to all 102 attention projections across 18 KDA + 6 MLA layers (5,609,472 trainable parameters, 19.79 MB archive) with completion-only cross-entropy loss.
- Constructs training and validation splits via deterministic date solvers ([`data/time_rules.py`](data/time_rules.py)) plus leak-checked colloquial paraphrasing ([`data/checks.py`](data/checks.py)) over anchor-date ranges strictly disjoint from the test split.

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| LoRA Adapter Archive (19.79 MB) | [GitHub Release `v1.1` (`notice-to-calendar-lora`)](https://github.com/123456789532/notice-to-calendar-lora/releases/tag/v1.1) |
| Bundled Train & Real Test Splits | [`data/train.jsonl`](data/train.jsonl), [`data/test.jsonl`](data/test.jsonl) (150), [`data/test_real.jsonl`](data/test_real.jsonl) (26 real campus notices) |
| Causality & Loss-Shift Preflight | [`model_utils.py`](model_utils.py), [`train/check_loss.py`](train/check_loss.py) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference Configuration |
| :--- | :--- |
| Training GPU | Single Google Colab NVIDIA L4 (22.5 GB VRAM, native BF16 LoRA, 195 steps in ~2.3 hours) |
| Lightweight Inference | Free 15 GB Colab T4 (~4.8 GB VRAM in 4-bit NF4) or 24 GB GPU (~15.6 GB VRAM in native BF16) |
| Software Stack | Python 3.10+, PyTorch 2.4+, `transformers>=4.57.6`, `peft>=0.18.1`, `flash-linear-attention==0.4.2` (see [`requirements.txt`](requirements.txt)) |

+++

## 5. Task Analysis

### Cross-Year Reschedule Walkthrough with the 14-Day Date Table

Given anchor timestamp `2026-12-28 10:00 (Monday)`, [`common.py`](common.py) prepends a deterministic 2-week mapping table to the raw Chinese announcement:

```text
Reference Time: 2026-12-28 10:00 (Monday)
Deterministic 14-Day Lookup Table:
  Mon this week / Today = 2026-12-28
  ...
  Thu this week = 2026-12-31
  ...
  Tue next week = 2027-01-05

Notice Text:
各位同学，原定本周四 14:00 的编译原理答疑改到下周二 15:30-17:00，地点换到曹光彪东楼 204，请大家带上实验报告。
```

Before fine-tuning—even with the exact same 14-day lookup table present—the base model frequently extracts the superseded Thursday slot (`2026-12-31 14:00`) or omits `end_time`. After fine-tuning, the adapter resolves the cross-year reschedule cleanly:

```json
{
  "is_event": true,
  "title": "编译原理答疑",
  "event_type": "academic",
  "start_time": "2027-01-05 15:30",
  "end_time": "2027-01-05 17:00",
  "location": "曹光彪东楼 204",
  "action_required": "带上实验报告"
}
```

### Directory Structure

```text
notice-to-calendar-lora/
├── notice-to-calendar-lora.ipynb      # English compiled notebook
├── notice-to-calendar-lora-zh.ipynb   # Chinese compiled notebook
├── requirements.txt                   # Python dependencies
├── common.py                          # Schema, prompt builder & deterministic 14-day table generator
├── model_utils.py                     # Eager attention loader & assert_causal() verification probe
├── time_check.py                      # Post-inference conservative date consistency checker
├── infer.py                           # Built-in 6-scenario demo & custom notice CLI
├── data/
│   ├── time_rules.py                  # Deterministic relative-date & clock-time solver
│   ├── slots.py                       # Campus/office scenario slots & negative templates
│   ├── build_skeletons.py             # Disjoint anchor-date skeleton generator
│   ├── checks.py                      # Hallucinated venue/date leakage filter for paraphrases
│   ├── train.jsonl                    # Primary SFT training split
│   ├── train_extra.jsonl              # Targeted hard-negative & boundary supplement split
│   ├── val.jsonl                      # Validation split
│   ├── test.jsonl                     # 150-case human-reviewed benchmark split
│   ├── test_dates.jsonl               # Date-expression stress-test split
│   └── test_real.jsonl                # 26 anonymized real campus group notices
├── train/
│   ├── check_loss.py                  # Causal mask & completion-loss shift preflight check
│   └── train_lora.py                  # Native BF16 attention-only LoRA trainer
├── eval/
│   ├── run_inference.py               # Zero-shot Base, 3-shot Base, and LoRA batch runner
│   └── evaluate.py                    # Strict JSON, time exact match & field-score evaluator
└── results/
    ├── train_config.json              # Saved L4 training configuration
    ├── eval_summary.json              # Full Base (0-shot / 3-shot) vs LoRA evaluation metrics
    └── error_analysis.txt             # Categorized residual error breakdown
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/more-recipes/notice-to-calendar-lora/`.

### Step 1: Run Zero-GPU Evaluator Self-Tests and Dataset Audit on CPU

```{code-cell} ipython3
%%bash
# Run zero-GPU evaluator unit self-tests and dataset split audit on CPU
python3 eval/evaluate.py --self-test
python3 data/audit.py
```

### Step 2: Run Causality Preflight and Native BF16 LoRA Training on GPU

```{code-cell} ipython3
%%bash
# Optional on a fresh Colab GPU runtime: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Preflight check for eager causal attention and completion-only token alignment
# python3 train/check_loss.py

# Launch native BF16 LoRA training on a 22GB+ GPU (e.g., Colab L4)
# python3 train/train_lora.py --output-dir outputs/lora_v1_1
```

### Step 3: Run the 6-Scenario Inference Demo and Inspect Archived Metrics

```{code-cell} ipython3
%%bash
# Download published v1.1 LoRA adapter and run the 6-case notice extraction demo on GPU
# curl -fL -o notice-lora-v1.1.tar.gz \
#   https://github.com/123456789532/notice-to-calendar-lora/releases/download/v1.1/adapter-v1.1.tar.gz
# mkdir -p adapter_v1_1 && tar -xzf notice-lora-v1.1.tar.gz -C adapter_v1_1
# python3 infer.py --adapter ./adapter_v1_1
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_summary.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "more-recipes" / "notice-to-calendar-lora"
    if cand.exists():
        root = cand

summary = json.loads((root / "results" / "eval_summary.json").read_text(encoding="utf-8"))["modes"]
for mode in ("base_zeroshot", "base_fewshot", "lora"):
    if mode in summary:
        t = summary[mode]["test"]
        r = summary[mode]["test_real"]
        print(
            f"{mode:15s} | Test(150) Time-Both-EM: {t['time_both_em']:.1%} "
            f"| Real(26) Time-Both-EM: {r['time_both_em']:.1%}, Neg-Reject: {r['negative_rejection_rate']:.1%}"
        )
```

+++

## 7. Typical Results

### Independent 56-Case Cloud Verification (26 Real Campus Notices + 6 Held-Out + 24 Synthetic)

Both Base and Fine-Tuned models receive the identical deterministic 14-day lookup table:

| Metric | Base `Ling-3.0-tiny` (+ 14-Day Table) | Fine-Tuned (`LoRA v1.1`) | Delta |
| :--- | :---: | :---: | :---: |
| Strict 7-Field JSON Schema Validity (56 cases) | 96.4% | 100.0% | +3.6 pp |
| Positive Start+End Timestamp Exact Match (39 positive cases) | 46.2% | 87.2% | +41.0 pp |
| Synthetic Reschedule & Cross-Year Timestamp EM (14 positives) | 50.0% | 100.0% | +50.0 pp |
| Non-Event Cancellation / Holiday Rejection (17 negatives) | 82.4% | 94.1% | +11.7 pp |
| 26 Real Campus Notices 7-Field Character Similarity Score | 69.4% | 82.6% | +13.2 pp |

### Author 3-Way Baseline Comparison (150 Reviewed Test + 26 Real Campus Blind Test)

| Split and Metric | Zero-Shot Base | 3-Shot Base | Fine-Tuned LoRA (`v1.1`) |
| :--- | :---: | :---: | :---: |
| 150-Case Test: Start+End Timestamp Exact Match | 29.1% | 59.1% | 96.9% |
| 150-Case Test: Negative Non-Event Rejection Rate | 91.3% | 91.3% | 100.0% |
| 26 Real Campus Notices: Start+End Timestamp Exact Match | 31.6% | 57.9% | 84.2% |
| 26 Real Campus Notices: Negative Non-Event Rejection Rate | 57.1% | 42.9% | 100.0% |

+++

## 8. Troubleshooting and Further Exploration

### Free 15 GB Colab T4 Adaptation and Multi-Event Extension

1. Running on a Free 15 GB Colab T4
   - The published `v1.1` BF16 LoRA adapter loads cleanly atop a 4-bit NF4 base model (~4.8 GB VRAM, used in our 56-case cloud verification). For T4 training, enable 4-bit NF4 `BitsAndBytesConfig` in `model_utils.py` with gradient checkpointing (< 9 GB peak VRAM).
2. Extending Horizon Beyond 14 Days and Multi-Event Notices
   - Increase the lookup-table horizon in `common.py` from 14 to 28 days for longer-range notices without retraining; extend the schema to an `events: list[Event]` array if parsing multi-session conference agendas.
