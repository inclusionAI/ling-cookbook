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

- Thanks to [@Zeyu66666](https://github.com/Zeyu66666) for providing this fine-tuning recipe.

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

# Python Traceback Root-Cause Diagnosis and Single-Line Repair: 4-bit QLoRA for Ling-3.0-tiny on T4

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

In automated program repair and CI test debugging, the final frame of a Python traceback frequently points to where a symptom crashes rather than the upstream line holding the actual defect (such as an inverted guard clause, unguarded dictionary lookup, or local scope shadowing). Prompting an unadapted compact model often yields conversational prose that breaks JSON parsers, or superficial edits on the crash line that break normal regression cases.

With thinking disabled (`enable_thinking=False`), this recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) using 4-bit NF4 QLoRA on a single free Kaggle or Colab NVIDIA T4 GPU (16 GB VRAM). Given numbered Python source code and a real runtime traceback, the model emits a strict 5-key JSON diagnosis and patch:

- Classifies the failure into 10 standard Python runtime exception types and a 20-class fine-grained root-cause taxonomy (for example distinguishing `empty_denominator_length` after list filtering from `local_shadowing_before_assignment`).
- Pinpoints the 1-based `faulty_line` to edit (including lines upstream of the crash frame) and emits an indentation-preserving single-line replacement `fixed_line` verified inside an isolated Python subprocess sandbox against both trigger and regression assertions.
- On the author's 150-case held-out benchmark across 40 unseen function families, strict JSON schema compliance rises from 14.67% to 96.67%, 20-class root-cause Macro-F1 rises from 14.52% to 92.19%, and sandbox unit-test Exec Pass@1 rises from 32.00% (48/150) to 76.67% (115/150). On an independent 54-case cloud sandbox verification (30 unseen template items + 24 handwritten wild functions), sandbox Exec Pass@1 rises from 22.2% to 81.5% (reaching 70.8% on the 24 handwritten wild functions) and root-cause accuracy rises from 11.1% to 90.7%.

![Ling-3.0-tiny Python Traceback Root-Cause Diagnosis and Single-Line Repair Evaluation](../../../../../resources/assets/python-traceback-diagnosis/evaluation-before-after.png)

+++

## 2. Important Notes

- Scope is intentionally bounded to single-file, single-line minimal patches across 10 common Python exception classes and 20 root causes (`KeyError`, `IndexError`, `TypeError`, `ValueError`, `AttributeError`, `ZeroDivisionError`, `UnboundLocalError`, `NameError`, `RecursionError`, `AssertionError`). Multi-line refactoring and cross-module interface changes are outside this contract.
- Both `scripts/evaluate.py` and `scripts/infer_demo.py` execute patched functions to verify unit tests. In any production integration, always execute candidate patches inside a network-isolated container or sandboxed subprocess with strict CPU/time limits—never `exec` model-generated code inside a host service process.
- On pre-Ampere SM75 GPUs (Tesla T4), always load `Ling-3.0-tiny` with `attn_implementation="eager"` and keep `KdaSafePadCollator` active during training so batch sequence lengths are padded to at least 72 tokens (multiples of 8), avoiding KDA chunk-mode short-sequence shape assertions.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` (7.9B total parameters, 1.3B active per token) combines 18 KDA linear-attention layers, 6 MLA latent-attention layers, and 23 128-expert MoE layers. [`scripts/common.py`](scripts/common.py) and [`scripts/train_qlora.py`](scripts/train_qlora.py) tailor 4-bit NF4 QLoRA to fit comfortably on a single 16 GB T4 for training and an 8 GB consumer GPU for inference:

- Freezes all 128 routed experts and router gates, attaching `r=8, lora_alpha=16` LoRA adapters across all 102 attention projection modules (`q_proj`, `k_proj`, `v_proj`, `o_proj` in KDA layers and `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `dense` in MLA layers; 2,804,736 trainable parameters, 10.73 MB adapter).
- Applies `patch_ling3_fast_lm_head` so the 157,184-token vocabulary projection runs only on completion positions (`labels != -100`), keeping peak allocated VRAM at 6.43 GB (10.07 GB reserved) on T4.
- Builds 700 train / 100 val / 150 test cases in [`scripts/build_dataset.py`](scripts/build_dataset.py) from 160 handwritten function families (100 / 20 / 40 family-disjoint split), capturing real Python subprocess tracebacks and enforcing zero normalized-AST skeleton overlap across splits via [`scripts/validate_dataset.py`](scripts/validate_dataset.py).

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| QLoRA Adapter Archive (10.73 MB) | [GitHub Release `ling3-traceback2fix-v1.0`](https://github.com/Zeyu66666/ling-cookbook/releases/tag/ling3-traceback2fix-v1.0) |
| Dataset Builder & AST Validator | [`scripts/build_dataset.py`](scripts/build_dataset.py), [`scripts/validate_dataset.py`](scripts/validate_dataset.py) |
| Training Config & Eval Splits | [`configs/qlora_t4.yaml`](configs/qlora_t4.yaml), [`data/val.jsonl`](data/val.jsonl) (100), [`data/test.jsonl`](data/test.jsonl) (150) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference Configuration |
| :--- | :--- |
| Training GPU | Single free Kaggle / Colab NVIDIA Tesla T4 (16 GB VRAM, SM75, FP16 compute; 6.43 GB peak allocated / 10.07 GB reserved) |
| Inference GPU | Any NVIDIA GPU with >= 8 GB VRAM (e.g., RTX 4060 / 4060 Ti 8 GB, T4, L4); ~4.6 GB VRAM in 4-bit NF4 |
| Runtime | ~5.1 hours for 700 samples x 3 epochs (132 optimizer steps) on T4; ~25–40 min on L4 or RTX 4090 |
| Software Stack | Python 3.10+, PyTorch 2.4+, `transformers>=4.57.6`, `peft>=0.18.1`, `bitsandbytes>=0.45.0`, `flash-linear-attention==0.4.2` (see [`requirements.txt`](requirements.txt)) |

+++

## 5. Task Analysis

### Upstream Faulty-Line Localization Walkthrough

Consider `avg_latency_ms` below: the runtime crash occurs on line 5 (`ZeroDivisionError`), whereas the actual bug is on line 3 where the emptiness guard checks `samples` instead of the filtered list `valid`:

```text
Numbered Buggy Python Code:
1 | def avg_latency_ms(samples):
2 |     valid = [ms for ms in samples if ms > 0]
3 |     if not samples:
4 |         return 0.0
5 |     return round(sum(valid) / len(valid), 2)

Runtime Traceback:
Traceback (most recent call last):
  File "snippet.py", line 6, in <module>
    assert avg_latency_ms([0, -5]) == 0.0
  File "snippet.py", line 5, in avg_latency_ms
    return round(sum(valid) / len(valid), 2)
ZeroDivisionError: division by zero
```

Before fine-tuning, the base model frequently invents non-canonical `root_cause` strings and patches line 5 with `max(1, len(samples))`, silently corrupting averages on mixed positive/negative lists. After fine-tuning, the model localizes line 3 and preserves exact 4-space indentation:

```json
{
  "exception_type": "ZeroDivisionError",
  "root_cause": "empty_denominator_length",
  "faulty_line": 3,
  "fixed_line": "    if not valid:",
  "explanation": "Check the filtered list `valid` instead of raw `samples` before dividing by `len(valid)`."
}
```

### Directory Structure

```text
python-traceback-diagnosis/
├── python-traceback-diagnosis.ipynb     # English compiled notebook
├── python-traceback-diagnosis-zh.ipynb  # Chinese compiled notebook
├── requirements.txt                     # Pinned Python dependencies
├── configs/
│   └── qlora_t4.yaml                    # Single-T4 4-bit NF4 QLoRA hyperparameters
├── data/
│   ├── dataset_stats.json               # Split counts and zero-AST-overlap audit summary
│   ├── val.jsonl                        # 100 validation cases (20 unseen function families)
│   └── test.jsonl                       # 150 held-out test cases (40 unseen function families)
├── scripts/
│   ├── common.py                        # Taxonomy, prompt template, FastLMHead & subprocess sandbox
│   ├── family_schema.py                 # Function family specification dataclass
│   ├── families_*.py                    # 160 handwritten bug families across 10 exception types
│   ├── build_dataset.py                 # Deterministic 700/100/150 builder with live traceback capture
│   ├── validate_dataset.py              # Family-disjoint & normalized AST skeleton overlap checker
│   ├── train_qlora.py                   # Completion-only 4-bit QLoRA trainer with KdaSafePadCollator
│   ├── evaluate.py                      # Base vs QLoRA evaluator with parallel sandbox unit tests
│   └── infer_demo.py                    # Standalone 4-bit GPU inference & live sandbox patch demo
├── tests/
│   └── test_pipeline.py                 # Offline CPU unit tests for schema, patching, and splits
└── results/
    ├── train_summary.json               # Kaggle T4 training telemetry and peak VRAM stats
    ├── train_log_history.json           # Step-by-step training and validation loss curve
    └── eval_results.json                # 150-case Base vs QLoRA per-exception metrics
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/python-traceback-diagnosis/`.

### Step 1: Rebuild Training Split and Run Zero-GPU Pipeline Checks

`data/val.jsonl` (100 cases) and `data/test.jsonl` (150 cases) ship in the repository. Run `build_dataset.py` on any CPU machine to deterministically generate `data/train.jsonl` (700 cases) in a few seconds and verify zero normalized-AST overlap across splits:

```{code-cell} ipython3
%%bash
# Deterministically build data/train.jsonl (700 cases) and run AST zero-leakage checks on CPU
python3 scripts/build_dataset.py
python3 scripts/validate_dataset.py
python3 -m unittest discover -s tests -v
```

### Step 2: Launch Single-GPU 4-bit QLoRA Fine-Tuning

Once GPU packages are installed, start 3-epoch completion-only QLoRA training with `scripts/train_qlora.py`:

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU instance: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Launch single-GPU 4-bit NF4 QLoRA fine-tuning (peak ~10.1 GB reserved VRAM on T4)
# python3 scripts/train_qlora.py --config configs/qlora_t4.yaml
```

### Step 3: Run Live Sandbox Inference Demo and Benchmark Evaluation

Download the published `ling3-traceback2fix-v1.0` adapter from GitHub Releases to run the 3-case live sandbox repair demo (`infer_demo.py`) or full 150-case evaluation (`evaluate.py`):

```{code-cell} ipython3
%%bash
# Download published QLoRA adapter and run live sandbox inference demo on GPU
# curl -fL -o traceback2fix-adapter.zip \
#   https://github.com/Zeyu66666/ling-cookbook/releases/download/ling3-traceback2fix-v1.0/ling3-traceback2fix-qlora-adapter.zip
# unzip -q traceback2fix-adapter.zip -d ./published_adapter
# python3 scripts/infer_demo.py --adapter ./published_adapter
# python3 scripts/evaluate.py --adapter ./published_adapter --test-file data/test.jsonl
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_results.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "python-traceback-diagnosis"
    if cand.exists():
        root = cand

res = json.loads((root / "results" / "eval_results.json").read_text(encoding="utf-8"))
for split_key in ("base", "qlora"):
    if split_key in res:
        m = res[split_key]["metrics"]
        print(
            f"{m['eval_name']:14s} | Schema: {m['schema_compliance_rate']:.2%} "
            f"| RootCause Macro-F1: {m['root_cause_macro_f1']:.2%} "
            f"| Line Acc: {m['faulty_line_accuracy']:.2%} "
            f"| Exec Pass@1: {m['exec_pass_at_1']:.2%}"
        )
```

+++

## 7. Typical Results

### Independent 54-Case Cloud Sandbox Verification (30 Held-Out + 24 Handwritten Wild Functions)

Evaluated in an isolated Python subprocess sandbox on Colab T4 across 30 held-out unseen-family cases and 24 newly handwritten Python functions outside the dataset generator:

| Metric | Base `Ling-3.0-tiny` (4-bit NF4) | Fine-Tuned (`QLoRA r=8`) | Delta |
| :--- | :---: | :---: | :---: |
| Strict 5-Key JSON & Single-Line Patch Validity (54 cases) | 64.8% | 98.1% | +33.3 pp |
| 20-Class Fine-Grained Root-Cause Accuracy (54 cases) | 11.1% | 90.7% | +79.6 pp |
| Exact 1-Based Faulty-Line Localization (54 cases) | 37.0% | 88.9% | +51.9 pp |
| Subprocess Sandbox Exec Pass@1 (all 54 cases) | 22.2% (12/54) | 81.5% (44/54) | +59.3 pp |
| Subprocess Sandbox Exec Pass@1 (30 held-out unseen families) | 23.3% (7/30) | 90.0% (27/30) | +66.7 pp |
| Subprocess Sandbox Exec Pass@1 (24 handwritten wild functions) | 20.8% (5/24) | 70.8% (17/24) | +50.0 pp |

### Author 150-Case Held-Out Benchmark (40 Unseen Function Families)

| Metric (150 test cases across 10 exception classes) | Base Model | Fine-Tuned QLoRA | Delta |
| :--- | :---: | :---: | :---: |
| Strict JSON Schema Compliance | 14.67% (22/150) | 96.67% (145/150) | +82.00 pp |
| 20-Class Root-Cause Accuracy / Macro-F1 | 14.00% / 14.52% | 92.00% / 92.19% | +77.67 pp (Macro-F1) |
| Faulty-Line Localization Accuracy (`faulty_line`) | 52.00% (78/150) | 85.33% (128/150) | +33.33 pp |
| Isolated Sandbox Unit-Test Exec Pass@1 | 32.00% (48/150) | 76.67% (115/150) | +44.67 pp |

+++

## 8. Troubleshooting and Further Exploration

### Consumer 8 GB GPU Inference and Faster Ampere/Ada Training

1. Local Inference on 8 GB Consumer GPUs (RTX 4060 / 4060 Ti 8 GB)
   - `scripts/infer_demo.py` caps GPU allocation via `--max-gpu-mib 7200`; 4-bit NF4 weights occupy ~4.6 GB VRAM, enabling offline local patch diagnosis and sandbox testing.
2. Faster Training on 24 GB Ampere/Ada GPUs (L4 / RTX 3090 / 4090)
   - `compute_dtype: auto` in `configs/qlora_t4.yaml` automatically selects native BF16 on SM80+ GPUs; increasing `per_device_train_batch_size` to `4` with `gradient_accumulation_steps: 4` shortens 3-epoch training from 5.1 hours on T4 to ~25 minutes.

### Common Troubleshooting and Next Steps

- KDA short-sequence shape assertion during training: Keep `KdaSafePadCollator` enabled so batches smaller than 65 tokens are right-padded to `>=72` (multiple of 8).
- `IndentationError` when applying predicted patches: Never `.strip()` leading whitespace from `fixed_line`; use `apply_single_line_patch` in `scripts/common.py`.
- Further exploration: Extend the output schema from single-line replacement to bounded 3–5 line unified diff hunks and apply execution-verified GRPO rewards using sandbox test outcomes.
