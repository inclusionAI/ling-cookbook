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

- Thanks to [@yaodong-shen](https://github.com/yaodong-shen) for providing this fine-tuning recipe.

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

# Scientific Claim Verification and Evidence Sentence Localization: Single-GPU BF16 LoRA for Ling-3.0-tiny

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

In scientific literature assistants and academic RAG gateways, general-purpose small language models often fabricate sentence citations or force affirmative verdicts when a retrieved abstract shares domain keywords without actually proving or refuting a claim. Operating with thinking disabled (`enable_thinking=False`), this recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) using single-GPU native BF16 LoRA for sentence-level evidence localization and 3-way claim verification:

- Given a scientific claim and a sentence-numbered abstract (`[0], [1], ...`), the model first selects up to three 0-based direct evidence indices (`evidence_sentences`, sorted ascending) before committing to `verdict` (`SUPPORT`, `CONTRADICT`, or `NOT_ENOUGH_INFO`).
- When an abstract lacks sufficient evidence or is a high-overlap lexical distractor, the model abstains cleanly with `{"evidence_sentences": [], "verdict": "NOT_ENOUGH_INFO"}`.
- On the peer-reviewed AllenAI SciFact benchmark (decontaminated zero-leakage splits, 18.74 GB peak BF16 training VRAM, 12.1 minutes for 232 steps), 3-class Macro-F1 across all 339 SciFact Dev pairs rises from 45.83% to 77.66%, and rejection accuracy on 150 unseen BM25 hard-negative distractors jumps from 22.67% to 86.67%. In an independent 60-case cloud verification (30 unseen SciFact/BM25 items + 30 new cross-domain synthetic abstracts), Verdict Macro-F1 improves from 57.9% to 95.2% (100.0% on the cross-domain synthetic set) while NEI spurious-evidence hallucination drops from 80.0% to 4.0%.

![Ling-3.0-tiny Scientific Claim Verification Evaluation Before and After Fine-Tuning](../../../../../resources/assets/scientific-claim-verifier/evaluation-before-after.png)

+++

## 2. Important Notes

- Always pass `attn_implementation="eager"` when loading `Ling-3.0-tiny` for training, batched evaluation, or single-claim inference (enforced across `train/train_lora.py`, `eval/eval_scifact.py`, and `infer.py`). Cloud probing confirmed that omitting `attn_implementation="eager"` alters single-sample unpadded predictions due to MLA causal mask handling in the remote model code.
- Official AllenAI SciFact covers English biomedical abstracts (though independent verification confirms strong transfer to unseen semiconductor, materials, and economics abstracts in English). To deploy on Chinese papers, financial reports, or legal contracts, mix 300–500 domain examples using the same Evidence-First JSON schema.
- Automated leakage checks in `data/build_dataset.py` remove 2 exact normalized claim overlaps between raw SciFact `claims_train.jsonl` and `claims_dev.jsonl` (raw IDs `871` and `1291`) prior to train/val splitting, recording all SHA-256 digests in `data/dataset_stats.json`.
- In peer-review or clinical decision workflows, surface `evidence_sentences` as highlighted source spans for human verification rather than autonomous adjudication.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` has 7.9B total parameters and 1.3B active parameters per token (1 dense MLP layer, 23 128-expert MoE layers, 18 KDA linear-attention layers, and 6 MLA latent-attention layers). This recipe pairs `Transformers + PEFT` in native BF16 with [`train/fused_moe_patch.py`](train/fused_moe_patch.py):

- Packs all 23 frozen MoE routed-expert banks into contiguous 3D BF16 buffers via PyTorch `torch._grouped_mm`, completing 232 steps in ~12 minutes on a single GPU.
- Projects the 157,184-token `lm_head` strictly on supervised completion tokens (`labels != -100`, ~18 tokens on average) during training and the last token during decoding, keeping native BF16 training peak VRAM at 18.74 GB.
- Freezes all 128 routed experts and router gates, attaching `r=16, lora_alpha=32` LoRA adapters strictly to 234 attention and shared-expert modules (10.83M trainable parameters).

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| LoRA Adapter & Training Split | [GitHub Release (`yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora` v1.0.0)](https://github.com/yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora/releases/tag/v1.0.0) (38.2 MiB weights & 926-row `train.jsonl`) |
| Bundled Validation & Test Splits | [`data/val.jsonl`](data/val.jsonl) (127 pairs), [`data/test_scifact_dev.jsonl`](data/test_scifact_dev.jsonl) (339 official Dev pairs), [`data/test_hard_neg_nei.jsonl`](data/test_hard_neg_nei.jsonl) (150 unseen BM25 hard negatives) |
| Upstream Benchmark | AllenAI SciFact (Wadden et al., EMNLP 2020) |

+++

## 4. Hardware and Software Requirements

| Item | Verified Configuration |
| :--- | :--- |
| Training & BF16 Eval GPU | Author run used 1x NVIDIA H100 (80 GB); because BF16 training peaks at 18.74 GB VRAM, a single 24 GB GPU (RTX 3090 / 4090 / A10 / L4) also fits directly |
| Lightweight Inference GPU | Free single Colab T4 (15 GB) uses ~4.5 GB VRAM in 4-bit NF4 |
| Runtime | 12.1 min for 232 steps (including initial Triton KDA compile); ~33 s warm batched eval across 339 + 150 pairs |
| Software Stack | Linux, Python 3.11/3.12, PyTorch 2.6+, `transformers==4.57.6`, `peft==0.18.1`, `datasets==3.6.0`, `flash-linear-attention==0.4.2` (see [`requirements.txt`](requirements.txt)) |

The table above reflects the author's reference setup. For 24 GB consumer GPUs, free 15 GB Colab T4, or Apple Silicon Mac adaptation, see Section 8.

+++

## 5. Task Analysis

### Input and Output Walkthrough

```text
User:
Claim: 1 in 5 million in UK have abnormal PrP positivity.

Title: Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey.
Abstract:
[0] OBJECTIVE: To determine the prevalence of abnormal prion protein (PrP) in human appendixes in the United Kingdom.
...
[4] RESULTS: Of the 32,441 appendix samples, 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million), or about 1 in 2,000 people.

Assistant:
{"evidence_sentences": [4], "verdict": "CONTRADICT"}
```

Before fine-tuning, the base model is frequently misled by high lexical overlap on BM25 hard-negative abstracts (for example, predicting `SUPPORT` when a claim asserts an 18% wafer cost reduction from ruthenium interconnects while the abstract only measures line resistance and electromigration). Ordering `evidence_sentences` ahead of `verdict` trains the model to verify sentence support first and abstain with `NOT_ENOUGH_INFO` when direct evidence is absent.

### Directory Structure

```text
scientific-claim-verifier/
├── scientific-claim-verifier.ipynb      # English compiled notebook
├── scientific-claim-verifier-zh.ipynb   # Chinese compiled notebook
├── requirements.txt                     # Pinned Python dependencies
├── infer.py                             # Standalone 3-case verification demo CLI (eager attention)
├── data/
│   ├── build_dataset.py                 # Deterministic zero-leakage SciFact + BM25 hard-negative builder
│   ├── dataset_stats.json               # Split statistics, leakage audit & SHA-256 digests
│   ├── sample_train_10.jsonl            # 10 sample training rows
│   ├── val.jsonl                        # 127 disjoint validation pairs
│   ├── test_scifact_dev.jsonl           # 339 official SciFact Dev pairs
│   └── test_hard_neg_nei.jsonl          # 150 unseen-abstract BM25 hard-negative stress cases
├── train/
│   ├── train_config.yaml                # Hyperparameters and module configuration
│   ├── fused_moe_patch.py               # torch._grouped_mm FusedMoE & completion-only LM head patch
│   └── train_lora.py                    # Native BF16 LoRA trainer (eager attention)
├── eval/
│   ├── eval_scifact.py                  # Official SciFact rationalized F1 & NEI hallucination evaluator
│   └── plot_results.py                  # Chart plotting utility
└── results/                             # Archived Base and Fine-Tuned evaluation JSONs
```

+++

## 6. Step-by-Step Guide

### Step 1: Initialize Paths and Verify Dependencies

Install `flash-linear-attention==0.4.2` and `fla-core==0.4.2` with `--no-deps` so `transformers==4.57.6` remains pinned.

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "scientific-claim-verifier"
    if (cand / "train" / "train_lora.py").exists():
        NB_DIR = cand

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
WORK_DIR = NB_DIR / "work_run"
ADAPTER_DIR = WORK_DIR / "lora_r16_bf16" / "best_adapter"
RES_DIR = WORK_DIR / "results"
for d in (WORK_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
PYTHON_BIN = os.environ.get("LING_PYTHON", sys.executable)
EVAL_BATCH_SIZE = 16  # Set to 4 or 8 on 24GB GPUs

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def run_stream(cmd, desc=""):
    print(f"\n>>> [{desc}] {' '.join(map(str, cmd))}")
    proc = subprocess.Popen(
        list(map(str, cmd)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Step [{desc}] failed with exit code {rc}")


print(f"Recipe Dir : {NB_DIR}")
print(f"Model ID   : {MODEL_ID}")
```

```{code-cell} ipython3
# Uncomment on a fresh GPU environment to install pinned dependencies:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install base deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")

run_stream(
    [
        PYTHON_BIN,
        "-c",
        "import torch, transformers, peft; "
        "print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, "
        "'| PEFT:', peft.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')",
    ],
    "verify environment",
)
```

### Step 2: Verify Test SHA-256 Digests and Build Zero-Leakage Training Split

```{code-cell} ipython3
EXPECTED_SHA = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))["sha256"]

for fn in ("val.jsonl", "test_scifact_dev.jsonl", "test_hard_neg_nei.jsonl"):
    p = DATA_DIR / fn
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == EXPECTED_SHA[fn], f"SHA-256 mismatch on {fn}: {got}"
    print(f"[SHA OK] {fn:26s} {got[:16]}...")

TRAIN_FILE = DATA_DIR / "train.jsonl"
if not TRAIN_FILE.exists():
    run_stream(
        [
            PYTHON_BIN,
            DATA_DIR / "build_dataset.py",
            "--raw-dir", WORK_DIR / "raw_scifact",
            "--out-dir", DATA_DIR,
            "--seed", "42",
        ],
        "build deterministic zero-leakage SciFact dataset",
    )
```

### Step 3: Evaluate Base Model and Run Native BF16 LoRA Fine-Tuning

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "eval_scifact.py",
        "--model-id", MODEL_ID,
        "--dev-file", DATA_DIR / "test_scifact_dev.jsonl",
        "--hard-neg-file", DATA_DIR / "test_hard_neg_nei.jsonl",
        "--out-json", RES_DIR / "base_eval.json",
        "--preds-jsonl", RES_DIR / "base_preds.jsonl",
        "--batch-size", str(EVAL_BATCH_SIZE),
    ],
    "Base Ling-3.0-tiny SciFact Evaluation",
)

if not (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [
            PYTHON_BIN,
            TRAIN_DIR / "train_lora.py",
            "--model-id", MODEL_ID,
            "--train-file", TRAIN_FILE,
            "--val-file", DATA_DIR / "val.jsonl",
            "--out-dir", WORK_DIR / "lora_r16_bf16",
            "--rank", "16",
            "--alpha", "32",
            "--epochs", "4.0",
            "--lr", "1.5e-4",
            "--batch-size", "4",
            "--grad-accum", "4",
            "--eval-steps", "15",
            "--optim", "adamw_torch_fused",
            "--seed", "42",
        ],
        "Train Native BF16 LoRA",
    )
```

### Step 4: Evaluate Fine-Tuned Adapter and Run Single-Claim Demo

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "eval_scifact.py",
        "--model-id", MODEL_ID,
        "--adapter-dir", ADAPTER_DIR,
        "--dev-file", DATA_DIR / "test_scifact_dev.jsonl",
        "--hard-neg-file", DATA_DIR / "test_hard_neg_nei.jsonl",
        "--out-json", RES_DIR / "ft_eval.json",
        "--preds-jsonl", RES_DIR / "ft_preds.jsonl",
        "--batch-size", str(EVAL_BATCH_SIZE),
    ],
    "Fine-Tuned Ling-3.0-tiny SciFact Evaluation",
)

run_stream(
    [PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID, "--adapter-dir", ADAPTER_DIR],
    "3-Case Verification Demo",
)
```

+++

## 7. Typical Results

### Independent 60-Case Cloud Verification (30 Unseen SciFact/BM25 + 30 Cross-Domain Synthetic)

| Metric | Base `Ling-3.0-tiny` | Fine-Tuned LoRA | Net Gain |
| :--- | :---: | :---: | :---: |
| Strict JSON & Sentence-Bounds Validity (60 cases) | 91.7% | 100.0% | +8.3 pp |
| 3-Class Verdict Macro-F1 (all 60 cases) | 57.9% | 95.2% | +37.3 pp |
| Held-Out Unseen SciFact & BM25 Hard-Neg F1 (30 cases) | 52.8% | 89.8% | +37.0 pp |
| New Cross-Domain Synthetic Verdict Macro-F1 (30 cases) | 62.6% | 100.0% | +37.4 pp |
| Sentence-Level Rationalized F1 (60 cases) | 65.2% | 89.9% | +24.7 pp |
| NEI Spurious-Evidence Hallucination Rate (lower is better) | 80.0% | 4.0% | -76.0 pp |

### Full Official SciFact Dev (339 Pairs) & BM25 Hard-Negative Stress Set (150 Pairs)

| Metric | Base `Ling-3.0-tiny` | Fine-Tuned (`BF16 LoRA`) | Net Gain |
| :--- | :---: | :---: | :---: |
| Strict JSON Schema Validity (SciFact Dev, n=339) | 79.35% | 100.00% | +20.65 pp |
| SciFact Dev 3-Class Accuracy / Macro-F1 (n=339) | 52.80% / 45.83% | 79.35% / 77.66% | +26.55 / +31.83 pp |
| Official `abstract_label_only` / `abstract_rationalized` F1 | 62.07% / 48.66% | 78.46% / 63.95% | +16.39 / +15.29 pp |
| Unseen-Abstract Subset (n=123) Accuracy / Macro-F1 | 52.85% / 44.78% | 73.98% / 70.86% | +21.13 / +26.08 pp |
| BM25 Hard-Negative Stress Set (n=150) Rejection Accuracy | 22.67% | 86.67% | +64.00 pp |

```{code-cell} ipython3
summary = json.loads((NB_DIR / "results" / "eval_summary.json").read_text(encoding="utf-8"))
b_dev, f_dev = summary["base"]["scifact_dev_full"], summary["finetuned"]["scifact_dev_full"]
b_hn, f_hn = summary["base"]["hard_neg_nei_stress"], summary["finetuned"]["hard_neg_nei_stress"]
print(f"Archived SciFact Dev Macro-F1 : {b_dev['verdict_macro_f1']:.2f}% -> {f_dev['verdict_macro_f1']:.2f}%")
print(f"Archived BM25 Hard-Neg Reject : {b_hn['nei_rejection_accuracy']:.2f}% -> {f_hn['nei_rejection_accuracy']:.2f}%")
```

+++

## 8. Troubleshooting and Further Exploration

### Lightweight Hardware Adaptation

- Single 24 GB GPU (RTX 3090 / 4090 / A10 / L4) native BF16 training: Peak VRAM is 18.74 GB as-is; if memory headroom is tight, pass `--optim paged_adamw_8bit` or `--batch-size 2 --grad-accum 8` (keeping effective batch size 16) and set `EVAL_BATCH_SIZE = 4`.
- Single 15 GB Colab T4 or 16 GB Apple Silicon Mac inference: Load the base model in 4-bit NF4 (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")`) with `attn_implementation="eager"` on Colab T4 (~4.5 GB VRAM), or run `merge_and_unload()` on a GPU host and convert to 4-bit MLX for local Mac serving.

### Common Troubleshooting

- `ValueError: The following model_kwargs are not used by the model: ['token_type_ids']`: Pass `return_token_type_ids=False` when tokenizing inputs for `Ling-3.0-tiny` (handled automatically in `eval/eval_scifact.py` and `infer.py`).
- `ImportError: cannot import name 'BucketNotFoundError' from 'huggingface_hub.errors'`: Pin `datasets==3.6.0` alongside `transformers==4.57.6` per [`requirements.txt`](requirements.txt).
