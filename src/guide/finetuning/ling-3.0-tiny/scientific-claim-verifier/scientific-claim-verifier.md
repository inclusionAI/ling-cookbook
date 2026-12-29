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

- Thanks to [@yaodong-shen](https://github.com/yaodong-shen) for contributing this fine-tuning recipe.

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

# Scientific Claim Verifier: Single-GPU Native BF16 Surgical MoE LoRA Fine-Tuning for Ling-3.0-tiny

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

In scientific literature assistants, Deep Research pipelines, and academic RAG gateways, general-purpose LLMs frequently hallucinate verdicts or fabricate citation indices when a retrieved abstract does not actually entail or refute a claim. Operating in low-latency direct mode (`enable_thinking=False`), this recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) with single-GPU native **BF16 Surgical MoE LoRA** into a strict, evidence-grounded **Scientific Claim Verifier**:

- **Evidence-First Structured JSON**: Given a scientific claim and a numbered peer-reviewed abstract, the model first selects the minimal 0-based evidence sentence indices (up to 3, sorted ascending) and then commits to the verdict: `{"evidence_sentences": [...], "verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO"}`.
- **Anti-Hallucination Abstention**: When an abstract lacks sufficient evidence—or when retrieval returns a topically similar distractor—the model cleanly outputs `{"evidence_sentences": [], "verdict": "NOT_ENOUGH_INFO"}` without fabricating sentence citations.
- **High-Throughput Serving**: Each completion averages only ~17.8 tokens; warm batched inference (`bs=16`) runs at **69.2 ms/claim** mean (**128.1 ms** P95) on a single NVIDIA H100.

Evaluated end-to-end on the peer-reviewed **AllenAI SciFact benchmark (Wadden et al., EMNLP 2020)** with strict zero-leakage decontamination, 4 epochs (232 steps) of native BF16 LoRA fine-tuning complete in **12.1 minutes** at **18.74 GB peak training VRAM** (reproducible on a single 24GB GPU):
- **Strict JSON Schema Validity (SciFact Dev, n=339)**: `79.35%` → **`100.00%`** (`+20.65%`).
- **Official SciFact Dev (339 oracle pairs / 300 claims)**: 3-class accuracy `52.80%` → **`79.35%`** (`+26.55%`), Macro-F1 `45.83%` → **`77.66%`** (`+31.83%`), official `abstract_label_only` F1 `62.07%` → **`78.46%`** (`+16.39%`), strict `abstract_rationalized` F1 (≤3 superset match) `48.66%` → **`63.95%`** (`+15.29%`), `sentence_selection` F1 `33.98%` → **`47.16%`** (`+13.18%`), and NEI hallucination rate `93.08%` → **`26.15%`** (**-66.93 percentage points**).
- **Unseen-Abstract Subset (n=123, zero abstract overlap with train/val)**: 3-class accuracy `52.85%` → **`73.98%`** (`+21.13%`), Macro-F1 `44.78%` → **`70.86%`** (`+26.08%`), `abstract_rationalized` F1 `50.00%` → **`59.26%`** (`+9.26%`).
- **BM25 Hard-Negative Distractor NEI Stress Test (n=150, 100% unseen abstracts)**: Rejection accuracy `22.67%` → **`86.67%`** (`+64.00%`), cutting hallucination rate from `77.33%` down to **`13.33%`**.

![Ling-3.0-tiny Scientific Claim Verification Evaluation Before and After BF16 LoRA](../../../../resources/assets/scientific-claim-verifier/evaluation-before-after.png)

+++

## 2. Important Notes

- **Domain Coverage**: Official AllenAI SciFact consists of English biomedical abstracts (5,183 PubMed papers). To adapt this verifier to Chinese research papers, financial filings, or legal contracts, mix 300–500 domain-specific examples using the same Evidence-First JSON schema.
- **Zero-Leakage Decontamination Finding**: During automated leakage auditing, `data/build_dataset.py` detected 2 exact normalized claim-text overlaps between raw SciFact `claims_train.jsonl` and `claims_dev.jsonl` (raw train claim IDs `871` and `1291`). Both are automatically excluded prior to train/val splitting and logged in `data/dataset_stats.json`.
- **Cold JIT vs. Warm Inference Latency**: `Ling-3.0-tiny`'s 18 KDA linear-attention layers use Triton kernels (`flash-linear-attention`). The very first forward pass triggers a one-time ~180s Triton JIT compilation; once warm, full `bs=16` evaluation across all 339 SciFact Dev pairs finishes in **23.72 seconds** (`69.2 ms/claim` mean, `128.1 ms` P95), and mean completion length drops from `23.1` to `17.8` tokens as markdown wrappers and extra chatter disappear.
- **Production Safety**: In clinical or peer-review workflows, treat predicted `evidence_sentences` as auditable click-to-highlight provenance for human or rule-based confirmation rather than autonomous adjudication.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` has 7.9B total parameters (1.3B active per token), combining 1 dense MLP layer, 23 MoE layers (128 routed experts with Top-8 routing + 1 shared expert), 18 KDA linear-attention layers, and 6 MLA layers. This recipe uses `Transformers + PEFT` in native BF16 paired with [`train/fused_moe_patch.py`](train/fused_moe_patch.py):

| Engineering Bottleneck | Root Cause | Optimization in This Recipe | Measured Result (H100) |
| :--- | :--- | :--- | :--- |
| Slow eager MoE forward | Python loop over 128 experts triggers 2,944 GPU→CPU syncs per training forward | Pack all 23 frozen MoE layers into contiguous 3D BF16 buffers via PyTorch native `torch._grouped_mm` (0 extra VRAM) | Stable ~1.8 s/step; 232 steps finish in 12.1 min |
| Large-vocab `lm_head` VRAM spike | 157,184-token logits across full sequences consume multi-GB VRAM | Project last token only during decoding and supervised completion tokens only (`labels != -100`, avg 18 tok) during training | Native BF16 + `adamw_torch_fused` peaks at **18.74 GB** (fits 24GB GPUs without 4-bit quantization) |
| Sparse routing instability on small SFT sets | Adapting 128 routed experts and router gates disrupts routing balance | **Surgical MoE LoRA** (`r=16, alpha=32`, 10.83M params / 1.13%) targeting strictly 234 attention & shared-expert modules (0 routed experts, 0 gates) | Smooth convergence to `val_loss=0.0324` (best at step 195) |

Public model and dataset assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| Fine-tuned LoRA adapter & training set | [GitHub Release (`yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora` v1.0.0)](https://github.com/yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora/releases/tag/v1.0.0) (42 MB `adapter_model.safetensors`, `adapter_config.json`, and 926-row `train.jsonl`; deterministically reproducible via `data/build_dataset.py`) |
| Bundled val & test splits | [`data/val.jsonl`](data/val.jsonl) (127 disjoint val pairs), [`data/test_scifact_dev.jsonl`](data/test_scifact_dev.jsonl) (339 official SciFact Dev pairs), [`data/test_hard_neg_nei.jsonl`](data/test_hard_neg_nei.jsonl) (150 unseen-doc BM25 hard negatives), [`data/dataset_stats.json`](data/dataset_stats.json) (zero-leakage proof & SHA-256) |
| Official benchmark source | AllenAI SciFact (Wadden et al., EMNLP 2020, `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`) |

+++

## 4. Hardware and Software Requirements

| Item | Configuration and Measurements |
| :--- | :--- |
| Reference GPU | Single NVIDIA H100 80GB HBM3 (CUDA 13.0) |
| VRAM footprint | Native BF16 LoRA training peak: **18.74 GB** (`bs=4, grad_accum=4`, `adamw_torch_fused`); inference static weights ~15 GB, `bs=16` eval peak 24.94 GB (use `bs=4` for 22–24GB GPUs) |
| Wall-clock time | 232 steps full training: **12.1 min** (726.6s, incl. one-time Triton JIT); warm 339+150 evaluation: **~33s** |
| Software stack | Linux, Python 3.12, PyTorch 2.14+ (CUDA 13.0 with `torch._grouped_mm`), `transformers==4.57.6`, `peft==0.18.1`, `accelerate==1.10.1`, `datasets==3.6.0`, `flash-linear-attention==0.4.2` |

+++

## 5. Task Analysis

### Zero-Leakage Dataset Construction

[`data/build_dataset.py`](data/build_dataset.py) downloads the official AllenAI SciFact tarball directly and builds four strictly audited splits:
1. **Untouched Official Dev + Decontamination**: Keeps all 339 official `claims_dev.jsonl` oracle pairs as `test_scifact_dev.jsonl` and removes the 2 exact claim-text duplicates (`id=871`, `1291`) from raw `claims_train.jsonl`.
2. **Connected-Component Train/Val Split**: Partitions `(claim_id, doc_id)` bipartite connected components (88% / 12%) so `train.jsonl` and `val.jsonl` share **zero claims and zero abstracts**.
3. **Disjoint-Pool BM25 Hard Negatives**: Splits unused corpus abstracts into three disjoint pools (60% / 15% / 25%) and retrieves top-1 lexical distractors via pure-Python BM25 for train (120), val (16), and `test_hard_neg_nei.jsonl` (150).
4. **Unseen-Abstract Tracking**: Marks the 123 Dev pairs whose abstracts never appeared in train/val (`is_unseen_doc=True`) to verify genuine out-of-document generalization.

### Input and Output Behavior

```text
User:
Claim: 1 in 5 million in UK have abnormal PrP positivity.

Title: Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey.
Abstract:
[0] OBJECTIVE: To determine the prevalence of abnormal prion protein (PrP) in human appendixes in the United Kingdom.
...
[4] RESULTS: Of the 32,441 appendix samples, 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million), or about 1 in 2,000 people.

Assistant (Fine-Tuned Ling-3.0-tiny, enable_thinking=False):
{"evidence_sentences": [4], "verdict": "CONTRADICT"}
```

+++

## 6. Step-by-Step Guide

### 6.1 Initialize Paths and Verify Dependencies

`Ling-3.0-tiny` remote modeling code requires `transformers==4.57.6`. Install `flash-linear-attention==0.4.2` and `fla-core==0.4.2` with `--no-deps` so `transformers` is not upgraded to `5.x`.

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "scientific-claim-verifier"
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
EVAL_BATCH_SIZE = 16  # Use 4 or 8 on 24GB GPUs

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
print(f"Work Dir   : {WORK_DIR}")
print(f"Model ID   : {MODEL_ID}")
```

```{code-cell} ipython3
# Uncomment on a fresh environment to install pinned dependencies:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install base deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")

run_stream(
    [
        PYTHON_BIN,
        "-c",
        "import torch, transformers, peft, fla; "
        "print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, "
        "'| PEFT:', peft.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')",
    ],
    "verify environment",
)
```

+++

### 6.2 Verify or Deterministically Rebuild SciFact Splits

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
print(f"[Train ] Ready: {TRAIN_FILE} (sha256={hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()[:16]}...)")
```

+++

### 6.3 Evaluate Base `Ling-3.0-tiny`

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
```

+++

### 6.4 Run Native BF16 Surgical MoE LoRA Fine-Tuning

```{code-cell} ipython3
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
        "Train Native BF16 Surgical MoE LoRA",
    )
else:
    print(f"[Train] Reusing existing adapter: {ADAPTER_DIR}")
```

+++

### 6.5 Evaluate Merged Fine-Tuned Model and Run Inference Demo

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
    "Interactive 3-Case Inference Smoke Test",
)
```

+++

## 7. Benchmark Results

All numbers below are archived directly from real H100 evaluation runs in [`results/eval_summary.json`](results/eval_summary.json):

| Metric | Base `Ling-3.0-tiny` | Surgical MoE LoRA (BF16) | Net Gain |
| :--- | :---: | :---: | :---: |
| Strict JSON Schema Validity (SciFact Dev, n=339) | 79.35% | **100.00%** | **+20.65%** |
| SciFact Dev 3-Class Verdict Accuracy (n=339) | 52.80% | **79.35%** | **+26.55%** |
| SciFact Dev 3-Class Macro-F1 (n=339) | 45.83% | **77.66%** | **+31.83%** |
| Official `abstract_label_only` F1 | 62.07% | **78.46%** | **+16.39%** |
| Official `abstract_rationalized` F1 (≤3 superset) | 48.66% | **63.95%** | **+15.29%** |
| Official `sentence_selection` F1 | 33.98% | **47.16%** | **+13.18%** |
| Oracle Dev NEI Hallucination Rate (↓ better) | 93.08% | **26.15%** | **-66.93%** |
| Unseen-Abstract Subset (n=123): Accuracy / Macro-F1 | 52.85% / 44.78% | **73.98% / 70.86%** | **+21.13% / +26.08%** |
| Unseen-Abstract Subset (n=123): `abstract_rationalized` / Sentence F1 | 50.00% / 32.47% | **59.26% / 43.05%** | **+9.26% / +10.58%** |
| BM25 Hard-Negative Distractor NEI Rejection Acc (n=150) | 22.67% | **86.67%** | **+64.00%** |
| Mean Generation Length (tokens/claim) | 23.1 | **17.8** | **-22.9%** |

```{code-cell} ipython3
summary = json.loads((NB_DIR / "results" / "eval_summary.json").read_text(encoding="utf-8"))
b_dev, f_dev = summary["base"]["scifact_dev_full"], summary["finetuned"]["scifact_dev_full"]
b_un, f_un = summary["base"]["scifact_dev_unseen_docs"], summary["finetuned"]["scifact_dev_unseen_docs"]
b_hn, f_hn = summary["base"]["hard_neg_nei_stress"], summary["finetuned"]["hard_neg_nei_stress"]

rows = [
    ("Strict JSON Schema Valid (Dev 339)", b_dev["schema_valid_rate"], f_dev["schema_valid_rate"]),
    ("SciFact Dev 3-Class Accuracy", b_dev["verdict_accuracy"], f_dev["verdict_accuracy"]),
    ("SciFact Dev 3-Class Macro-F1", b_dev["verdict_macro_f1"], f_dev["verdict_macro_f1"]),
    ("Official Abstract Label-Only F1", b_dev["abstract_label_only"]["f1"], f_dev["abstract_label_only"]["f1"]),
    ("Official Abstract Rationalized F1", b_dev["abstract_rationalized"]["f1"], f_dev["abstract_rationalized"]["f1"]),
    ("Official Sentence Selection F1", b_dev["sentence_selection"]["f1"], f_dev["sentence_selection"]["f1"]),
    ("Unseen-Doc Abstract Rationalized F1", b_un["abstract_rationalized"]["f1"], f_un["abstract_rationalized"]["f1"]),
    ("Hard-Neg NEI Rejection Acc (150)", b_hn["nei_rejection_accuracy"], f_hn["nei_rejection_accuracy"]),
]

print("=" * 74)
print(f"{'Metric':<42} {'Base':>9} {'LoRA':>10} {'Delta':>10}")
print("-" * 74)
for name, b, f in rows:
    print(f"{name:<42} {b:>8.2f}% {f:>9.2f}% {f - b:>+9.2f}%")
print("=" * 74)
```

+++

## 8. Troubleshooting, Lightweight Hardware & AI Usage Report

### Lightweight Hardware Alternatives
- **Single 24GB GPU (RTX 3090/4090, A10, L4)**: Native BF16 LoRA training peaks at **18.74 GB** and runs directly; if VRAM is tight, switch `--optim paged_adamw_8bit` or `--batch-size 2 --grad-accum 8`, and run evaluation with `--batch-size 4`.
- **16GB GPU / Apple Silicon Mac**: Merge the LoRA adapter via `merge_and_unload()` and convert to 4-bit MLX or GGUF for fast local inference.

### Common Reproduction Pitfalls
- `ValueError: The following model_kwargs are not used by the model: ['token_type_ids']`: Pass `return_token_type_ids=False` during tokenization (already handled in `eval/eval_scifact.py` and `infer.py`).
- `ImportError: cannot import name 'BucketNotFoundError' from 'huggingface_hub.errors'`: Pin `datasets==3.6.0` alongside `transformers==4.57.6` as listed in `requirements.txt`.

### AI Usage Strategy Report
An AI coding assistant was used to scaffold the dataset decontamination pipeline, official-protocol SciFact scorer, and bilingual notebook drafts. Every engineering and scientific decision was verified empirically on real H100 runs: automated zero-leakage assertions caught 2 exact claim-text overlaps between raw SciFact train and dev (`871`, `1291`); dependency pinning resolved `transformers 5.x` / `fla` / `datasets 5.2` incompatibilities and `token_type_ids` generation errors; and we intentionally rejected synthetic LLM-generated free-text rationales in favor of compact Evidence-First sentence-index JSON so all supervision remains 100% grounded in peer-reviewed human annotations.
