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

- Paper2Data fine-tuning recipe for `inclusionAI/Ling-3.0-tiny`.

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

# Paper2Data: Traceable Scientific Table Extraction with Single-GPU BF16 LoRA for Ling-3.0-tiny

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

When compiling literature comparison tables, copying a single metric value into the wrong row or dataset column silently corrupts downstream analysis. `Paper2Data` fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.89B total parameters, 1.3B active per token) in low-latency direct mode (`enable_thinking=False`) to extract experimental evaluation results from English machine learning LaTeX tables with deterministic character-offset provenance:

1. **Programmatic candidate scanning (`paper2data/scanner.py`)**: Scans raw `table_code` to index numeric cells (`N001, N002, ...`) with exact 0-based `[start, end)` character spans, masking layout arguments (`\multicolumn`, `\multirow`, `\textcolor[RGB]{...}`, `\caption`, comments, subscripts) and model/dataset identifiers (`ResNet-50`, `CIFAR-100`, `ViT-B/16`, `GPT-3`).
2. **Semantic extraction (`Ling-3.0-tiny` + LoRA)**: Evaluates up to 4 candidates per request with prompt-only whitespace compaction and table-anchored context selection (`max_user_tokens=1500`, `max_len=2048`). Emits strict JSON `{"results": [{"model", "test_dataset", "metric", "evidence_id"}]}` only for experimental results, abstaining with `{"results": []}` on hyperparameters, model sizes, and dataset statistics.
3. **Deterministic source-span backfill (`paper2data/postprocess.py`)**: Never trusts model-generated numeric strings—slices unmodified `table_code[char_start:char_end]` by `evidence_id`, exports JSONL and CSV with table SHA-256 hashes, and routes invalid IDs, duplicate IDs, and missing fields into a human review queue (`*_review.jsonl`).

On MLTables (15 held-out test papers, 68 tables, 1,840 gold results), BF16 Surgical MoE LoRA fine-tuning (8.6 minutes for Epoch 1, 16.19 GB peak allocated VRAM on a single RTX 3090) raises strict full-record micro-F1 from **8.05%** (zero-shot) and **10.21%** (two-shot) to **14.46%** under fixed candidates (`+6.41 pp` over zero-shot, 95% paired paper bootstrap CI `[+1.92, +14.37]`; `+4.25 pp` over two-shot, CI `[+1.30, +9.75]`), and from **6.70%** to **12.88%** (`+6.17 pp` unrounded, CI `[+2.39, +12.31]`) under standalone auto-scanning with paper excerpts.

+++

## 2. Important Notes & Engineering Findings

- **Attention implementation.** Use `attn_implementation="eager"` for this recipe. With `transformers==4.57.6`, changing the suffix reduced the final prefix position’s maximum logit drift from 5.33 under `sdpa` to 0.203 under `eager`. Both modes showed nonzero drift. Its residual cause remains unverified.
- **Explicit Stop Tokens**: `generation_config.json` omits `eos_token_id`. Always pass `eos_token_id=[156895, 156892]` (`<|role_end|>`, `<|endoftext|>`) and `pad_token_id=156892` during `generate()` and `return_token_type_ids=False` to tokenizer calls.
- **Parameter Counting Nuance**: `FusedMoE` packs the 128 frozen routed experts into non-parameter buffers. Count full base parameters **before** calling `patch_ling3_fast_all(model)`: `10,825,728` LoRA params / `7,893,389,856` full base params = **0.137%** (strictly **0** routed experts and **0** router gates).
- **License Separation**: Upstream MLTables (`bflashcp3f/schema-to-json@66e610d9`) is **GPL-3.0**. This recipe distributes recipe code (MIT), a CC-BY-4.0 external table example, and sanitized aggregate metrics (`results/public_eval_summary.json`). Raw MLTables JSONs are downloaded locally at runtime rather than redistributed.
- **Scope & Prompt Overlap Disclosure**: Field scope (`model`, `test_dataset`, `metric`, `value_raw`) differs from Bai et al. (EMNLP 2024 Findings), so scores are **not directly comparable** to the original paper. `paper2data/prompts.py` uses `UNITER w/o Pretraining → UNITER` as a field-boundary illustration (`UNITER` appears in test paper `2210.00044`, absent from train/val). All arms scored `0.00%` on `2210.00044`, and excluding it leaves margins nearly identical (`C−A = +6.38 pp`, `C−B = +4.07 pp`, `C_autoscan−A_autoscan = +6.13 pp`). Because v2 followed a v1 evaluation pass on the same public test split, interpret results as a paper-isolated, iteratively developed public benchmark rather than a single-shot blind test.

+++

## 3. Model and Fine-Tuning Framework

- **Base Model**: [`inclusionAI/Ling-3.0-tiny`](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (`BailingMoeV3ForCausalLM`, hybrid KDA linear attention + 6 MLA layers, 128 routed experts + shared expert, 7.89B total / 1.3B active parameters).
- **Training Route (D1 Selection)**: We benchmarked 4-bit NF4 QLoRA against native BF16 Surgical MoE LoRA (`FusedMoE` via `torch._grouped_mm` + `FastLMHead` projecting only supervised tokens) on the same RTX 3090 (`r=8, alpha=16, max_len=2048`). NF4 QLoRA used less VRAM (`9.71 GB` vs. `16.01 GB`) but ran **~10× slower** in training (`7.20` vs. `0.73 s/step`) and **>18× slower** in `use_cache=False` inference (`>120 s` vs. `6.59 s`) due to unfused 4-bit expert loops. We selected **BF16 Surgical MoE LoRA**.
- **Adapter Configuration (`v2`)**: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting 234 attention, shared-expert, and layer-0 dense MLP modules (`468` LoRA tensors, `10,825,728` trainable params = **0.137%** of the full base model, `0` routed experts/gates). Completion-only cross-entropy loss, `lr=1e-4` cosine schedule over 4 epochs (`grad_accum=8`, `max_len=2048`, `seed=42`). Selected **Epoch 1** (`81` steps, `514.36 s`, `val_loss=0.06806`, `val_strict_F1=11.63%`, `val_relaxed_F1=16.86%`).
- **Frozen Adapter Asset (~43.4 MB)**: See [README.md](README.md) for the download link.
  - `adapter_model.safetensors`: SHA-256 `b34843df6a05520300aea7731112857b3413874f9c36e315772303c9ac4eb477`
  - `adapter_config.json`: SHA-256 `1349475b22cad053b2d8f9ddd403b194a6cb559ec4e23b32df71def3907edae7`

+++

## 4. Hardware and Software Requirements

| Item | Verified Environment |
| :--- | :--- |
| GPU | Single NVIDIA GeForce RTX 3090 (24 GB VRAM) |
| OS & Python | Ubuntu 22.04, Python 3.10 |
| PyTorch | `2.9.1+cu130` (`torch._grouped_mm=True`) |
| Key Packages | `transformers==4.57.6`, `peft==0.18.1`, `accelerate==1.10.1`, `bitsandbytes==0.49.2`, `scipy>=1.11.0`, `pytest>=7.4.0` |
| Linear Attention | `flash-linear-attention==0.4.2`, `fla-core==0.4.2` (installed with `--no-deps` to keep `transformers==4.57.6`) |
| Peak Training VRAM | `16.19 GB` allocated / `19.78 GB` reserved (`max_len=2048`, `attn_implementation="eager"`; `>=2560` OOMs on 24 GB) |

+++

## 5. Task Analysis

### Dataset Construction and Paper-Isolated Splits

The pinned MLTables commit (`66e610d937e4dfbd4c553410596c3ae8af556a90`) overlaps `train` and `dev` at the paper level. We merge `train` + `dev`, strip version suffixes, and freeze a strict paper-isolated split (`0` paper overlap, `0` table SHA-256 overlap):

| Split | Papers | Tables | Fixed Candidates (Requests) | Auto-Scan Candidates (Requests) | Gold Results | Auto-Scan Gold Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 8 | 44 | 1,205 (315) | 1,178 (308) | 581 | **100.00%** (581/581) |
| Val (`2211.05739`, `2211.05770`) | 2 | 10 | 378 (98) | 423 (108) | 155 | **100.00%** (155/155) |
| Test (official) | 15 | 68 | 2,185 (563) | 3,037 (776) | 1,840 | **100.00%** (1,840/1,840) |

Our standalone LaTeX scanner recovers all 17 test gold results missed by MLTables' built-in `table_numeric_cells` (`1,840/1,840` vs. `1,823/1,840`). The v2 SFT training set (`641` groups strictly from the 8 train papers) combines `315` fixed groups, `154` unique auto-scan groups, and `172` training-only synchronized entity-renamed copies across 26 tables.

### Directory Layout

```text
paper2data/
├── LICENSE                         # MIT License + third-party notices
├── requirements.txt                # Pinned Python dependencies
├── paper2data.md / paper2data-zh.md# Jupytext MyST Markdown sources (compiled to .ipynb)
├── paper2data/
│   ├── scanner.py                  # LaTeX numeric candidate scanner & evidence indexer
│   ├── data_prep.py                # Paper-isolated split, compaction, anchored context, train aug
│   ├── prompts.py                  # Frozen system/user prompts & JSON schema
│   ├── postprocess.py              # Exact char-span backfill, CSV/JSONL export, review queue
│   ├── evaluator.py                # Hungarian 1-to-1 strict/relaxed/evidence/field evaluator
│   └── fused_moe_patch.py          # FusedMoE + FastLMHead patches for Ling-3.0-tiny
├── scripts/
│   ├── d1_benchmark.py             # BF16 Surgical MoE LoRA vs NF4 QLoRA probe
│   ├── prepare_data.py             # v1 data prep baseline
│   ├── prepare_data_v2.py          # v2 multi-entry data prep with manifest & SHA-256 checks
│   ├── train.py                    # Completion-only SFT trainer saving every epoch
│   ├── select_best_val_ckpt.py     # Validation strict F1 checkpoint selector
│   ├── infer_eval.py               # Resumable evaluation runner (A/B/C/auto-scan)
│   ├── analyze_results.py          # Sanitized public summary + local audit separation
│   ├── verify_causal_and_latency.py# Causal mask, exact param, and matched bs=1 probes
│   └── run_table.py                # Standalone single-table CLI (zero context required)
├── tests/
│   ├── test_scanner.py             # 4 scanner unit tests
│   └── test_evaluator.py           # 5 evaluator/backfill unit tests
├── examples/
│   └── external_qlora_mmlu_ccby4.tex # Verbatim Table 2 from arXiv:2305.14314 (CC-BY-4.0)
└── results/
    ├── public_eval_summary.json    # Sanitized 5-arm test results, bootstrap CIs, per-paper stats
    ├── diagnostics_causal_params_latency.json
    ├── data_manifest.json          # Raw SHA-256 hashes & split paper lists
    ├── train_summary.json          # Sanitized v2 training curve (full-base param note included)
    ├── val_best_checkpoint.json    # Epoch 1–4 validation F1 selection record
    ├── adapter_sha256.txt          # Frozen LoRA adapter checksums
    └── external_demo/              # Verified D6 zero-context outputs (CSV/JSONL/review/traces)
```

+++

## 6. Step-by-Step Guide

### 6.1 Environment Setup and Unit Tests

```{code-cell} ipython3
import os
import subprocess
import sys
from pathlib import Path

RECIPE_DIR = Path.cwd()
if not (RECIPE_DIR / "paper2data").exists():
    for cand in (
        RECIPE_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "paper2data",
        RECIPE_DIR / "src" / "guide" / "finetuning" / "ling-3.0-tiny" / "paper2data",
    ):
        if (cand / "paper2data").exists():
            RECIPE_DIR = cand
            break

MODEL_DIR = os.environ.get("LING_MODEL_DIR", "/path/to/Ling-3.0-tiny")
WORK_DIR = RECIPE_DIR / "work_run"
WORK_DIR.mkdir(parents=True, exist_ok=True)
os.environ["PYTHONPATH"] = str(RECIPE_DIR)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# Uncomment on a fresh Linux + CUDA environment:
# subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(RECIPE_DIR / "requirements.txt")], check=True)
# subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], check=True)

# Run the 9 deterministic scanner + evaluator unit tests
subprocess.run([sys.executable, "-m", "pytest", str(RECIPE_DIR / "tests"), "-v"], cwd=RECIPE_DIR, check=True)
```

### 6.2 Download Pinned MLTables & Build Paper-Isolated Splits

```{code-cell} ipython3
import urllib.request

raw_dir = WORK_DIR / "mltables_raw"
raw_dir.mkdir(parents=True, exist_ok=True)
base_url = "https://raw.githubusercontent.com/bflashcp3f/schema-to-json/66e610d937e4dfbd4c553410596c3ae8af556a90/data/mltables"

for fn in ("train.json", "dev.json", "test.json"):
    dst = raw_dir / fn
    if not dst.exists():
        urllib.request.urlretrieve(f"{base_url}/{fn}", dst)

prep_dir = WORK_DIR / "prepared_v2"
subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "prepare_data_v2.py"),
        "--raw-dir", str(raw_dir),
        "--out-dir", str(prep_dir),
        "--model-dir", MODEL_DIR,
        "--max-user-tokens", "1500",
        "--group-size", "4",
        "--seed", "42",
    ],
    check=True,
)
```

### 6.3 Train BF16 Surgical MoE LoRA & Select Checkpoint on Validation

```{code-cell} ipython3
train_out = WORK_DIR / "model_c_v2_bf16_r16"
val_out = WORK_DIR / "v2_val_eval"

subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "train.py"),
        "--model-dir", MODEL_DIR,
        "--train-file", str(prep_dir / "sft_train_v2.jsonl"),
        "--val-file", str(prep_dir / "sft_val_fixed.jsonl"),
        "--out-dir", str(train_out),
        "--route", "bf16_lora",
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--lr", "1e-4",
        "--epochs", "4",
        "--grad-accum", "8",
        "--max-len", "2048",
        "--seed", "42",
    ],
    check=True,
)

for ep in (1, 2, 3, 4):
    subprocess.run(
        [
            sys.executable,
            str(RECIPE_DIR / "scripts" / "infer_eval.py"),
            "--arm-name", f"C_v2_ep{ep}_val",
            "--model-dir", MODEL_DIR,
            "--adapter", str(train_out / f"checkpoint-epoch{ep}"),
            "--requests-file", str(prep_dir / "val_fixed_requests.jsonl"),
            "--tables-file", str(prep_dir / "val_tables.json"),
            "--gold-file", str(prep_dir / "val_gold.json"),
            "--out-dir", str(val_out),
            "--route", "bf16_lora",
            "--batch-size", "4",
            "--max-new-tokens", "384",
        ],
        check=True,
    )

best_ckpt = subprocess.check_output(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "select_best_val_ckpt.py"),
        "--val-eval-dir", str(val_out),
        "--ckpt-root", str(train_out),
        "--out-file", str(val_out / "best_checkpoint.json"),
    ],
    text=True,
).strip()
print("Selected checkpoint:", best_ckpt)
```

### 6.4 Evaluate All Five Test Arms & Run Diagnostics

```{code-cell} ipython3
test_out = WORK_DIR / "v2_test_eval"
diag_out = WORK_DIR / "diagnostics_causal_params_latency.json"

eval_jobs = [
    ("A_base_zs", None, "test_fixed_requests.jsonl", False),
    ("B_base_fs", None, "test_fixed_requests.jsonl", True),
    ("C_lora_fixed", best_ckpt, "test_fixed_requests.jsonl", False),
    ("A_base_autoscan", None, "test_auto_scan_requests.jsonl", False),
    ("C_lora_autoscan", best_ckpt, "test_auto_scan_requests.jsonl", False),
]

for arm_name, adapter, req_fn, use_fs in eval_jobs:
    cmd = [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "infer_eval.py"),
        "--arm-name", arm_name,
        "--model-dir", MODEL_DIR,
        "--requests-file", str(prep_dir / req_fn),
        "--tables-file", str(prep_dir / "test_tables.json"),
        "--gold-file", str(prep_dir / "test_gold.json"),
        "--out-dir", str(test_out),
        "--route", "bf16_lora",
        "--batch-size", "4",
        "--max-new-tokens", "384",
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if use_fs:
        cmd.extend(["--few-shot-file", str(prep_dir / "few_shot_examples.json")])
    subprocess.run(cmd, check=True)

subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "analyze_results.py"),
        "--eval-dir", str(test_out),
        "--manifest-file", str(prep_dir / "data_manifest.json"),
        "--gold-file", str(prep_dir / "test_gold.json"),
        "--public-out-file", str(test_out / "public_eval_summary.json"),
        "--out-file", str(test_out / "local_audit_report.json"),
    ],
    check=True,
)

subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "verify_causal_and_latency.py"),
        "--model-dir", MODEL_DIR,
        "--adapter-dir", best_ckpt,
        "--requests-file", str(prep_dir / "test_fixed_requests.jsonl"),
        "--few-shot-file", str(prep_dir / "few_shot_examples.json"),
        "--out-file", str(diag_out),
    ],
    check=True,
)
```

### 6.5 Zero-Context External Table Demo (CC-BY-4.0)

```{code-cell} ipython3
adapter_dir = os.environ.get("PAPER2DATA_ADAPTER_DIR") or globals().get("best_ckpt")
if not adapter_dir:
    raise RuntimeError("Run setup and set PAPER2DATA_ADAPTER_DIR to your downloaded adapter folder, or finish checkpoint selection.")
demo_out = WORK_DIR / "external_demo"
subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "run_table.py"),
        "--tex-file", str(RECIPE_DIR / "examples" / "external_qlora_mmlu_ccby4.tex"),
        "--paper-id", "2305.14314",
        "--table-id", "2305.14314_table2_mmlu",
        "--model-dir", MODEL_DIR,
        "--adapter", str(adapter_dir),
        "--out-dir", str(demo_out),
    ],
    check=True,
)
print((demo_out / "2305.14314_table2_mmlu.csv").read_text(encoding="utf-8")[:1600])
```

+++

## 7. Typical Results

### 7.1 Five-Arm Test Benchmark (15 Held-Out Papers, 68 Tables, 1,840 Gold Results)

All arms use the same RTX 3090, BF16 base weights, `attn_implementation="eager"`, `enable_thinking=False`, greedy decoding (`max_new_tokens=384`), and explicit `eos_token_id=[156895, 156892]`.

| Arm | Entry | Strict Full F1 (P / R) | Relaxed Full F1 | Evidence-Grounded F1 | Paper-Macro Strict F1 | Loc F1 (Always-All) | Zero-Gold Tables w/ FP | Nonzero-Gold Loc FP | Strict JSON+ID Pass | 384-Tok Trunc | Wall Time (Target `bs=4`) | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A (Base Zero-Shot)** | Fixed (563 reqs) | 8.05% (7.49 / 8.70) | 8.45% | 8.00% | 11.51% | 88.45% (90.58%) | 17/17 (286) | 91 | 97.69% | 9 | 1,460.9 s | 17.51 GB |
| **B (Base Two-Shot)** | Fixed (563 reqs) | 10.21% (10.04 / 10.38) | 10.42% | 10.15% | 13.03% | 84.71% (90.58%) | 17/17 (234) | 83 | 87.57% | 4 | 3,086.2 s* | 18.85 GB |
| **C (LoRA · Fixed)** | Fixed (563 reqs) | **14.46%** (14.74 / 14.18) | **16.01%** | **14.40%** | **23.64%** | **94.27%** (90.58%) | **4/17** (51) | **18** | **99.64%** | **0** | **1,154.3 s** | **17.51 GB** |
| **A (Auto-Scan + Excerpt)** | Auto-scan (776 reqs) | 6.70% (5.47 / 8.64) | 6.91% | 6.66% | 9.74% | 73.97% (75.46%) | 17/17 (381) | 769 | 95.88% | 18 | 2,211.3 s | 17.51 GB |
| **C (Auto-Scan + Excerpt)** | Auto-scan (776 reqs) | **12.88%** (11.61 / 14.46) | **14.42%** | **12.83%** | **21.02%** | **83.45%** (75.46%) | **4/17** (47) | **521** | **99.36%** | **0** | **1,572.3 s** | **17.51 GB** |

*\*Batch size note*: Arm B has median input length `4,893` tokens (triggering the `>2,600`-token `bs=1` OOM guard), whereas A/C average `~1,804` tokens (`bs=4`; `A_base_autoscan` completed all `194` batches at `bs=4` with `0` fallbacks). In an independent **matched `bs=1` latency probe** (`20` test requests, `2` warmups excluded, `results/diagnostics_causal_params_latency.json`), mean latency is **4.34 s** for C (`15.41 GB`, `110.8` mean output tokens) vs. **6.15 s** for A (`15.41 GB`, `157.3` tokens) and **5.96 s** for B (`18.85 GB`, `143.3` tokens)—a **1.42× speedup over A** and **1.37× speedup over B** (`-3.44 GB` VRAM vs. B).

### 7.2 Paired Paper-Level Bootstrap & Sensitivity Analysis (10,000 Resamples, `Random(42)`)

| Comparison | Strict F1 Delta (pp) | 95% Paired Bootstrap CI | Relaxed F1 Delta (pp) | 95% Paired Bootstrap CI | Excl. `2210.00044` Strict Delta (14 papers) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C_fixed − A_fixed** | **+6.41** | [+1.92, +14.37] | **+7.55** | [+2.81, +14.97] | +6.38 [+1.79, +14.96] |
| **C_fixed − B_fixed** | **+4.25** | [+1.30, +9.75] | **+5.58** | [+2.41, +10.60] | +4.07 [+1.13, +9.60] |
| **C_autoscan − A_autoscan** | **+6.17** | [+2.39, +12.31] | **+7.51** | [+2.88, +13.66] | +6.13 [+2.27, +12.36] |

- **1-to-1 Aligned Field Accuracy (Relaxed, Conditioned on `loc_tp` / End-to-End Recall over 1,840 Golds)**:
  - `A_base_zs` (`loc_tp=1758`): `model` 60.07% / 57.39%, `test_dataset` 38.28% / 36.58%, `metric` 38.79% / 37.07%.
  - `C_lora_fixed` (`loc_tp=1702`): `model` **60.63%** / 56.09%, `test_dataset` **49.47%** / **45.76%**, `metric` **64.81%** / **59.95%**.
  - `C_lora_autoscan` (`loc_tp=1724`): `model` **61.89%** / 57.99%, `test_dataset` **45.94%** / **43.04%**, `metric` **69.20%** / **64.84%**.
- **Duplicate-Value Tradeoff**: C reduces localization FPs substantially (fixed `377 → 69`, auto-scan `1,150 → 568`) with a moderate recall tradeoff on duplicate-value cells (`380/396` for A vs. `333/396` for C_fixed, `331/396` for C_autoscan).
- **Per-Paper Distribution**: On fixed candidates, C beats A on **10/15** papers (4 ties, 1 loss) and beats B on **9/15** papers (4 ties, 2 losses), reaching `100.00%` on `2210.00627`, `42.20%` on `2210.00705` (`45.26%` auto-scan), `40.27%` on `2210.00543`, `39.29%` on `2210.00698`, and `36.72%` on `2210.00084`. Four papers (`2210.00044`, `2210.00193`, `2210.00910`, `2210.00912`) had zero strict F1 for C on fixed candidates. Missing context and entity naming may contribute. All 15 papers remain in the main evaluation.

### 7.3 External Zero-Context Table Audit (`arXiv:2305.14314` Table 2, CC-BY-4.0)

Running `scripts/run_table.py` with **no paper context excerpt** on `examples/external_qlora_mmlu_ccby4.tex` scanned 28 numeric candidates (`N001="5"` from `"5-shot"` + 27 MMLU scores `N002..N028`). Model C filtered out `N001` and extracted all 27 MMLU scores with **100% exact character-span verification** (including both duplicate `61.8` values at `[1178, 1182]` and `[1706, 1710]`, `results/external_demo/2305.14314_table2_mmlu.csv`). Honest manual inspection shows:
- Alpaca and FLAN v2 are fine-tuning datasets. The model placed them in the test dataset field even though MMLU is the test benchmark. The row quantization type (`BFloat16 / Float4 / NFloat4 + DQ`) was omitted.
- Under nested `\multicolumn` headers, several later cells drifted to `"LLaMA 7-65B"` or swapped the dataset label (e.g., `N005 = 50.6` labeled `Alpaca` instead of `FLAN v2`).
- The CSV contains 31 rows for 27 unique positions. Four duplicate IDs (N021–N024) are also flagged for review. Numeric coverage does not measure semantic accuracy.

+++

## 8. Troubleshooting, Further Exploration & AI Usage Strategy

### Common Issues

1. **`ValueError: ['token_type_ids'] not used by model`**: Always pass `return_token_type_ids=False` to tokenizer calls.
2. **Training `val_loss` collapses to `0.0001` and generation degrades**: Confirm `attn_implementation="eager"` is passed in `from_pretrained()`. Default `sdpa` leaks future tokens in the 6 MLA layers under `transformers==4.57.6`.
3. **Model keeps rambling after closing JSON `}`**: Pass `eos_token_id=[156895, 156892]` and `pad_token_id=156892` to `generate()`.
4. **OOM on 24 GB RTX 3090**: Keep `--max-len 2048` and `--max-user-tokens 1500`; `seq_len >= 2560` under `eager` attention exceeds 24 GB during backward.
5. **`transformers` upgraded to 5.x automatically**: Always install `flash-linear-attention==0.4.2` and `fla-core==0.4.2` with `--no-deps`.

### Further Exploration

- **Nested Multi-Level Header Parsing**: Flatten `\multicolumn` / `\multirow` spans into explicit row/column path annotations before prompting so the model distinguishes quantization types (`NF4 + DQ` vs. `FP4`) and sub-headers reliably.
- **Arm D (Direct Generation vs. Source-Span Backfill)**: Train a matched-budget ablation generating raw numeric values directly to quantify hallucination/precision differences vs. deterministic span slicing.
- **Multi-Seed Stability & Larger Paper Pool**: Expand beyond 8 training papers using permissively licensed arXiv LaTeX tables.

### AI Usage Strategy Report (Issue #11 Requirement)

We used coding and reasoning agents (Antigravity / Gemini & Claude, plus Codex for independent adversarial review) across three phases: (1) **Scaffolding & testing** — implementing the LaTeX scanner, Hungarian 1-to-1 bipartite evaluator, and completion-only BF16 LoRA trainer, verified by 9 deterministic unit tests and SHA-256 dataset manifests; (2) **Debugging & root-cause diagnosis** — investigating an anomalous `val_loss=0.0002` exposed `Ling-3.0-tiny`'s `sdpa`/MLA causal-mask interaction (`attn_implementation="eager"`) and missing `eos_token_id`, both verified by controlled GPU probes; (3) **Adversarial self-audit** — an independent review caught FusedMoE buffer-excluded parameter denominators (`1.13% → 0.137%`), `bs=4` vs. `bs=1` latency confounding, missing always-predict-all localization baselines, and the `UNITER` prompt-example overlap, all of which were corrected and empirically re-verified before packaging.

Full sanitized benchmark JSONs live in [`results/public_eval_summary.json`](results/public_eval_summary.json) and [`results/diagnostics_causal_params_latency.json`](results/diagnostics_causal_params_latency.json).
