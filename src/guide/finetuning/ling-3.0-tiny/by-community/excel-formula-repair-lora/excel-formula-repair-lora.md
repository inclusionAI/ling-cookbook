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

- Thanks to [@zhiguang127](https://github.com/zhiguang127) for contributing this fine-tuning recipe.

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

# Context-Aware Excel Formula Repair: Native BF16 Surgical MoE LoRA for Ling-3.0-tiny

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

## 1. What This Recipe Does

Spreadsheet formula bugs fall into two distinct classes: **explicit runtime errors** (`#DIV/0!`, `#N/A`, `#NAME?`, `#VALUE!`, `#REF!`) and **silent logic errors**—formulas that evaluate cleanly without raising an error (and may even coincide with the gold value on the current sheet) yet produce wrong answers once table values change. Out of the box, small models exhibit severe **copy-anchoring** on `#N/A` lookups, over-rewrite local `#VALUE!` bugs, and frequently break already-valid complex formulas.

This recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.9B total / 1.3B active parameters) in low-latency `enable_thinking=False` mode via **native BF16 Surgical MoE LoRA** paired with an isolated Node.js + HyperFormula verification sandbox. Given an A1-coordinate typed Markdown table, user intent, target cell, and current formula, the model outputs a direct cell-ready formula (`=...`) in ~`0.40s/case`:

- **Explicit Runtime Errors (FoRepBench 568, dual-engine verified panel)**: Strict Execution Accuracy rises from `50.7%` (Base) to **`69.9%`** (+19.2 pp), Lenient Accuracy from `59.9%` to **`76.1%`** (+16.2 pp), and Exact Match from `25.2%` to **`47.9%`**. Adding a single-turn sandbox feedback retry on the ~7.6% still-failing cases boosts performance to **`72.4%` strict / `78.5%` lenient** and **`97.9%` Execution Success Rate** (`73.2%` on the full 618-case paper denominator).
- **Silent Logic Errors (Silent Blind 120, 3 counterfactual tables per case)**: Multi-Test Execution Accuracy jumps from `40.0%` (with `-21.7%` original-table inflation) to **`95.8%`** (+55.8 pp, **`0.0%`** inflation).
- **External Forum OOD Preservation & Non-Forgetting (SpreadsheetBench v1, 3-table multi-test)**: On 188 already-correct external forum formulas, preservation jumps from `51.6%` to **`84.0%`** (+32.4 pp fixed denominator); on 188 from-scratch generation cases (`regenerate` mode, never trained), accuracy rises from `16.0%` to **`18.1%`** (ESR `81.9% → 90.3%`), confirming zero catastrophic forgetting.

![Ling-3.0-tiny Excel Formula Repair Evaluation Comparison](assets/evaluation-before-after.png)

+++

## 2. Notes & Limitations

- **Task Scope & Honest OOD Boundary**: This recipe targets single-cell formula repair on bounded tables (with formula-referenced focus-row slicing). On complex multi-sheet, 100–270 character external forum rewrites (`SpreadsheetBench v1 Repair`, 53 cases), 1.3B active `no-think` repair reaches `17.0%` fixed multi-test accuracy (`21.4%` on `verified_400`) due to capacity limits and conservative copy bias; such multi-step rewrites should be routed to `enable_thinking=True` or larger models.
- **Linux-First Isolated Sandbox**: [`sandbox.py`](sandbox.py) and [`hf_worker.cjs`](hf_worker.cjs) run best on **Linux with Node.js 22.13+** (also compatible with Node.js 20+ via automatic `--experimental-permission` fallback). Each worker runs under Node's read-only FS permission model with network sockets/`fetch` monkey-patched out, a `192 MiB` JS heap cap, 8s wall-clock timeout, and static guards blocking external workbook links, `WEBSERVICE`/`INDIRECT`, and volatile functions (`RAND`/`NOW`/`TODAY`).
- **Always Set `attn_implementation="eager"`**: `Ling-3.0-tiny` combines KDA linear attention and MLA. All training and inference scripts default to `attn_implementation="eager"` and omit `token_type_ids` to prevent unpadded single-item or cross-GPU output drift.
- **Licensing & Clean Redistribution**:
  - Recipe code in this directory is MIT-licensed and contains **no third-party raw dataset files**; FoRepBench is fetched directly from Microsoft's pinned commit with SHA-256 verification via [`evaluate.py`](evaluate.py).
  - The sandbox engine [`HyperFormula 3.5.0`](https://handsontable.com/docs/hyperformula/guide/licensing.html) is licensed under **GPLv3**; only `package.json` is stored here (no vendored `node_modules`). Verify HyperFormula licensing terms before commercial distribution.

+++

## 3. Model & Fine-Tuning Setup

- **Base Model**: [`inclusionAI/Ling-3.0-tiny`](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (`bailing_hybrid`, 7.90B total / 1.3B active, 3:1 KDA linear attention + MLA + 128 routed MoE experts).
- **Surgical MoE BF16 LoRA**: Freezes all 128 sparse routed experts and routers, targeting exactly **198 always-active Linear layers** (KDA/MLA attention projections + dense/shared MLP projections, asserting `0` matched `mlp.experts.*` modules) with `r=16, alpha=32, dropout=0.05` — **`9,346,560` trainable parameters (`0.1183%`)**, 35.7 MiB adapter size.
- **Completion-Only Loss Masking**: Aligns strictly with the `enable_thinking=False` chat template, masking all prompt tokens to `-100` so cross-entropy applies solely to the repaired formula and `<|role_end|>`.
- **Zero-Leakage Bilingual SFT Dataset (1,800 train / 180 valid)**: Full data synthesis, 4-engine Excel/LibreOffice cross-audit, and v1–v4 ablations live in the companion research repository [`zhiguang127/ling-formula-repair`](https://github.com/zhiguang127/ling-formula-repair). Every split enforces 1-table-1-question uniqueness with 0 table-hash overlap against all test panels (50% 3-teacher explicit error/no-error synthesis + 50% 3-table counterfactual-verified silent logic errors, ~17.5% Chinese bilingual coverage).

| Asset | Link & Description |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| Published LoRA V3 Adapter (35.7 MiB) | [GitHub Release `v1.0-ling3-tiny-lora-v3`](https://github.com/zhiguang127/ling-formula-repair/releases/tag/v1.0-ling3-tiny-lora-v3) (with `SHA256SUMS.txt`) |
| Full Research & Data Pipeline Repo | [zhiguang127/ling-formula-repair](https://github.com/zhiguang127/ling-formula-repair) (4-engine audit, silent benchmark builder, v1–v4 reports) |
| Minimal Recipe Scripts | [`sandbox.py`](sandbox.py), [`prompts.py`](prompts.py), [`train_lora.py`](train_lora.py), [`infer.py`](infer.py), [`evaluate.py`](evaluate.py) |

+++

## 4. Hardware & Software Requirements

| Component | Recommended Configuration |
| :--- | :--- |
| Training GPU | 2× NVIDIA A100 40GB DDP (1,800 cases × 3 epochs / 339 steps in ~**53 min**); single ≥ 24 GB GPU (RTX 4090 / A10 / A100 with `--grad-accum 4`) reproduces BF16 training cleanly |
| Inference GPU | Any ≥ 24 GB NVIDIA GPU (BF16 weights ~16 GB; greedy inference ~`0.40s/case`) |
| Sandbox Runtime | **Linux (Ubuntu 22.04+ recommended)**, Python 3.10+, **Node.js 22.13+** (Node.js 20+ supported); CPU-only runs all unit tests, dry-run checks, and evaluation scoring |
| Dependencies | See [`requirements.txt`](requirements.txt) and [`package.json`](package.json) (`hyperformula@3.5.0`) |

+++

## 5. Task Analysis

### Leak-Free A1-Coordinate Serialization & Multi-Test Trap

Plain Markdown drops Excel coordinates and conflates numeric `10` with string `"10"`. [`prompts.py`](prompts.py) emits explicit `A/B/C` columns, `1/2/3` row numbers, and `[text]` markers for ambiguous text cells while strictly excluding reference formulas and internal silent-error labels:

```text
Table:
Sheet: Sheet1
| Row | A | B | C | D |
|---:|---|---|---|---|
| 1 | Player | Team | Events | Points |
| 2 | Alice | Red | 23 | 99000 |
| 3 | Bob | Blue | 19 | 85000 |
| 4 | Carol | Red | 21 | 72000 |
| 5 | Dan | Blue | 18 | 64000 |

User request: What is the highest points among players who played 23 events?

Target cell: Z100

Current formula: =MIN(FILTER(D2:D5, C2:C5=23))

Observed Excel error: None (runs without an Excel error, check logic against the user request)

Corrected Excel formula:
```

**Why 3-Table Multi-Test Matters**: On the original sheet only Alice has `Events=23`, so buggy `=MIN(...)` and gold `=MAX(...)` both return **`99000`**. Only when counterfactual variants set Bob's `Events` to `23` (`Points=108000` / `91000`) does the bug diverge (`99000 / 91000` vs `108000 / 99000`).

### Minimal Directory Layout

```text
excel-formula-repair-lora/
├── excel-formula-repair-lora-zh.ipynb   # Compiled Chinese notebook
├── excel-formula-repair-lora.ipynb      # Compiled English notebook
├── requirements.txt                     # Python dependencies
├── package.json                         # HyperFormula 3.5.0 sandbox dependency
├── configs/lora_bf16.json               # BF16 LoRA V3 training & inference config
├── data/verified_forep_ids.json         # 568 verified IDs + pinned SHA-256 (no upstream text)
├── sandbox.py                           # Linux-first isolated Node.js + HyperFormula pool
├── hf_worker.cjs                        # Network-disabled read-only HyperFormula worker
├── excel_functions.json                 # Excel worksheet function registry snapshot
├── prompts.py                           # Typed grid serializer, leak-free prompts & extraction
├── train_lora.py                        # BF16 Surgical MoE LoRA trainer (eager attention)
├── infer.py                             # 6-case demo, Base vs SFT compare & sandbox retry
├── evaluate.py                          # SHA-256 FoRepBench fetcher & strict/lenient/multi scorer
├── tests/test_recipe.py                 # Fast CPU unit tests (isolation, anti-leakage, multi-test)
├── results/eval_summary.json            # Frozen 4-panel evaluation summary JSON
└── assets/                              # Bilingual evaluation comparison charts
```

+++

## 6. Step-by-Step Reproduction

Run the commands below inside the recipe directory on Linux.

### Step 1: Install Sandbox Dependencies & Run Zero-GPU Self-Check (~10s)

```{code-cell} ipython3
%%bash
# Install sandbox & CPU test dependencies (Linux with Node.js 22.13+ recommended)
# npm install --ignore-scripts --no-audit --no-fund
# pip install -q openpyxl==3.1.5 pytest

python3 -m pytest tests/test_recipe.py -v
python3 infer.py --dry-run
```

### Step 2: Download Published LoRA V3 Adapter & Run Live Base vs SFT Demo on GPU

```{code-cell} ipython3
%%bash
# Optional on a fresh Linux GPU machine (e.g., A100 / RTX 4090 / A10):
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Download published LoRA V3 adapter from GitHub Release and verify SHA-256
# curl -fL -o ling3-tiny-formula-repair-lora-v3.tar.gz \
#   https://github.com/zhiguang127/ling-formula-repair/releases/download/v1.0-ling3-tiny-lora-v3/ling3-tiny-formula-repair-lora-v3.tar.gz
# echo "85c0d060e7e56ecfca055d76761430436a4dfc7a739cdf2171b8e5ff82a28c1e  ling3-tiny-formula-repair-lora-v3.tar.gz" | sha256sum -c -
# mkdir -p ./published_adapter
# tar -xzf ling3-tiny-formula-repair-lora-v3.tar.gz -C ./published_adapter

# Live side-by-side comparison (Base vs SFT V3 + sandbox feedback + batch_size=1 parity check)
# python3 infer.py --adapter ./published_adapter --compare-base --verified-feedback --check-batch-consistency
```

### Step 3: Reproduce Full FoRepBench 568 Sandbox Evaluation

```{code-cell} ipython3
%%bash
# 1) Deterministically fetch and SHA-256 verify FoRepBench 568
# python3 evaluate.py --download-forep ./work/forep_568.jsonl

# 2) Run BF16 eager inference (Pass-1 or with --verified-feedback sandbox retry)
# python3 infer.py --adapter ./published_adapter --cases ./work/forep_568.jsonl \
#   --batch-size 8 --verified-feedback --out ./work/v3_feedback_568.jsonl

# 3) Score predictions inside the isolated HyperFormula sandbox
# python3 evaluate.py --cases ./work/forep_568.jsonl \
#   --predictions ./work/v3_feedback_568.jsonl --out ./work/v3_feedback_568.scores.json
```

### Step 4 (Optional): Reproduce BF16 Surgical MoE LoRA Training

After building the zero-leakage SFT dataset (`sft_train_messages_v3.jsonl` / `sft_valid_messages_v3.jsonl`) via [`zhiguang127/ling-formula-repair`](https://github.com/zhiguang127/ling-formula-repair):

```{code-cell} ipython3
%%bash
# Single GPU (adjust --grad-accum 4 to keep effective batch size = 16)
# python3 train_lora.py --config configs/lora_bf16.json \
#   --train-file ./work/sft_train_messages_v3.jsonl \
#   --valid-file ./work/sft_valid_messages_v3.jsonl \
#   --grad-accum 4 --output-dir ./work/lora_r16_v3

# 2x A100 DDP (exact original run: ~53 minutes)
# torchrun --nproc_per_node=2 train_lora.py --config configs/lora_bf16.json \
#   --train-file ./work/sft_train_messages_v3.jsonl \
#   --valid-file ./work/sft_valid_messages_v3.jsonl \
#   --output-dir ./work/lora_r16_v3
```

### Inspect Frozen Evaluation Summary (No GPU Required)

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_summary.json").exists():
    for rel in (
        "guide/finetuning/ling-3.0-tiny/by-community/excel-formula-repair-lora",
        "guide/finetuning/ling-3.0-tiny/excel-formula-repair-lora",
    ):
        if (root / rel / "results" / "eval_summary.json").exists():
            root = root / rel
            break

summary = json.loads((root / "results" / "eval_summary.json").read_text(encoding="utf-8"))
b = summary["benchmarks"]
print("FoRepBench 568  | Base strict/lenient:", f"{b['forep_568']['base_repair']['strict_acc']:.1%}/{b['forep_568']['base_repair']['lenient_acc']:.1%}",
      "-> SFT V3:", f"{b['forep_568']['sft_v3']['strict_acc']:.1%}/{b['forep_568']['sft_v3']['lenient_acc']:.1%}",
      "-> +Feedback:", f"{b['forep_568']['sft_v3_verified_feedback']['strict_acc']:.1%}/{b['forep_568']['sft_v3_verified_feedback']['lenient_acc']:.1%}")
print("Silent Blind 120| Base Multi-Test:", f"{b['silent_blind_120']['base_repair']['multi_test_acc']:.1%}",
      "-> SFT V3:", f"{b['silent_blind_120']['sft_v3']['multi_test_acc']:.1%}")
print("SSB v1 No-Error | Base Fixed Multi:", f"{b['spreadsheetbench_v1_ood']['no_error_188']['base_repair']['fixed_multi_acc']:.1%}",
      "-> SFT V3:", f"{b['spreadsheetbench_v1_ood']['no_error_188']['sft_v3']['fixed_multi_acc']:.1%}")
print("SSB v1 Regen    | Base Fixed Multi:", f"{b['spreadsheetbench_v1_ood']['regen_188']['base_regen']['fixed_multi_acc']:.1%}",
      "-> SFT V3:", f"{b['spreadsheetbench_v1_ood']['regen_188']['sft_v3_regen']['fixed_multi_acc']:.1%}")
```

+++

## 7. Key Results & Ablations

### 7.1 Four-Panel Evaluation Summary (`enable_thinking=False`, Greedy Decoding)

| Evaluation Panel | Target Capability | Base (`no-think`) | **SFT V3 (`ckpt-200`)** | **SFT V3 + Verified Feedback** |
| :--- | :--- | :---: | :---: | :---: |
| **FoRepBench 568** (Dual-Engine Frozen) | Explicit Runtime Errors (Strict / Lenient) | 50.7% / 59.9% | **69.9% / 76.1%** (`0.40s/case`) | **72.4% / 78.5%** (ESR **97.9%**) |
| **FoRepBench 618** (Paper Denominator) | Full Release Reference Exec Acc | — | **71.3%** (415/582) | **73.2%** (427/583, Lenient 79.2%) |
| **Silent Blind 120** (3-Table Multi-Test) | Silent Logic Bugs w/ Coincidence Traps | 40.0% (-21.7% inflation) | **95.8%** (**0.0%** inflation) | — |
| **SpreadsheetBench v1 No-Error (188)** | External Preservation (Fixed Multi-Test) | 51.6% (unchanged 33.5%) | **84.0%** (unchanged **75.0%**) | — |
| **SpreadsheetBench v1 Regen (188)** | External From-Scratch (Non-Forgetting) | 16.0% (ESR 81.9%) | **18.1%** (ESR **90.3%**) | — |
| **SpreadsheetBench v1 Repair (53)** | Complex External Multi-Sheet Repair (Boundary) | 17.0% (fixed denom) | 15.1% | **17.0%** (`v400` **21.4%**) |

> **Linux A100 + `attn_implementation="eager"` Standalone Replay Verification**: Re-running the standalone scripts in this directory (`infer.py` + `evaluate.py`) on Ubuntu 22.04 + NVIDIA A100 40GB + Node.js v22.22.0 (`--permission`) achieves **4/4 exact parity** between `batch_size=1` and `batch_size=4`, **6/6** on the built-in demo, **`70.1% (398/568)` strict / `76.1% (432/568)` lenient** (EM `50.4%`) on FoRepBench 568 Pass-1, **`72.0% (409/568)` strict / `78.2% (444/568)` lenient** (EM `52.3%`, ESR `97.7%`) with `--verified-feedback`, and **`97.5% (117/120)`** Multi-Test accuracy (EM `88.3%`, ESR `100%`) on Silent Blind 120. All 6 sandbox unit tests also pass on Linux Node.js v20.19.5 (`--experimental-permission`).

### 7.2 Engineering Takeaways & Negative Ablation

1. **Why `eval_loss` Alone Misleads Checkpoint Selection (v1 → v2 → v3)**:
   - In v1, in-distribution `eval_loss` dropped 92%, yet `#DIV/0!` collapsed (`48.1% → 11.3%`) due to 104 structural splice bugs (`=B2/IFERROR(B3,0)`, where guarding the divisor alone leaves zero division intact) plus conflicting unspecified `0`/`""` fallback labels.
   - Fixing the divisor-guard splice in v2 (104 → 11), unifying unspecified `#DIV/0!` fallbacks to `""`, removing verbose `#N/A` templates, and switching to **two-stage execution-based checkpoint selection** in v3 eliminated divisor-guard errors (**`0`**) and cut `#N/A` blind-copying from 64 down to **11** (`70.1%` accuracy).
2. **Negative Ablation — V4 (`Explanation → Formula`) Hurts 1.3B Active Models**:
   - Controlling all data (identical 1,800/180 V3 splits) and LoRA hyperparameters, training a two-line explanation+formula format regressed FoRepBench 568 (`69.9% → 68.1%`), FoRepBench 618 (`71.3% → 67.9%`), and Silent 120 (`95.8% → 90.8%`), while tripling latency (`0.40s → 1.17s/case`). Inspecting regressions revealed **self-conditioning hallucination** (minor prose mistakes lock the subsequent formula) and **gradient dilution** (~75–80% of LoRA capacity spent on prose). Direct formula emission (V3) + external sandbox feedback clearly wins.
3. **Zero-Regression Sandbox Feedback**: Feeding actual HyperFormula error codes back on the 43 Pass-1 failing cases (with an anti-lazy-mask gate blocking `IFERROR` wrappers around `#NAME?`/`#REF!`) recovers 14 cases deterministically (matching 4-sample voting at a fraction of the compute).

+++

## 8. FAQ, Next Steps & AI Usage Report

### FAQ & Future Extensions

- **Scaling to Large Workbooks**: [`prompts.py`](prompts.py) already slices wide/tall sheets around cells referenced by the faulty formula (±2 neighbor rows, skipping empty columns). Production workbooks with thousands of rows can add column-level schema summaries or tool-based range lookup.
- **Improving Complex External Forum Repair**: Expanding silent-error training beyond the 4 NL2Formula operators (e.g., missing `FALSE` in `VLOOKUP`, `SUMIFS` argument swaps, `IF` branch ordering) and routing hard/long formulas to `enable_thinking=True` are natural next steps.

### AI Usage Strategy Report (Issue #11 Requirement)

AI assistants were integrated across engineering scaffolding, synthetic data generation, and error analysis, while **deterministic sandbox execution remained the sole source of truth**:

1. **Scaffolding & Verification-Gated Synthesis**: AI coding assistants helped build and refine the isolated Node.js HyperFormula worker pool, leak-free Markdown serializer, completion-only LoRA trainer, and 65 unit tests. Three teacher models (`qwen4-max`, `qwen3.7-plus`, `deepseek-flash`) generated the 50% explicit-error track and Chinese translations, with every candidate strictly verified through sandbox execution and counterfactual multi-table checks before admission.
2. **Helpful vs. Misleading Suggestions**: AI accelerated diagnosing `bailing_hybrid` quirks (dropping `token_type_ids`, targeting only the 198 always-active layers, and tracing the v1 `=B2/IFERROR(B3,0)` splice bug). Conversely, AI initially suggested mirroring the paper's `Explanation → Formula` output format (V4) and selecting checkpoints purely via `eval_loss`; controlled ablations disproved both for a 1.3B-active model, leading directly to the final V3 direct-formula + sandbox-feedback design.
