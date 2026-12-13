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

- Thanks to [@loulanrevo](https://github.com/loulanrevo) for contributing this fine-tuning recipe.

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

# Open-Schema Tool Router: Native BF16 Surgical MoE LoRA Fine-Tuning of Ling-3.0-tiny on a Single A10 GPU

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

## 1. Scenario and Goal

In production agent gateways, available tools are not hardcoded to a fixed handful of functions—**arbitrary OpenAI Tools JSON Schemas are injected dynamically per request**. Operating in low-latency direct mode (`enable_thinking=False`), a general-purpose tool router must excel at four things simultaneously:

1. **Accurate single- and multi-tool selection**: choose the right function from arbitrary candidate schemas and populate both required and semantically implied parameters;
2. **Parallel tool calling (`parallel` / `parallel_multiple`)**: emit every required `<tool_call>` block when a request spans multiple entities or operations;
3. **High-precision irrelevance refusal**: abstain cleanly when no candidate tool satisfies the user's request or when a required parameter cannot be inferred;
4. **Zero-leakage open-schema generalization**: maintain strict tool-name and query disjointness between training and all evaluation benchmarks.

This recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.89B total / 1.38B active MoE) on a single free cloud **NVIDIA A10 (24GB)** GPU in **native BF16** (no 4-bit quantization loss, **17.61 GB** peak VRAM, **40.8 minutes** training) by combining **`FusedMoE (torch._grouped_mm)`**, **`Masked Completion-Only LM Head`**, and **Surgical MoE LoRA**. Evaluated end-to-end with the **official `bfcl-eval==2026.3.23`** AST checker across **3,891 total questions (0 missing predictions)**:

- **Track 1 — Official BFCL v4 Non-Live Python (1,240 questions, 100% zero-leakage OOD)**:
  - Official Non-Live AST (4-category unweighted): **`86.56% → 91.56% (+5.00%)`**, with positive over-refusal (`no_function_call`) reduced from `10 → 0`
  - Irrelevance (240 questions): **`66.25% → 85.42% (+19.17%)`**, cutting false-positive tool-call rate from `33.75%` to `14.58%`
  - Sample-weighted Micro (all 5 categories, non-official): **`82.98% → 90.81% (+7.83%)`**
- **Track 3 — Official BFCL v4 Sealed Live (2,251 questions, real-world user queries)**:
  - Official Live AST (4-category weighted, 1,351 questions): **`73.13% → 75.35% (+2.22%)`**
  - Live Irrelevance (884): **`74.89% → 78.96% (+4.07%)`**; Live Relevance (16): **`68.75% → 81.25% (+12.50%)`**
  - Sample-weighted Micro (all 6 categories): **`73.79% → 76.81% (+3.02%)`**
- **Track 2 — Frozen Held-Out Unseen-Tool Test (400 questions, 623 strictly isolated unseen tools)**:
  - Overall: **`64.75% → 74.25% (+9.50%)`** (Positive AST `69.64% → 72.14%`, Irrelevance `53.33% → 79.17%`)
- **Merged Deployment Latency (`merge_and_unload()` + `FusedMoE`, Non-Live stratified 16-case `bs=1` probe)**:
  - Mean latency **`3,569.3 ms → 2,515.0 ms (-29.5%)`**, p95 **`12,073.9 ms → 5,192.8 ms (-57.0%)`**, mean output length `69.0 → 48.3 tok (-30.0%)`.

+++

## 2. Architecture & Three Key Systems Optimizations

`Ling-3.0-tiny` (`BailingMoeV3ForCausalLM`) combines 1 dense MLP layer + 23 MoE layers (128 routed experts, Top-8 + 1 shared expert) with hybrid attention (KDA linear attention + MLA latent attention). Standard Hugging Face training/evaluation hits three bottlenecks on a 24GB GPU, all addressed via zero-dependency PyTorch patches in [`train/fused_moe_patch.py`](train/fused_moe_patch.py):

| Bottleneck | Root Cause | Solution in This Recipe | Measured Impact |
| :--- | :--- | :--- | :--- |
| **Slow default MoE forward** | Python loop over 128 small expert GEMMs + repeated GPU→CPU syncs | Patch all 23 MoE layers with `torch._grouped_mm` (0 CPU syncs, 0 extra weight copies) | **1.7×** faster at `bs=1`, **3.3×** at `bs=16`, numerically aligned with reference |
| **LM Head OOM on 24GB** | 157,184 vocab `logits.float()` spikes ~2.6 GB VRAM during training | `FastLMHead` projects only the last token during decoding and **only supervised completion tokens (`labels != -100`, ~15% of sequence)** during training | Fits native **BF16** on a single A10 at **17.61 GB** peak VRAM (no 4-bit loss) |
| **MoE router instability** | Applying LoRA to all 128 sparse routed experts & router gates destabilizes routing on 3.2K SFT samples | **Surgical MoE LoRA (`r=32, alpha=64`)**: target **234 modules** (162 KDA/MLA attention + 69 shared experts + 3 layer-0 dense MLP), **0 routed experts, 0 router gates** | 21.65M trainable params; smooth validation convergence (`checkpoint-300` best) |

+++

## 3. Directory Layout & Zero-Leakage Dataset Specification

```text
open-schema-tool-router/
├── open-schema-tool-router.ipynb      # English end-to-end cookbook (compiled from src/ via Jupytext)
├── open-schema-tool-router-zh.ipynb   # Chinese end-to-end cookbook
├── requirements.txt                   # Pinned compatible dependencies
├── infer.py                           # Standalone merged BF16 inference demo (single / parallel / refusal)
├── data/
│   ├── build_dataset.py               # Reproducible zero-leakage dataset builder (3,200 real rows, 0 synthetic)
│   ├── collectors.py                  # Public dataset cleaners & schema normalizers
│   ├── dataset_stats.json             # Dataset statistics, zero-leakage proof & SHA-256 hashes
│   ├── sample_train_10.jsonl          # 10 representative training examples across all sub-types
│   ├── val.jsonl                      # 250 unseen-tool validation examples
│   └── heldout_test_eval.jsonl        # 400 frozen unseen-tool held-out test cases (Track 2)
├── train/
│   ├── train_config.yaml              # Declarative training & Surgical MoE LoRA configuration
│   ├── fused_moe_patch.py             # FusedMoE (grouped_mm) + Masked LM Head patch
│   └── train_lora.py                  # Native BF16 completion-only LoRA trainer
├── eval/
│   ├── schema_utils.py                # OpenAI Tools Schema normalizer & native <tool_call> parser
│   ├── bfcl_ast_eval.py               # Local AST evaluator & error-driven diagnostic engine
│   ├── bfcl_official_data.py          # Official bfcl-eval Non-Live / Live JSONL exporter
│   ├── eval_bfcl.py                   # Resumable evaluator with bs=1 latency probe & long-prompt OOM guard
│   └── official_bfcl_rescore.py       # CPU-only official bfcl-eval==2026.3.23 ast_checker scorer
└── results/
    ├── eval_summary.json              # Verified Base vs Fine-Tuned tri-track official results (0 missing)
    └── base_vs_finetuned_comparison.png
```

### Zero-Leakage Dataset Summary

- **100% real public data (0 synthetic templates)**: 2,240 positives (ToolACE 1,120 + xLAM-60k 1,120 covering `simple / multiple / parallel / parallel_hard_3plus / parallel_multiple`) + 960 negatives (30.0%: Hammer near-domain refusal 600 + When2Call refusal 322 + strict When2Call missing-param clarification 38), with 20% Hammer function-name masking (automatically skipped when refusal prose mentions a tool name).
- **Strict zero-leakage verification**: canonical tool-name matching (`lower` / `snake_case` / separator-free × full / namespace head / tail) and word-Jaccard ≥ 0.6 near-duplicate filtering (249 pool rows excluded) against ALL official BFCL v4 single-turn data (Non-Live + Live + Java/JS: 5,980 tool variants, 3,399 queries) AND frozen `val.jsonl` + `heldout_test_eval.jsonl` (2,588 variants, 650 queries). Verified overlap = **0**.
- **Model & Dataset Assets**:
  - Base model: [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)
  - Trained LoRA adapter & full 3,200-row `train.jsonl`: [GitHub Release (`open-schema-tool-router-v1`)](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1) (or reproduce deterministically via `data/build_dataset.py`, `seed=42`, verified `train.jsonl` SHA-256 `b790826f5c864677...`).

+++

## 4. Environment Setup & Path Initialization

> **Hardware**: Tested on a single free cloud **NVIDIA A10 (22.3 GB)** GPU (CUDA 13.0, Python 3.12, PyTorch 2.13). `Ling-3.0-tiny`'s modeling code requires `transformers==4.57.6` (`<5.0.0`) and `flash-linear-attention`.

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "open-schema-tool-router"
    if (cand / "train" / "train_lora.py").exists():
        NB_DIR = cand

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
WORK_DIR = NB_DIR / "work_run"
ADAPTER_DIR = WORK_DIR / "lora_r32_bf16" / "best_adapter"
RES_DIR = WORK_DIR / "results"
for d in (WORK_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
PYTHON_BIN = os.environ.get("LING_PYTHON", sys.executable)
EVAL_BATCH_SIZE = 8

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
print(f"Python Bin : {PYTHON_BIN}")
```

+++

### Install Dependencies & Official `bfcl-eval` Scorer (First Run Only)

Install `bfcl-eval==2026.3.23` with `--no-deps` so its CPU-only `ast_checker` and official BFCL v4 benchmark files are available without overwriting `transformers==4.57.6`.

```{code-cell} ipython3
# Uncomment on a fresh environment:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "bfcl-eval==2026.3.23"], "install bfcl-eval")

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

## 5. Verify Frozen Data & Export Official BFCL v4 Benchmark Files

```{code-cell} ipython3
EXPECTED_SHA = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))["sha256"]

for fn in ("val.jsonl", "heldout_test_eval.jsonl"):
    p = DATA_DIR / fn
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == EXPECTED_SHA[fn], f"SHA-256 mismatch on {fn}: {got}"
    print(f"[SHA OK] {fn:26s} {got[:16]}...")

TRAIN_FILE = DATA_DIR / "train.jsonl"
if TRAIN_FILE.exists():
    got = hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()
    print(f"[Train ] Found {TRAIN_FILE} (sha256={got[:16]}..., match_ref={got == EXPECTED_SHA['train.jsonl']})")
else:
    print(
        "[Train ] data/train.jsonl not found yet. Build it via:\n"
        f"  {PYTHON_BIN} {DATA_DIR / 'build_dataset.py'} --raw-cache-dir <raw_cache> --out-dir {DATA_DIR}"
    )

NONLIVE_CASES = WORK_DIR / "bfcl_v4_nonlive_1240.jsonl"
LIVE_CASES = WORK_DIR / "bfcl_v4_live_python_2251.jsonl"
HELDOUT_CASES = DATA_DIR / "heldout_test_eval.jsonl"

if not NONLIVE_CASES.exists() or not LIVE_CASES.exists():
    run_stream(
        [
            PYTHON_BIN,
            "-c",
            "import sys, bfcl_eval; from pathlib import Path; "
            f"sys.path.insert(0, {str(EVAL_DIR)!r}); "
            "from bfcl_official_data import build_official_eval_jsonl; "
            "data_root = Path(bfcl_eval.__file__).resolve().parent / 'data'; "
            f"build_official_eval_jsonl(data_root, 'nonlive', Path({str(NONLIVE_CASES)!r})); "
            f"build_official_eval_jsonl(data_root, 'live', Path({str(LIVE_CASES)!r}))",
        ],
        "export official BFCL v4 exam files",
    )
else:
    print(f"[Exam  ] Ready: {NONLIVE_CASES.name}, {LIVE_CASES.name}")
```

+++

## 6. Stage 1: Evaluate Base Baseline (`Ling-3.0-tiny`)

Run the unmodified base model (`BF16 + FusedMoE`, `enable_thinking=False`) across all three tracks plus a stratified `bs=1` latency probe. Long prompts (`>2,500` tokens) are automatically executed at `bs=1` with `gc.collect()` / `empty_cache()` to guarantee **0 OOM / 0 missing predictions** on 24GB GPUs.

```{code-cell} ipython3
def run_eval(cases_file, out_dir, adapter=None, desc="", skip_probe=False):
    cmd = [
        PYTHON_BIN,
        EVAL_DIR / "eval_bfcl.py",
        "--model-id", MODEL_ID,
        "--custom-cases-file", cases_file,
        "--out-dir", out_dir,
        "--batch-size", str(EVAL_BATCH_SIZE),
    ]
    if adapter is not None:
        cmd += ["--adapter", str(adapter)]
    if skip_probe:
        cmd += ["--skip-latency-probe"]
    run_stream(cmd, desc)


run_eval(NONLIVE_CASES, RES_DIR / "base_nonlive", None, "Track 1 Base Non-Live (1,240)")
run_eval(HELDOUT_CASES, RES_DIR / "base_heldout", None, "Track 2 Base Held-Out (400)")
run_eval(LIVE_CASES, RES_DIR / "base_live", None, "Track 3 Base Live (2,251)", skip_probe=True)
```

+++

## 7. Stage 2: Native BF16 Surgical MoE LoRA Fine-Tuning

Hyperparameters match [`train/train_config.yaml`](train/train_config.yaml): `r=32, alpha=64`, 234 surgical modules (21.65M trainable parameters), 3,200 training samples × 2 epochs (400 steps, `eff_bs=16`, `lr=1e-4` cosine), exact prompt-prefix completion-only loss masking, and validation-driven checkpoint selection (`checkpoint-300`, `val_loss=0.1161`, **17.61 GB** peak VRAM, **40.8 minutes** on A10).

```{code-cell} ipython3
assert TRAIN_FILE.exists(), f"Missing {TRAIN_FILE}. Please build or download train.jsonl before training."

if not (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [
            PYTHON_BIN,
            TRAIN_DIR / "train_lora.py",
            "--model-id", MODEL_ID,
            "--train-file", TRAIN_FILE,
            "--val-file", DATA_DIR / "val.jsonl",
            "--out-dir", WORK_DIR / "lora_r32_bf16",
            "--rank", "32",
            "--alpha", "64",
            "--epochs", "2.0",
            "--lr", "1e-4",
            "--batch-size", "4",
            "--grad-accum", "4",
            "--eval-steps", "50",
            "--seed", "42",
        ],
        "Train Surgical MoE LoRA (BF16)",
    )
else:
    print(f"[Train] Reusing existing adapter: {ADAPTER_DIR}")
```

+++

## 8. Stage 3: Evaluate Fine-Tuned Model & Score with Official `bfcl-eval`

The evaluator merges the LoRA adapter into base BF16 weights (`merge_and_unload()`) before patching `FusedMoE + FastLMHead`, eliminating runtime adapter overhead.

```{code-cell} ipython3
run_eval(NONLIVE_CASES, RES_DIR / "ft_nonlive", ADAPTER_DIR, "Track 1 Fine-Tuned Non-Live (1,240)")
run_eval(HELDOUT_CASES, RES_DIR / "ft_heldout", ADAPTER_DIR, "Track 2 Fine-Tuned Held-Out (400)")
run_eval(LIVE_CASES, RES_DIR / "ft_live", ADAPTER_DIR, "Track 3 Fine-Tuned Live (2,251)", skip_probe=True)

for suite, b_dir, f_dir, out_name in [
    ("nonlive", RES_DIR / "base_nonlive", RES_DIR / "ft_nonlive", "official_nonlive.json"),
    ("live", RES_DIR / "base_live", RES_DIR / "ft_live", "official_live.json"),
]:
    run_stream(
        [
            PYTHON_BIN,
            EVAL_DIR / "official_bfcl_rescore.py",
            "--suite", suite,
            "--pred", f"Base={b_dir / 'predictions.jsonl'}",
            "--pred", f"Fine-Tuned={f_dir / 'predictions.jsonl'}",
            "--out", RES_DIR / out_name,
        ],
        f"official bfcl-eval {suite}",
    )
```

+++

## 9. Benchmark Results (Base vs Fine-Tuned)

Verified results archived in [`results/eval_summary.json`](results/eval_summary.json) (all scored by official `bfcl-eval==2026.3.23`, **0 missing predictions**):

| Track & Metric (`bfcl-eval==2026.3.23`, 0 missing) | Base (`Ling-3.0-tiny`) | Fine-Tuned (`Surgical MoE LoRA`) | Gain (Δ) |
| :--- | :---: | :---: | :---: |
| **Track 1: Official BFCL v4 Non-Live AST (Python 4-cat unweighted)** | 86.56% | **91.56%** | **+5.00%** |
| ↳ `simple_python` (400) | 88.75% | **94.25%** | +5.50% |
| ↳ `multiple` (200) | 89.50% | **94.50%** | +5.00% |
| ↳ `parallel` (200) | 85.50% | **88.50%** | +3.00% |
| ↳ `parallel_multiple` (200) | 82.50% | **89.00%** | +6.50% |
| **Track 1: Non-Live Irrelevance (240, official separate column)** | 66.25% | **85.42%** | **+19.17%** |
| **Track 1: Non-Live Micro (1,240, non-official weighted)** | 82.98% | **90.81%** | **+7.83%** |
| **Track 3: Official BFCL v4 Sealed Live AST (4-cat weighted, 1,351)** | 73.13% | **75.35%** | **+2.22%** |
| ↳ `live_simple` (258) / `live_multiple` (1,053) | 73.64% / 72.93% | **75.97% / 75.21%** | +2.33% / +2.28% |
| **Track 3: Live Irrelevance (884) / Live Relevance (16)** | 74.89% / 68.75% | **78.96% / 81.25%** | **+4.07% / +12.50%** |
| **Track 3: Sealed Live Micro (2,251)** | 73.79% | **76.81%** | **+3.02%** |
| **Track 2: Frozen Held-Out Overall (400 unseen tools)** | 64.75% | **74.25%** | **+9.50%** |
| ↳ Positive AST (280) / Irrelevance (120) | 69.64% / 53.33% | **72.14% / 79.17%** | +2.50% / +25.84% |
| **Non-Live `bs=1` Latency (merged 16-case probe: mean / p95)** | 3,569 ms / 12,074 ms | **2,515 ms / 5,193 ms** | **-29.5% / -57.0%** |

![Base vs Fine-Tuned Tri-Track Comparison](results/base_vs_finetuned_comparison.png)

```{code-cell} ipython3
summary = json.loads((NB_DIR / "results" / "eval_summary.json").read_text(encoding="utf-8"))
nl = summary["track1_official_nonlive"]["runs"]
lv = summary["track3_official_live"]["runs"]
ho = summary["track2_heldout_unseen_tools"]
lat = summary["latency_bs1_merged_bf16"]["nonlive_16case_probe"]

print("=" * 78)
print(f"{'Metric':<44} {'Base':>10} {'Fine-Tuned':>12} {'Delta':>9}")
print("-" * 78)
rows = [
    ("Non-Live AST (official, 4-cat unweighted)", nl["Base"]["nonlive_ast_unweighted_python"], nl["Fine-Tuned"]["nonlive_ast_unweighted_python"]),
    ("Non-Live Irrelevance (240)", nl["Base"]["per_category"]["irrelevance"]["acc"], nl["Fine-Tuned"]["per_category"]["irrelevance"]["acc"]),
    ("Non-Live Micro (1,240)", nl["Base"]["micro_sample_weighted"], nl["Fine-Tuned"]["micro_sample_weighted"]),
    ("Sealed Live AST (official, 1,351)", lv["Base"]["live_ast_weighted"], lv["Fine-Tuned"]["live_ast_weighted"]),
    ("Sealed Live Irrelevance (884)", lv["Base"]["per_category"]["live_irrelevance"]["acc"], lv["Fine-Tuned"]["per_category"]["live_irrelevance"]["acc"]),
    ("Sealed Live Relevance (16)", lv["Base"]["per_category"]["live_relevance"]["acc"], lv["Fine-Tuned"]["per_category"]["live_relevance"]["acc"]),
    ("Sealed Live Micro (2,251)", lv["Base"]["micro_sample_weighted"], lv["Fine-Tuned"]["micro_sample_weighted"]),
    ("Frozen Held-Out Overall (400)", ho["Base"]["overall_accuracy_pct"], ho["Fine-Tuned"]["overall_accuracy_pct"]),
]
for name, b, f in rows:
    print(f"{name:<44} {b:>9.2f}% {f:>11.2f}% {f - b:>+8.2f}%")
print("-" * 78)
print(
    f"Non-Live bs=1 Latency (mean / p95 / tok): "
    f"Base {lat['Base']['mean_ms']}ms / {lat['Base']['p95_ms']}ms / {lat['Base']['mean_gen_tokens']} tok  ->  "
    f"FT {lat['Fine-Tuned']['mean_ms']}ms / {lat['Fine-Tuned']['p95_ms']}ms / {lat['Fine-Tuned']['mean_gen_tokens']} tok"
)
print("=" * 78)
```

+++

## 10. Standalone Inference Demo (Single / Parallel / Refusal)

Run [`infer.py`](infer.py) to compare Base and Fine-Tuned routing outputs side by side on single-tool, parallel multi-tool, and irrelevance queries:

```{code-cell} ipython3
run_stream([PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID], "Infer Demo (Base)")

if (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID, "--adapter", ADAPTER_DIR],
        "Infer Demo (Fine-Tuned)",
    )
```
