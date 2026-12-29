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

- Thanks to [@loulanrevo](https://github.com/loulanrevo) for providing this fine-tuning recipe.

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

# Open-Schema Tool Router: Single-GPU Native BF16 LoRA Fine-Tuning for Ling-3.0-tiny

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

In production agent gateways, available tools are rarely limited to a fixed list of functions; arbitrary OpenAI Tools JSON Schemas are injected dynamically on every request. Operating in low-latency direct mode (`enable_thinking=False`), this recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) with native BF16 LoRA on a single 24GB GPU to improve three routing behaviors:

- Selecting the right function from arbitrary candidate schemas and populating declared required and implied arguments without fabricating undeclared keys.
- Emitting all required `<tool_call>` blocks in parallel when a single user request spans multiple targets or actions.
- Abstaining cleanly without calling unrelated tools when no candidate function fits the request or when mandatory arguments are missing.

The training set consists of 3,200 public open-source examples filtered for strict zero overlap with evaluation benchmarks. By pairing pure PyTorch MoE and LM-head patches with selective LoRA targeting, the recipe runs 400 steps of native BF16 fine-tuning without 4-bit quantization (17.61 GB peak VRAM and 40.8 minutes on a single NVIDIA A10 24GB GPU; independently verified on a Google Colab NVIDIA L4 22GB GPU).

Scored end-to-end with the official `bfcl-eval==2026.3.23` AST checker with zero missing predictions, BFCL Non-Live 4-category unweighted AST accuracy improves from 86.56% to 91.56%, Non-Live irrelevance refusal improves from 66.25% to 85.42%, Sealed Live sample-weighted accuracy improves from 73.79% to 76.81%, and the 400-case unseen-tool held-out split improves from 64.75% to 74.25%.

![Ling-3.0-tiny Open-Schema Tool Router Evaluation Before and After BF16 LoRA](../../../../../resources/assets/open-schema-tool-router/evaluation-before-after.png)

+++

## 2. Important Notes

- All 3,200 training examples come from English public datasets. Independent testing confirms that structured `<tool_call>` accuracy on Chinese tool schemas remains stable after fine-tuning, but plain-text irrelevance refusals on Chinese queries occasionally switch to English, and missing required arguments in Chinese queries can still emit empty strings. For Chinese production traffic, mix in Chinese refusal and clarification examples.
- Including 30% irrelevance negatives substantially reduces false-positive tool calls, but introduces a mild over-refusal tradeoff when user wording diverges from terse tool descriptions. Tune the negative ratio according to your application's precision-recall priorities.
- Merged `bs=1` mean latency drops from 3.57s to 2.52s primarily because the fine-tuned model removes verbose preambles and long-winded refusal prose (mean output length decreases from 69.0 to 48.3 tokens); per-token inference acceleration comes from `train/fused_moe_patch.py`.
- For high-risk tools involving writes, deletions, or financial transactions, always enforce deterministic allowlists, argument validation, and user confirmation in the host application layer.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` has 7.9B total parameters (1.3B active per token), combining 1 dense MLP layer, 23 MoE layers (128 routed experts with Top-8 routing plus 1 shared expert), and hybrid attention (18 KDA linear-attention layers and 6 MLA layers). This recipe uses `Transformers + PEFT` in native BF16 and applies [`train/fused_moe_patch.py`](train/fused_moe_patch.py) to address three bottlenecks on 24GB GPUs:

| Bottleneck | Cause | Optimization in This Recipe | Measured Impact |
| :--- | :--- | :--- | :--- |
| Slow eager MoE forward | Default Python loop iterates over 128 experts with repeated GPU-to-CPU syncs | Pack all 23 frozen MoE layers using PyTorch `torch._grouped_mm` with zero extra weight copies | 1.4× to 1.8× faster at `bs=1`, 3.3× at `bs=16`, greedy output matches reference |
| High LM-head peak VRAM | 157,184-token vocabulary logits spike ~2.6 GB VRAM across full sequences | Project only the last token during decoding and only supervised completion tokens (`labels != -100`) during training | Native BF16 fits on a 24GB GPU at 17.61 GB peak VRAM without 4-bit quantization |
| Routing instability on small SFT sets | Adapting 128 sparse routed experts and router gates disrupts routing balance | Apply LoRA (`r=32, lora_alpha=64`, 21.65M params) to 234 attention and shared-expert modules only; freeze all routed experts and gates | Smooth validation convergence across 400 steps (~40.8 min, best at step 300) |

Public model and dataset assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| Fine-tuned LoRA adapter and training set | [GitHub Release (`open-schema-tool-router-v1`)](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1) (includes 86.67 MB `adapter_model.safetensors` and 3,200-row `train.jsonl`; deterministically reproducible via `data/build_dataset.py`) |
| Bundled validation and held-out splits | [`data/val.jsonl`](data/val.jsonl) (250 unseen-tool validation cases), [`data/heldout_test_eval.jsonl`](data/heldout_test_eval.jsonl) (400 frozen unseen-tool test cases), [`data/dataset_stats.json`](data/dataset_stats.json) (zero-leakage proof and SHA-256 hashes) |
| Official evaluation suite | UC Berkeley BFCL v4 (`bfcl-eval==2026.3.23`, 1,240 Non-Live Python + 2,251 Sealed Live cases) |

+++

## 4. Hardware and Software Requirements

| Item | Configuration and Measurements |
| :--- | :--- |
| GPU | Single 24GB GPU (trained on ModelScope free NVIDIA A10 22.3 GB; inference verified on Google Colab NVIDIA L4 22.0 GB) |
| VRAM footprint | 14.71 GB static BF16 inference (unchanged after merging LoRA); 17.61 GB peak BF16 LoRA training |
| Runtime | ~40.8 minutes for 400 training steps on a single A10 |
| Software stack | Linux, Python 3.12, PyTorch 2.13+ (CUDA 13.0 with `torch._grouped_mm`), `transformers==4.57.6`, `peft==0.18.1`, `flash-linear-attention==0.4.2` |

The configuration above reflects the author's original experiment hardware. If you want to run on smaller consumer GPUs or Apple Silicon Macs, see the Lightweight Hardware Requirements in Section 8.

+++

## 5. Task Analysis

### Dataset Construction and Zero-Leakage Filtering

All 3,200 training examples come from public open-source datasets with no synthetic templates: 2,240 positives (70%) from ToolACE and xLAM-60k covering single, multiple, parallel, and parallel-multiple calls, plus 960 negatives (30%) from Hammer near-domain refusals and When2Call refusals and missing-parameter clarifications (with 20% Hammer tool-name masking to prevent name memorization).

`data/build_dataset.py` compares candidate rows against all official BFCL v4 single-turn splits (5,980 canonicalized tool-name variants and 3,399 queries) as well as the local validation and held-out splits (2,588 variants and 650 queries), removing every canonical tool-name overlap and word-Jaccard ≥ 0.6 near-duplicate to guarantee zero tool and query overlap.

### Input and Output Behavior

Before fine-tuning, the base model on this task tends to force unrelated tool calls when no suitable tool exists, add conversational preambles or undeclared arguments, and occasionally miss calls in parallel multi-tool prompts. After fine-tuning, it emits concise native `<tool_call>` blocks or brief plain-text refusals:

```text
# Example 1: Parallel multi-tool call
User: Check the current weather in Tokyo and Paris, and convert 150 USD to JPY.
Assistant:
<tool_call>weather.get_current
<arg_key>city</arg_key>
<arg_value>Tokyo</arg_value>
</tool_call>
<tool_call>weather.get_current
<arg_key>city</arg_key>
<arg_value>Paris</arg_value>
</tool_call>
<tool_call>fx.convert
<arg_key>amount</arg_key>
<arg_value>150</arg_value>
<arg_key>from_currency</arg_key>
<arg_value>USD</arg_value>
<arg_key>to_currency</arg_key>
<arg_value>JPY</arg_value>
</tool_call>

# Example 2: Irrelevance refusal (only is_palindrome is provided)
User: What is the 30th Fibonacci number?
Assistant:
I cannot use `is_palindrome` to answer this question because the required operation is unsupported.
```

### Directory Layout

```text
open-schema-tool-router/
├── open-schema-tool-router.ipynb      # English end-to-end notebook (compiled from src/)
├── open-schema-tool-router-zh.ipynb   # Chinese end-to-end notebook
├── requirements.txt                   # Pinned compatible Python dependencies
├── infer.py                           # Merged BF16 inference demo (single / parallel / refusal)
├── data/
│   ├── build_dataset.py               # Zero-leakage dataset builder (3,200 real rows)
│   ├── collectors.py                  # Public dataset loaders and schema normalizers
│   ├── dataset_stats.json             # Dataset counts, zero-leakage proof, and SHA-256 digests
│   ├── sample_train_10.jsonl          # 10 sample training rows covering all sub-types
│   ├── val.jsonl                      # 250 unseen-tool validation cases
│   └── heldout_test_eval.jsonl        # 400 frozen unseen-tool held-out test cases
├── train/
│   ├── train_config.yaml              # Training hyperparameters and Surgical MoE LoRA config
│   ├── fused_moe_patch.py             # FusedMoE (torch._grouped_mm) and FastLMHead patch
│   └── train_lora.py                  # Single-GPU native BF16 completion-only LoRA trainer
├── eval/
│   ├── schema_utils.py                # OpenAI Tools schema normalizer and <tool_call> parser
│   ├── bfcl_ast_eval.py               # Local AST evaluator and error breakdown diagnostics
│   ├── bfcl_official_data.py          # Official BFCL v4 Non-Live / Live JSONL exporter
│   ├── eval_bfcl.py                   # Resumable evaluator with bs=1 latency probe and OOM guard
│   └── official_bfcl_rescore.py       # CPU-only official bfcl-eval==2026.3.23 ast_checker scorer
└── results/
    └── eval_summary.json              # Base vs Fine-Tuned tri-track official benchmark summary
```

+++

## 6. Step-by-Step Guide

### 6.1 Environment Setup and Path Initialization

Initialize paths and verify package versions. Because `Ling-3.0-tiny` remote modeling code requires `transformers==4.57.6`, install `flash-linear-attention==0.4.2`, `fla-core==0.4.2`, and `bfcl-eval==2026.3.23` with `--no-deps` so pip does not upgrade `transformers` to `5.x`.

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# Auto-locate this recipe directory whether launched from repo root or recipe folder
NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "open-schema-tool-router"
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

# Override with a local cached path if already downloaded (e.g., ModelScope cache)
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

```{code-cell} ipython3
# Uncomment on a fresh environment to install pinned dependencies:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install base deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")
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

### 6.2 Verify Frozen Data and Export Official BFCL v4 Exams

Verify the SHA-256 digests of the bundled `data/val.jsonl` and `data/heldout_test_eval.jsonl` splits (normalized to LF line endings so checks pass consistently on Linux, macOS, and Windows), then export the 1,240 Non-Live and 2,251 Sealed Live questions from official BFCL v4 data. Third-party BFCL files are not bundled in this repository; before running this step, rebuilding the dataset with `data/build_dataset.py`, or running official rescoring in Step 6.5, install `pip install --no-deps bfcl-eval==2026.3.23` or download the official benchmark from [UC Berkeley Gorilla BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) and set `BFCL_ROOT` (or pass `--bfcl-root`). Download the full 3,200-row `data/train.jsonl` from [GitHub Release (`open-schema-tool-router-v1`)](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1) or rebuild it deterministically with `data/build_dataset.py`.

```{code-cell} ipython3
EXPECTED_SHA = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))["sha256"]


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


for fn in ("val.jsonl", "heldout_test_eval.jsonl"):
    p = DATA_DIR / fn
    got = sha256_lf(p)
    assert got == EXPECTED_SHA[fn], f"SHA-256 mismatch on {fn}: {got}"
    print(f"[SHA OK] {fn:26s} {got[:16]}...")

TRAIN_FILE = DATA_DIR / "train.jsonl"
if TRAIN_FILE.exists():
    got_raw = hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()
    got_lf = sha256_lf(TRAIN_FILE)
    matched = EXPECTED_SHA["train.jsonl"] in (got_raw, got_lf)
    print(f"[Train ] Found {TRAIN_FILE} (sha256={got_lf[:16]}..., match_ref={matched})")
else:
    print(
        "[Train ] data/train.jsonl not found yet. Download from GitHub Release or build via:\n"
        f"  {PYTHON_BIN} {DATA_DIR / 'build_dataset.py'} --raw-cache-dir <raw_cache> --bfcl-root <bfcl_dir> --out-dir {DATA_DIR}"
    )

NONLIVE_CASES = WORK_DIR / "bfcl_v4_nonlive_1240.jsonl"
LIVE_CASES = WORK_DIR / "bfcl_v4_live_python_2251.jsonl"
HELDOUT_CASES = DATA_DIR / "heldout_test_eval.jsonl"

if not NONLIVE_CASES.exists() or not LIVE_CASES.exists():
    bfcl_source = os.environ.get("BFCL_ROOT", "")
    if not bfcl_source:
        import importlib.util

        spec = importlib.util.find_spec("bfcl_eval")
        if spec is None or not spec.origin:
            raise RuntimeError(
                "Official BFCL v4 package not found. Install it via `pip install --no-deps bfcl-eval==2026.3.23` "
                "or set BFCL_ROOT to a downloaded Gorilla BFCL directory."
            )
        bfcl_source = str(Path(spec.origin).resolve().parent / "data")
    run_stream(
        [
            PYTHON_BIN,
            EVAL_DIR / "bfcl_official_data.py",
            "--wheel", bfcl_source,
            "--extract-dir", WORK_DIR / "bfcl_extract",
            "--out-dir", WORK_DIR,
        ],
        "export official BFCL v4 exam files",
    )
else:
    print(f"[Exam  ] Ready: {NONLIVE_CASES.name}, {LIVE_CASES.name}")
```

+++

### 6.3 Evaluate the Unmodified Base Model

Run the unmodified `Ling-3.0-tiny` base model (`BF16 + FusedMoE`, `enable_thinking=False`) across all 3,891 cases and measure the `bs=1` latency baseline. `eval/eval_bfcl.py` supports resuming from checkpoints and automatically switches prompts longer than 2,500 tokens to `bs=1` to avoid OOM on 24GB GPUs.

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

### 6.4 Run Native BF16 LoRA Fine-Tuning

Training settings match [`train/train_config.yaml`](train/train_config.yaml): `r=32`, `lora_alpha=64`, 234 attention and shared-expert modules (21.65M trainable parameters, 0 routed experts, 0 router gates), 3,200 training samples × 2 epochs (400 steps, effective batch size 16, `lr=1e-4` cosine schedule), completion-only loss masking, and validation-driven checkpoint selection (best at step 300 with `val_loss=0.1161`, peak VRAM 17.61 GB).

```{code-cell} ipython3
assert TRAIN_FILE.exists(), f"Missing {TRAIN_FILE}. Please download from GitHub Release or build via data/build_dataset.py."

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

### 6.5 Evaluate Fine-Tuned Weights and Score with Official `bfcl-eval`

The evaluator merges the LoRA adapter into the base BF16 weights (`merge_and_unload()`) before applying FusedMoE to avoid runtime adapter overhead, then invokes `eval/official_bfcl_rescore.py` on CPU for official `bfcl-eval==2026.3.23` scoring (automatically locating the installed `bfcl_eval` package or the directory specified by `BFCL_ROOT`).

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

### 6.6 Standalone Inference Demo

Run [`infer.py`](infer.py) to compare Base and merged Fine-Tuned outputs side by side on single-tool typed extraction, parallel multi-tool calling, and irrelevance refusal:

```{code-cell} ipython3
# 1) Base model inference demo
run_stream([PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID], "Infer Demo (Base)")

# 2) Merged fine-tuned LoRA inference demo
if (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID, "--adapter", ADAPTER_DIR],
        "Infer Demo (Fine-Tuned)",
    )
```

+++

## 7. Typical Results

Results below come directly from [`results/eval_summary.json`](results/eval_summary.json) (scored by official `bfcl-eval==2026.3.23`, zero missing predictions across all 3,891 cases):

| Track & Metric (`bfcl-eval==2026.3.23`, 0 missing) | Base (`Ling-3.0-tiny`) | Fine-Tuned (`Surgical MoE LoRA`) | Gain |
| :--- | :---: | :---: | :---: |
| Track 1: Official BFCL v4 Non-Live AST (Python 4-cat unweighted) | 86.56% | 91.56% | +5.00% |
| `simple_python` (400) / `multiple` (200) | 88.75% / 89.50% | 94.25% / 94.50% | +5.50% / +5.00% |
| `parallel` (200) / `parallel_multiple` (200) | 85.50% / 82.50% | 88.50% / 89.00% | +3.00% / +6.50% |
| Track 1: Non-Live Irrelevance (240, official separate column) | 66.25% | 85.42% | +19.17% |
| Track 1: Non-Live Sample-Weighted Micro (1,240) | 82.98% | 90.81% | +7.83% |
| Track 3: Official BFCL v4 Sealed Live AST (4-cat weighted, 1,351) | 73.13% | 75.35% | +2.22% |
| Track 3: Live Irrelevance (884) / Live Relevance (16) | 74.89% / 68.75% | 78.96% / 81.25% | +4.07% / +12.50% |
| Track 3: Sealed Live Micro (2,251) | 73.79% | 76.81% | +3.02% |
| Track 2: Frozen Held-Out Overall / Irrelevance (400 unseen tools) | 64.75% / 53.33% | 74.25% / 79.17% | +9.50% / +25.84% |
| Non-Live `bs=1` Latency (merged 16-case probe: mean / p95) | 3.57s / 12.07s | 2.52s / 5.19s | -29.5% / -57.0% |

Run the cell below to print the archived summary directly from JSON:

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

Independent verification on an NVIDIA L4 (22GB) confirmed 5/5 exact greedy text parity for `fused_moe_patch.py` against unpatched eager inference (1.43× to 1.86× speedup) and replicated the accuracy gain on a 70-case evaluation suite (30 stratified held-out cases plus 40 zero-overlap synthetic adversarial and Chinese schema cases: 75.7% to 82.9% overall, with 26.5% lower mean latency).

+++

## 8. Troubleshooting and Further Exploration

### Lightweight Hardware Requirements

1. Minimum hardware for full-precision BF16 reproduction (`r=32`):
   - Inference requires ~14.71 GB static VRAM plus KV cache, fitting comfortably on 20GB to 24GB GPUs (NVIDIA A10 24GB, L4 22GB, RTX 3090/4090 24GB).
   - Training peaks at ~17.61 GB VRAM with gradient checkpointing, `paged_adamw_8bit`, and `masked_completion_lm_head`. On 22GB GPUs such as Colab L4, lower `--batch-size 2` and raise `--grad-accum 8` to keep effective batch size 16 with extra headroom.
2. Lighter hardware options (16GB GPUs or 16GB unified-memory Macs):
   - On 15GB to 16GB CUDA GPUs (such as T4), load the base model with 4-bit NF4 `bitsandbytes`, disable `fused_moe_patch` (which targets frozen BF16 buffers), and reduce to `--rank 8 --alpha 16 --batch-size 1 --grad-accum 16`.
   - On Apple Silicon Macs (≥ 16GB unified memory), merge the adapter via `merge_and_unload()` and convert to 4-bit MLX with `mlx_lm.convert --q-bits 4` for local inference, or refer to [mac-mlx-payment-lora.ipynb](../../mac-mlx-payment-lora.ipynb) for 4-bit MLX QLoRA training (`--q4 --lora-rank 8 --batch-size 1 --mini-bs 1`).

### Common Issues

- `ImportError: cannot import name 'PreTrainedConfig'` when importing `fla`: newer `flash-linear-attention` releases (0.6.x) pull `transformers 5.x`, which is incompatible with `Ling-3.0-tiny`. Run `pip uninstall -y transformers flash-linear-attention fla-core`, install `transformers==4.57.6`, then run `pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2`.
- Missing local path when loading the released adapter via `AutoPeftModelForCausalLM`: the released `adapter_config.json` points to the author's local cache path. Load `inclusionAI/Ling-3.0-tiny` explicitly first and attach the weights with `PeftModel.from_pretrained(base_model, adapter_dir)` as shown in `infer.py`.
- Older PyTorch builds without `torch._grouped_mm`: `train/fused_moe_patch.py` falls back to chunked `torch.bmm`, though PyTorch 2.13+ is recommended for full throughput.

### Further Exploration

- Add bilingual refusal and missing-parameter examples: mixing 300 to 500 Chinese irrelevance and clarification pairs into the training set eliminates English language drift on Chinese refusals and improves missing-argument handling.
- Tune the irrelevance ratio: lowering negative examples from 30% to 15%–20% can reduce mild over-refusal when production tool descriptions use different terminology from user queries.
- Extend to multi-turn tool execution: pair the router with `role="tool"` execution feedback turns to handle sequential tool chaining and error recovery.
