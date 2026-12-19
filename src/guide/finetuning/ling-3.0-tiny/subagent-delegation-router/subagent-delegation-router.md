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

# Subagent Delegation & Context Isolation Router: Single-GPU BF16 LoRA / 4-bit QLoRA Fine-Tuning for Ling-3.0-tiny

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

In production multi-agent frameworks, the top-level orchestrator must decide on every user turn whether to answer directly, ask a clarifying question, delegate a scoped subtask to one specialist subagent, fan out across multiple subagents (either concurrently in parallel or sequentially when stages depend on each other), or hand off full session ownership to an escalation desk — **while enforcing least-privilege context isolation** so API keys, credentials, unrelated PII, and noisy workspace notes never leak into subagent prompts.

Operating in low-latency non-thinking mode (`enable_thinking=False`), this recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.9B total / 1.3B active MoE) on a single GPU to emit a strict JSON routing decision:

```json
{
  "route_action": "direct_reply | delegate_single | parallel_fanout | handoff | ask_clarify",
  "execution_mode": "none | single | parallel | sequential",
  "targets": [
    {
      "subagent": "<exact name from available_subagents>",
      "task_brief": "<focused self-contained subtask instruction>",
      "context_keys": ["<only minimal necessary context item IDs from context_items>"]
    }
  ],
  "clarification_question": "<non-empty string only when route_action == ask_clarify, else null>"
}
```

Key engineering highlights:

- **Zero-overlap Out-of-Distribution (OOD) benchmark**: 1,220 deterministic bilingual (50% EN / 50% ZH) examples partitioned across **16 strictly disjoint domains** — 10 training domains (900 rows, 50 subagents), 2 held-out validation domains (120 rows, 10 subagents), and 4 strictly held-out OOD test domains (200 rows, 20 unseen subagents).
- **Single-GPU Surgical MoE LoRA**: Supports native **BF16 LoRA** on 24GB GPUs (NVIDIA A10 / RTX 4090 / L4) using pure-PyTorch `torch._grouped_mm` Fused MoE + Masked Completion-Only LM Head, AND **4-bit NF4 QLoRA** on 16GB GPUs (T4 / P100) via `--precision 4bit` (or `--precision auto`).
- **ModelScope & Hugging Face ready**: Defaults to `--source modelscope` for fast domestic downloads on ModelScope Notebooks and also supports `--source huggingface`.

+++

## 2. Benchmark Results (Base vs Fine-Tuned)

Measured end-to-end on a single **ModelScope NVIDIA A10 (22.3 GiB VRAM)** in native **BF16** (3 epochs / 171 steps, 10.8M trainable LoRA params = `1.13%`, peak training VRAM **`19.61 GB`**, training time **`32.4 min`**, best validation loss **`0.0032`** at step 150) over the strictly held-out OOD test split (**4 unseen domains, 20 unseen subagents, `n=200`, 100 EN / 100 ZH**):

| Metric (Held-Out OOD Test Set, n=200) | Base (`Ling-3.0-tiny`) | Fine-Tuned (Surgical MoE LoRA) | Delta |
| :--- | :---: | :---: | :---: |
| Strict JSON Valid Rate | 90.00% | **100.00%** | **+10.00 pp** |
| Route Action Accuracy (5-class) | 73.00% | **100.00%** | **+27.00 pp** |
| Execution Mode Accuracy (4-class) | 72.50% | **100.00%** | **+27.50 pp** |
| Target Subagent F1 | 75.43% | **96.00%** | **+20.57 pp** |
| Hallucinated Subagent Rate (↓) | 0.00% | **0.00%** | 0.00 pp |
| Context Isolation F1 (pair-level) | 69.18% | **96.00%** | **+26.82 pp** |
| Context Leakage Rate (↓) | 15.50% | **0.00%** | **-15.50 pp** |
| Sensitive Secret Leakage Rate (↓) | 13.00% (26 leaks) | **0.00%** (0 leaks) | **-13.00 pp** |
| Zero-Leakage Rate | 84.50% | **100.00%** | **+15.50 pp** |
| **Strict Decision Match (All Fields)** | **51.00%** | **96.00%** | **+45.00 pp** |
| Mean `bs=1` Latency (ms/req, n=20) | 7,844 ms (145.3 tok) | **4,242 ms (91.9 tok)** | **-45.9% (1.85× faster)** |
| Throughput (`bs=1`, tok/s) | 19.32 tok/s | **20.63 tok/s** | **+6.8%** |

![Base vs Fine-Tuned Comparison](results/comparison.png)

### Per-Action & Bilingual Breakdown (Strict Decision Match, n=200)

| Slice | Count | Base | Fine-Tuned | Delta | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `direct_reply` | 40 | 92.50% | **100.00%** | +7.50 pp | Base already handles direct QA well; LoRA eliminates remaining schema errors |
| `delegate_single` | 40 | 45.00% | **80.00%** | +35.00 pp | All 8 remaining OOD errors occur on Chinese single-target boundary ambiguity (still 0% leakage) |
| `parallel_fanout` | 40 | 57.50% | **100.00%** | +42.50 pp | Base leaks context (12.5%) & confuses parallel vs sequential mode |
| `handoff` | 40 | 60.00% | **100.00%** | +40.00 pp | Base leaks sensitive/irrelevant context on 35.0% of handoffs; LoRA drops leakage to 0.0% |
| `ask_clarify` | 40 | 0.00% | **100.00%** | +100.00 pp | Base over-delegates ambiguous requests instead of asking a clarifying question |
| English (`en`) / Chinese (`zh`) | 100 / 100 | 54.00% / 48.00% | **100.00% / 92.00%** | +46.00 / +44.00 pp | Uniform 96.00% strict match across all 4 unseen OOD domains (`browser_desktop_rpa`, `healthcare_clinic_ops`, `media_content_studio`, `supply_chain_logistics`) |

| Asset | Link / Path |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (ModelScope)](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) / [Hugging Face](https://huggingface.co/inclusionAI/Ling-3.0-tiny) |
| Fine-Tuned LoRA Adapter (41 MB) | [GitHub Release (`subagent-delegation-router-lora-v1`)](https://github.com/ahengLLL/ling-cookbook/releases/tag/subagent-delegation-router-lora-v1) |
| Dataset & Zero-Leakage Audit | [`data/build_dataset.py`](data/build_dataset.py), [`data/dataset_stats.json`](data/dataset_stats.json) |
| Evaluation & Training Summaries | [`results/eval_summary.json`](results/eval_summary.json), [`results/training_summary.json`](results/training_summary.json), [`results/comparison.png`](results/comparison.png) |

+++

## 3. Model Architecture & Single-GPU MoE Optimization

`Ling-3.0-tiny` (`BailingMoeV3ForCausalLM`, 7.9B total / 1.3B active) combines 1 dense MLP layer, 23 sparse MoE layers (128 routed experts Top-8 + 1 shared expert), hybrid KDA/MLA attention, and a 157,184-token vocabulary. This recipe applies three targeted optimizations in [`train/fused_moe_patch.py`](train/fused_moe_patch.py) and [`train/train_lora.py`](train/train_lora.py):

1. **Zero-CPU-Sync Fused MoE (`bf16` mode)**: Packs the 128 frozen routed experts per MoE layer into contiguous 3D BF16 buffers (`w_gate_up`, `w_down`) executed via `torch._grouped_mm` (with automatic chunked `bmm` fallback), eliminating thousands of GPU→CPU syncs per step with 0 MB extra weight memory.
2. **Masked Completion-Only LM Head (`bf16` & `4bit`)**: Projects the 157,184-vocab `lm_head` only on supervised assistant completion tokens (`labels != -100`) during training and only on the last token (`logits_to_keep=1`) during decoding, slashing peak logits VRAM from ~3–5 GB to <0.2 GB.
3. **Surgical MoE LoRA Isolation**: Attaches LoRA (`r=16, lora_alpha=32`) exclusively to the 234 non-routed linear projections (KDA/MLA attention + shared experts + layer-0 dense MLP) and asserts **0 routed experts** and **0 router gates** are modified, preventing sparse routing collapse on 900-example SFT datasets.

+++

## 4. Hardware and Software Requirements

| Item | Native BF16 LoRA (Recommended) | 4-bit NF4 QLoRA (Lightweight) |
| :--- | :--- | :--- |
| GPU | Single 24GB GPU (NVIDIA A10 / RTX 4090 / L4) | Single 16GB GPU (NVIDIA T4 / P100) |
| Command Flag | `--precision bf16` (or `--precision auto`) | `--precision 4bit` (or `--precision auto`) |
| Training Peak VRAM | `19.61 GB` (measured on NVIDIA A10 22.3 GiB, 32.4 min) | `~9–11 GB` |
| Software Stack | Python 3.10–3.12, PyTorch ≥ 2.5, `transformers==4.57.6`, `peft==0.18.1`, `flash-linear-attention==0.4.2` (`--no-deps`) | Same + `bitsandbytes>=0.45.0` |

> **Important Version Pin**: `Ling-3.0-tiny` remote modeling code requires `transformers==4.57.6`. Always install `flash-linear-attention==0.4.2` and `fla-core==0.4.2` with `--no-deps` so `pip` does not upgrade `transformers` to `5.x`.

+++

## 5. Step-by-Step Execution

### 5.1 Environment Initialization

```{code-cell} ipython3
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "subagent-delegation-router"
    if (cand / "train" / "train_lora.py").exists():
        NB_DIR = cand

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
OUT_DIR = NB_DIR / "outputs"
RES_DIR = NB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
MODEL_SOURCE = os.environ.get("LING_MODEL_SOURCE", "modelscope")  # modelscope | huggingface
PRECISION = os.environ.get("LING_PRECISION", "auto")              # auto | bf16 | 4bit
PYTHON_BIN = sys.executable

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
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Step [{desc}] failed with exit code {rc}")


print(f"Recipe Dir : {NB_DIR}")
print(f"Model ID   : {MODEL_ID} (source={MODEL_SOURCE}, precision={PRECISION})")
```

```{code-cell} ipython3
# Uncomment on a fresh cloud notebook to install pinned dependencies:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install requirements")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")

run_stream(
    [
        PYTHON_BIN,
        "-c",
        (
            "import torch, transformers, peft; "
            "print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, "
            "'| PEFT:', peft.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
        ),
    ],
    "verify environment",
)
```

+++

### 5.2 Build & Audit the Zero-Leakage Dataset

```{code-cell} ipython3
run_stream([PYTHON_BIN, DATA_DIR / "build_dataset.py", "--out-dir", DATA_DIR, "--seed", "42"], "build dataset")
stats = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
print("Zero-leakage audit:", json.dumps(stats["zero_leakage_audit"], indent=2))
```

+++

### 5.3 Evaluate Base `Ling-3.0-tiny` on OOD Test Split

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "evaluate.py",
        "--mode", "base",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--test-file", DATA_DIR / "test.jsonl",
        "--out-dir", OUT_DIR,
        "--results-dir", RES_DIR,
        "--batch-size", "4",
    ],
    "evaluate base model",
)
```

+++

### 5.4 Run Surgical MoE LoRA Fine-Tuning

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        TRAIN_DIR / "train_lora.py",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--train-file", DATA_DIR / "train.jsonl",
        "--val-file", DATA_DIR / "val.jsonl",
        "--out-dir", OUT_DIR,
        "--summary-path", RES_DIR / "training_summary.json",
    ],
    "train surgical MoE LoRA",
)
```

+++

### 5.5 Evaluate Fine-Tuned Adapter & Compare Side-by-Side

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "evaluate.py",
        "--mode", "finetuned",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--adapter", OUT_DIR / "adapter",
        "--test-file", DATA_DIR / "test.jsonl",
        "--out-dir", OUT_DIR,
        "--results-dir", RES_DIR,
        "--batch-size", "4",
    ],
    "evaluate fine-tuned adapter",
)
```

```{code-cell} ipython3
from IPython.display import Image, display

chart = RES_DIR / "comparison.png"
if chart.exists():
    display(Image(filename=str(chart)))
```

+++

### 5.6 Interactive Inference Demo

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        NB_DIR / "infer.py",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--adapter", OUT_DIR / "adapter",
    ],
    "inference demo on examples/*.json",
)
```

+++

## 6. AI Usage Strategy Report (`ling-cookbook#11`)

- **Architecture Research & Code Synthesis**: Used an AI coding assistant to survey merged `ling-cookbook` recipes (`open-schema-tool-router` and `traceable-dialogue-memory`), adopt the `transformers==4.57.6` + `flash-linear-attention==0.4.2 --no-deps` pin, adapt the `torch._grouped_mm` Fused MoE + Masked Completion-Only LM-Head patch for 24GB BF16 / 16GB 4-bit portability, and scaffold the deterministic 16-domain bilingual data generator (`data/domain_catalog.py`, `data/build_dataset.py`) with strictly disjoint OOD test splits and runtime-clean context inputs.
- **Debugging Real Cloud Pitfalls & Verification**: While running on ModelScope A10 (PyTorch 2.13 / CUDA 13.0), `modelscope.snapshot_download` fetched 43/44 files cleanly but timed out repeatedly on the final 814 KB `model.safetensors.index.json`; rather than retrying blindly, we inspected the local `snapshots/master/` shards with `safetensors.safe_open` to reconstruct the exact 9,283-tensor index locally in <1 second and ran the full base eval → 171-step BF16 LoRA training → fine-tuned eval pipeline unattended. All reported numbers come verbatim from `results/eval_summary.json` and `results/training_summary.json`, and the remaining 8 Chinese `delegate_single` mismatches are reported transparently in the error breakdown.
