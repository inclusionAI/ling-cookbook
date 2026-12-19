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

# One-Click ModelScope A10 Runner: Subagent Delegation & Context Isolation Router (`Ling-3.0-tiny`)

Upload the `subagent-delegation-router/` folder to **ModelScope Notebook (NVIDIA A10 24GB — or any 16GB+ CUDA GPU)**, open this notebook, and click **Run All**.

What this notebook runs end-to-end:
1. Installs pinned dependencies (`transformers==4.57.6`, `peft==0.18.1`, `flash-linear-attention==0.4.2 --no-deps`, `modelscope`).
2. Checks GPU VRAM and auto-selects `bf16` (≥20 GB, e.g., A10 24GB) or `4bit` (<20 GB, e.g., T4 16GB).
3. Builds & SHA-256 verifies the 16-domain zero-leakage dataset (`900 train / 120 val / 200 OOD test`).
4. Evaluates unmodified **Base `Ling-3.0-tiny`** on the 200-example OOD test set.
5. Runs **Surgical MoE LoRA fine-tuning** (`outputs/adapter/`, `results/training_summary.json`).
6. Evaluates the **Fine-Tuned LoRA adapter**, prints the side-by-side comparison table, and renders `results/comparison.png`.
7. Runs `infer.py` on `examples/*.json` and packages `outputs/adapter/` + `results/` into `subagent-delegation-router-release.tar.gz` ready to upload to ModelScope / Hugging Face / GitHub Release.

+++

## Step 1: Locate Workspace & Install Pinned Dependencies

```{code-cell} ipython3
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    for candidate in (
        NB_DIR / "subagent-delegation-router",
        NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "subagent-delegation-router",
    ):
        if (candidate / "train" / "train_lora.py").exists():
            NB_DIR = candidate
            break

assert (NB_DIR / "train" / "train_lora.py").exists(), (
    f"Could not locate train/train_lora.py from {Path.cwd()}. "
    "Please place this notebook inside the subagent-delegation-router/ directory."
)

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
OUT_DIR = NB_DIR / "outputs"
RES_DIR = NB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
MODEL_SOURCE = os.environ.get("LING_MODEL_SOURCE", "modelscope")
PRECISION = os.environ.get("LING_PRECISION", "auto")  # auto -> bf16 on A10 24GB, 4bit on T4 16GB
PYTHON_BIN = sys.executable

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def run_stream(cmd, desc=""):
    print(f"\n==================== {desc} ====================")
    print("$", " ".join(map(str, cmd)))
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


print(f"Working Recipe Dir : {NB_DIR}")
print(f"Model / Source     : {MODEL_ID} ({MODEL_SOURCE})")
print(f"Precision Mode     : {PRECISION}")
```

```{code-cell} ipython3
# Install pinned dependencies (keeping transformers==4.57.6 intact for Ling-3.0-tiny remote code)
run_stream(
    [PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"],
    "Install requirements.txt",
)
run_stream(
    [
        PYTHON_BIN,
        "-m",
        "pip",
        "install",
        "-q",
        "--no-deps",
        "flash-linear-attention==0.4.2",
        "fla-core==0.4.2",
    ],
    "Install flash-linear-attention 0.4.2 (--no-deps)",
)
run_stream(
    [
        PYTHON_BIN,
        "-c",
        (
            "import torch, transformers, peft, modelscope; "
            "vram = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0; "
            "print(f'PyTorch={torch.__version__} | Transformers={transformers.__version__} | PEFT={peft.__version__} | "
            "GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"} ({vram:.2f} GB)')"
        ),
    ],
    "Verify GPU & Library Versions",
)
```

+++

## Step 2: Build & Verify Zero-Leakage Dataset (`train/val/test`)

```{code-cell} ipython3
run_stream(
    [PYTHON_BIN, DATA_DIR / "build_dataset.py", "--out-dir", DATA_DIR, "--seed", "42"],
    "Build & Audit Dataset",
)
stats = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
print("\nDataset Split Counts:")
for name, info in stats["splits"].items():
    print(f"  - {name:5s}: {info['count']:4d} rows | {len(info['domains']):2d} domains | {info['unique_subagents']:2d} subagents")
print("Zero-Leakage Audit:", json.dumps(stats["zero_leakage_audit"], indent=2))
```

+++

## Step 3: Evaluate Base `Ling-3.0-tiny` on Held-Out OOD Test Set (n=200)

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
        "--latency-probe-n", "20",
    ],
    "Evaluate Base Model",
)
```

+++

## Step 4: Fine-Tune with Surgical MoE LoRA (`bf16` on 24GB A10 / `4bit` on 16GB T4)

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
    "Surgical MoE LoRA Training",
)
```

+++

## Step 5: Evaluate Fine-Tuned LoRA Adapter & Render Comparison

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
        "--latency-probe-n", "20",
    ],
    "Evaluate Fine-Tuned Adapter",
)
```

```{code-cell} ipython3
from IPython.display import Image, display

summary = json.loads((RES_DIR / "eval_summary.json").read_text(encoding="utf-8"))
b = summary["base"]["metrics"]["overall"]
f = summary["finetuned"]["metrics"]["overall"]

print("\n| Metric (OOD Test, n=200) | Base | Fine-Tuned | Delta |")
print("| :--- | :---: | :---: | :---: |")
for label, key in [
    ("Strict JSON Valid Rate", "json_valid_rate"),
    ("Route Action Accuracy", "route_action_accuracy"),
    ("Execution Mode Accuracy", "execution_mode_accuracy"),
    ("Target Subagent F1", "target_subagent_f1"),
    ("Hallucinated Subagent Rate (↓)", "hallucinated_subagent_rate"),
    ("Context Isolation F1", "context_isolation_f1"),
    ("Context Leakage Rate (↓)", "context_leakage_rate"),
    ("Sensitive Secret Leakage (↓)", "sensitive_leakage_rate"),
    ("**Strict Decision Match**", "strict_decision_match"),
]:
    bv, fv = b[key] * 100.0, f[key] * 100.0
    sign = "+" if (fv - bv) >= 0 else ""
    print(f"| {label} | {bv:.2f}% | {fv:.2f}% | {sign}{fv - bv:.2f}pp |")

chart_path = RES_DIR / "comparison.png"
if chart_path.exists():
    display(Image(filename=str(chart_path)))
```

+++

## Step 6: Run CLI Inference Demo & Package Adapter for Release Upload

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
    "Run Inference Demo on examples/*.json",
)
```

```{code-cell} ipython3
bundle_path = NB_DIR / "subagent-delegation-router-release.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    if (OUT_DIR / "adapter").exists():
        tar.add(OUT_DIR / "adapter", arcname="adapter")
    for fn in ("training_summary.json", "eval_summary.json", "comparison.png"):
        p = RES_DIR / fn
        if p.exists():
            tar.add(p, arcname=f"results/{fn}")
    if (DATA_DIR / "dataset_stats.json").exists():
        tar.add(DATA_DIR / "dataset_stats.json", arcname="data/dataset_stats.json")

size_mb = bundle_path.stat().st_size / (1024**2)
print(f"\n[Package] Created release bundle: {bundle_path} ({size_mb:.2f} MB)")
print("Upload `adapter/` to ModelScope / Hugging Face / GitHub Release, and copy `results/*` back into the PR branch.")
```
