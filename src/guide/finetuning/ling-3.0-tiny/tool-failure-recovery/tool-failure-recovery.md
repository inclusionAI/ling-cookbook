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

# Agent tool failure recovery with Ling-3.0-tiny

XuJunhao · [@moumou-xu](https://github.com/moumou-xu) · [Open Source Camp #11](https://github.com/inclusionAI/ling-cookbook/issues/11)

A lookup fails because its date argument is invalid. If the user supplied a date, the agent can repair the argument. Otherwise it should ask for the date. The same error calls for two different actions.

This recipe fine-tunes Ling-3.0-tiny with BF16 LoRA on 1,536 synthetic Chinese examples. The model sees the argument, user input, error, retry budget and fallback availability. A simulator evaluates the resulting decisions on timeout episodes.

## 1. Inputs and actions

| Action | When to choose it |
|---|---|
| A Retry | Timeout with budget remaining |
| B Repair | Invalid date and a date supplied by the user |
| C Switch | Service retired or budget spent, with a fallback |
| D Ask | Invalid date and no date supplied by the user |
| E Stop and report | Service retired or budget spent, with no fallback |

Run the cells from this recipe directory. The first cell generates the data, runs the tests and verifies the recorded results with the Python 3.12 standard library.

```{code-cell} ipython3
import os
import subprocess
import sys
from pathlib import Path

def run(*args):
    subprocess.run([sys.executable, "-u", *args], check=True)

run("recovery.py")
run("-m", "unittest", "-q", "test_recovery")
run("verify.py")
```

## 2. Data splits

The [generator](recovery.py) creates 64 cases per tool and wording variant by crossing four date examples, two fallback states, two retry budgets and four scenarios (invalid date with or without a known value, retired service, timeout).

| Split | Tools | Phrasings per error | Examples |
|---|---:|---:|---:|
| Train | 8 | 3 | 1,536 |
| Validation | 2 | 1 | 128 |
| Test | 4 | 1 | 256 |

The splits use disjoint tool names and error messages. All tools share a date interface. Test inputs also change the field order and missing-value markers. The two examples below differ only in the date information the user provided.

```{code-cell} ipython3
from recovery import cases
from itertools import islice

for case in islice(cases("test"), 2):
    print(case.prompt(), "→", case.target())
```

## 3. Single-GPU environment

The run used Linux, Python 3.12, PyTorch 2.8.0+cu128 and native BF16. The server reported an RTX 4080 SUPER with 31.5 GiB visible. Peak allocated GPU memory during training was 14.90 GiB.

Install the dependencies in a fresh environment. Download the base model from [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) and point `MODEL` at the local snapshot. Inspect the model code and record the revision before loading it with remote code enabled. The original run recorded the model name and software versions only.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt modelscope==1.40.3
python -m pip check
export MODEL="$HOME/models/Ling-3.0-tiny"
modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir "$MODEL"
```

```{code-cell} ipython3
model = Path(os.environ.get("MODEL", "~/models/Ling-3.0-tiny")).expanduser()
out = Path("runs/trial")
assert (model / "config.json").is_file(), model

def experiment(mode, *args):
    run("run.py", mode, "--model", str(model), "--out", str(out), *args)
```

## 4. Training and inference

Run a single update and evaluate the base and rule-prompted models. The [training configuration](train_config.json) applies rank-8 LoRA with alpha 16 to attention projections, training 1,929,216 parameters with the base frozen. The loss is full-vocabulary cross-entropy on the next action letter. A microbatch of one with 16 accumulation steps gives 192 updates over two epochs.

To reuse the adapter, place `adapter_config.json` and `adapter_model.safetensors` under `runs/trial/adapter/` and skip to the single-example inference cell.

```{code-cell} ipython3
if not (out / "adapter").exists():
    experiment("smoke")
    experiment("baseline", "--split", "dev")
    experiment("train", "--epochs", "2", "--seed", "42")
```

**Single-example inference**　The tide lookup received an invalid date and the user supplied no date. The recorded prediction is D (ask). The script appends the choices, disables thinking and selects the highest-scoring next token among A through E.

```{code-cell} ipython3
query = ("查潮汐返回「无法将输入转换为日历日期」。可替代服务：无。"
         "调用日期=N/A（需 YYYY-MM-DD），用户提供的信息：未指定日期。还允许原样再试 0 次。")
experiment("infer", "--query", query)
```

## 5. Compare three conditions

The base and LoRA models receive identical prompts. The prompted baseline adds the decision rules to the base model's input. Each evaluation writes three JSON files with predictions and timeout traces to the output directory.

```{code-cell} ipython3
experiment("eval", "--split", "dev")
experiment("eval", "--split", "test")
```

| Metric | Base | Rule prompt | LoRA |
|---|---:|---:|---:|
| Validation action accuracy | 46.09% | 50.78% | 99.22% |
| Test action accuracy | 26.95% | 35.55% | **56.25%** |
| Test macro-F1 | 0.206 | 0.346 | **0.497** |
| Successful timeout episodes | 48/64 | 45/64 | 48/64 |
| Retry requested after budget exhaustion | 11/64 | 17/64 | **0/64** |
| Mean tool calls | 2.02 | 2.20 | 2.06 |

**First action.** LoRA answered 144 of 256 test cases correctly, a net gain of 75 over the base model. Asking for missing dates accounted for 56 of those gains. Validation accuracy exceeded test accuracy by 42.97 percentage points under several simultaneous input changes.

**Timeout recovery.** Each of 32 initial timeout states with a retry available runs once with a transient failure and once with a persistent failure. A retry resolves the transient case. Persistent failures require a fallback, unavailable in 16 episodes. Base and LoRA recovered all 48 recoverable episodes. The simulator blocks excess retries and counts the initial failed call.

**Failure case.** LoRA repaired 10 of 64 malformed dates when the user supplied a date. In one tide lookup, the argument was N/A, the user provided 2026-12-01, and there was no fallback. With zero retries left, LoRA chose B. Allowing one retry changed its answer to A. Inspect the pair in the [recorded predictions](results/predictions.csv) alongside the [summary metrics](results/metrics.csv).

```{code-cell} ipython3
import csv

with open("results/predictions.csv", encoding="utf-8") as f:
    test = [row for row in csv.DictReader(f) if row["split"] == "test"]
for i, case in enumerate(cases("test")):
    if i in (1, 5):
        print(case.prompt(), "expected", test[i]["expected"], "LoRA", test[i]["lora"])
```
