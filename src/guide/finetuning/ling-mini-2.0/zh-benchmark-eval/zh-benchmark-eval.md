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

- Thanks to [@dengfuping](https://github.com/dengfuping) for providing this evaluation recipe.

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

# Chinese Benchmark Evaluation of Ling-mini-2.0 and Ling-mini-base-2.0: C-Eval, CMMLU and CMATH on a Single 46 GB GPU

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

This recipe evaluates the Ling-mini-2 family on Chinese benchmarks on a single 46 GB NVIDIA L20:

- [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) (instruct/chat): C-Eval, CMMLU and CMATH with the model's own chat template and deterministic greedy decoding.
- [Ling-mini-base-2.0](https://huggingface.co/inclusionAI/Ling-mini-base-2.0) (base): C-Eval and CMMLU with a log-likelihood protocol over choices A-D (`--protocol ll`), since a base model has no chat format.

Benchmarks:

- **C-Eval** (`ceval/ceval-exam`, `val` split, 52 subjects, 1,346 four-choice questions)
- **CMMLU** (`lmlmcat/cmmlu`, `test` split, 67 subjects, 11,582 four-choice questions)
- **CMATH** (`weitianwen/cmath`, `test` split, 1,098 elementary math word problems; this recipe reports a deterministic 200-problem sample by default)

`Ling-mini-2.0` is a 16.8B-total / 1.4B-active MoE model. Its BF16 weights occupy ~32.5 GB, so the whole evaluation fits on a single 46 GB NVIDIA L20 with `transformers` and `trust_remote_code=True`. No training, quantization, or tensor parallelism is required.

Measured results on one NVIDIA L20 (46 GB), BF16, `transformers==4.57.1`, model revision `a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab` (2026-12-21):

| Benchmark | Budget used in this run | Problems | Score |
| --- | --- | --- | --- |
| C-Eval | `mc_max_new_tokens=512` | 1,346 (all) | **71.69%** (965/1346) |
| CMMLU | `mc_max_new_tokens=512` | 11,582 (all) | **73.44%** (8506/11582) |
| CMATH | `max_new_tokens=512` | 200 (seed 1234 sample) | **92.50%** (185/200) |

CMATH by grade on the same 200-problem sample: grade 1 100% (36/36), grade 2 95.7% (44/46), grade 3 97.4% (37/38), grade 4 85.7% (18/21), grade 5 89.5% (17/19), grade 6 82.5% (33/40).

`Ling-mini-base-2.0` (pretrained base checkpoint, revision `1b53ca4c4059624a5ec48c84670ef0299dc5bd7c`, 2025-09-26) evaluated with the log-likelihood protocol (`--protocol ll`, `batch_size=1` on the shared L20):

| Benchmark | Protocol | Problems | Score |
| --- | --- | --- | --- |
| C-Eval | `--protocol ll` (A-D log-probability) | 1,346 (all) | **75.85%** (1021/1346, 155s) |
| CMMLU | `--protocol ll` (A-D log-probability) | 11,582 (all) | **76.72%** (8886/11582, 1232s) |

The base model has no chat template: the script scores the continuation `A`/`B`/`C`/`D` after `question ... 答案：` by log-probability and takes the argmax. This is a different protocol from the chat rows (greedy generation plus answer parsing), so the two tables document how each checkpoint is normally evaluated rather than a same-protocol ranking.

+++

## 2. Important Notes

- **Short answer budget undercounts verbose answers.** On 95%+ of C-Eval/CMMLU questions Ling-mini-2.0 replies with a single letter. A small number of math/physics questions trigger a full Markdown/LaTeX derivation instead. The C-Eval run with a 512-token budget scored 71.69%, versus 70.51% with a 16-token budget; CMMLU scored 73.44% with 512 tokens, versus 72.67% with 16 tokens (414 truncated or unparsed items at 16 tokens). Even at 512 tokens, 186 of 11,582 CMMLU items (1.6%) remain unparsed, mostly verbose derivations that never return a bare letter. The script defaults to `--mc-max-new-tokens 512` for fresh runs.
- **CMATH answer formatting matters.** The prompt asks the model to end with `#### 答案`, and Ling-mini-2.0 often takes it literally (`#### 答案：45`, `#### 答案\n18`, `#### 答案：**450年**`, `#### 答案：$ \frac{2}{5} $ 米`). The script parses `####` answer markers from last to first, unwraps `\boxed{}`/Markdown/LaTeX fractions, normalizes equivalent fractions (`4/10 == 2/5`), and handles a marker with a missing value (`#### 答案####`) by falling back to the last numeric expression before it. Of the 15 remaining failures in the 200-problem sample, 2 are wrong arithmetic and 13 are completions cut off by the 512-token budget before a final answer; without the parser improvements the same predictions scored 87.00% (174/200). Re-scoring saved completions with the improved parser is much cheaper than re-running generation.
- **Runtime is single-sequence generation bound.** On one L20, C-Eval with a 512-token budget takes about 23 minutes, CMMLU with a 512-token budget about 82 minutes, and the 200-problem CMATH sample about 22 minutes (~0.15 it/s). A 16-token CMMLU budget runs in about 50 minutes but truncates some verbose answers. Expect roughly 1.5 hours for all 1,098 CMATH problems. Use `--max-problems` and `--max-problems-cmath` for quick smoke runs. The base model log-likelihood runs are much faster: about 2.5 minutes for C-Eval and 20.5 minutes for CMMLU at batch size 1 on the same card.
- **The base checkpoint ships an MTP layer.** `Ling-mini-base-2.0`'s config sets `num_nextn_predict_layers: 1`, adding an unused multi-token-prediction layer (~1.7 GB). For next-token evaluation, create a local eval directory whose `config.json` sets `num_nextn_predict_layers` to `0` (symlink the remaining files from the downloaded checkpoint). The main transformer logits are unchanged, the unused layer is not loaded, and this avoids a device-mismatch error in the custom `eh_proj` path when the model is sharded across devices. On our shared L20 the base run used `--batch-size 1` to fit next to another service; a dedicated 46 GB card has room for larger batches.
- **These are local benchmark numbers, not official leaderboard submissions.** C-Eval `test` has no public labels locally; we report the `val` split. Prompt wording, decoding budget, and answer parsing are all fixed in `eval_zh_benchmarks.py` so the protocol is reproducible.

+++

## 3. Model and Environment

- **Models**: [inclusionAI/Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0), revision `a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab` (2026-09-24), BF16 safetensors (~32.5 GB across 4 shards); [inclusionAI/Ling-mini-base-2.0](https://huggingface.co/inclusionAI/Ling-mini-base-2.0), revision `1b53ca4c4059624a5ec48c84670ef0299dc5bd7c` (2025-09-26), BF16 safetensors (~34.2 GB including the MTP layer, ~32.5 GB without it).
- **Hardware**: 1× NVIDIA L20, 46 GB VRAM, CUDA 12.8, driver 570.86.10.
- **Software**: Python 3.10, PyTorch `2.9.1+cu128`, `transformers==4.57.1`, `tokenizers==0.22.2`, `accelerate==1.15.0`, `pyarrow>=21.0.0`.
- **Loading**: Ling-mini-2.0 ships custom `modeling_bailing_moe_v2.py` / `configuration_bailing_moe_v2.py`, so both the model and tokenizer are loaded with `trust_remote_code=True`. `transformers` 5.x is not required; 4.57.1 is pinned because it matches the repository code.
- **Dataset cache**: downloads go to `$LING_EVAL_CACHE` (default `~/.cache/ling-zh-eval`).

The companion script `eval_zh_benchmarks.py` and `requirements.txt` live next to this notebook.

+++

## 4. Protocol

- **C-Eval / CMMLU**: build a Chinese multiple-choice prompt with options bound to bare ASCII letters (`- choice=A`, ..., ending with `只回答正确选项的字母。`), wrap it as a single `user` message in the model's chat template (`add_generation_prompt=True`), and greedily decode. The parser first strips anything before `</think>` (for hybrid reasoning modes), then checks `\boxed{X}`, an explicit `答案/选项/answer` pattern, a leading letter, and finally a standalone letter.
- **CMATH**: use the Chinese prompt `请一步一步解答下面的数学题，并在最后一行用「#### 答案」的格式给出最终答案。` followed by the problem, greedily decode up to 512 new tokens, extract the answer from the last parseable `####` marker (optional `答案：` / `答案\n` label, `\boxed{...}`, Markdown bold, LaTeX or plain fractions), and compare numerically as exact fractions (`4/10 == 2/5`). If the model emitted an answer marker with no value (`#### 答案####`), the extractor falls back to the last numeric expression before the marker.
- **Base models (`--protocol ll`)**: build the completion prompt `question\nA. choice\n...\n答案：`, run one forward pass, and score the log-probability of the A/B/C/D continuations from the logits after `答案：`. If a tokenizer splits a letter into multiple tokens, the script sums their token log-probabilities; otherwise it reads the four single-token logits in one batched pass.
- **Sampling**: when `--max-problems` / `--max-problems-cmath` is set, indices are sampled with `random.Random(1234)` and sorted, so smoke runs are deterministic and spread over subjects.
- **Outputs**: `--output results.json` writes the summary JSON plus `results.json.predictions.jsonl` with per-problem gold answers, predictions, and raw completions for auditing.

+++

## 5. Setup

```{code-cell} ipython3
import os
import sys
import json
import subprocess
from pathlib import Path

import torch
import transformers
import accelerate

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("Transformers:", transformers.__version__, "| Accelerate:", accelerate.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          f"| {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")

# Auto-locate this recipe directory whether the notebook is opened from the repo root or the recipe folder.
RECIPE_DIR = Path.cwd()
if not (RECIPE_DIR / "eval_zh_benchmarks.py").exists():
    candidate = RECIPE_DIR / "guide" / "finetuning" / "ling-mini-2.0" / "zh-benchmark-eval"
    if (candidate / "eval_zh_benchmarks.py").exists():
        RECIPE_DIR = candidate
print("Recipe dir:", RECIPE_DIR)

# Uncomment on a fresh environment after installing a CUDA-matched PyTorch build:
# subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(RECIPE_DIR / "requirements.txt")], check=True)
```

+++

Download the model weights once (~32.5 GB). `hf download` resumes interrupted downloads and stores the revision in the local directory's metadata.

```{code-cell} ipython3
MODEL_DIR = Path(os.environ.get("MODEL_DIR", RECIPE_DIR / "models" / "Ling-mini-2.0"))
RESULTS_DIR = RECIPE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if not (MODEL_DIR / "config.json").exists():
    subprocess.run(
        ["hf", "download", "inclusionAI/Ling-mini-2.0", "--local-dir", str(MODEL_DIR)],
        check=True,
    )
print("Model directory:", MODEL_DIR)
```

+++

## 6. Run the Evaluation

A quick smoke run on 20 C-Eval problems and 20 CMATH problems (about two minutes after weights are loaded) validates the pipeline before the full benchmark:

```{code-cell} ipython3
subprocess.run(
    [
        sys.executable, str(RECIPE_DIR / "eval_zh_benchmarks.py"),
        "--model", str(MODEL_DIR),
        "--trust-remote-code",
        "--tasks", "ceval,cmath",
        "--max-problems", "20",
        "--max-problems-cmath", "20",
        "--output", str(RESULTS_DIR / "smoke.json"),
    ],
    cwd=str(RECIPE_DIR),
    check=True,
)
```

+++

Full C-Eval and CMMLU, plus the deterministic 200-problem CMATH sample used for the results table. All three table rows use the default 512-token budgets; a 16-token CMMLU budget is faster (~50 minutes) but truncates 414 verbose items and scores 72.67%.

```{code-cell} ipython3
subprocess.run(
    [
        sys.executable, str(RECIPE_DIR / "eval_zh_benchmarks.py"),
        "--model", str(MODEL_DIR),
        "--trust-remote-code",
        "--tasks", "ceval,cmmu,cmath",
        "--mc-max-new-tokens", "512",
        "--max-new-tokens", "512",
        "--max-problems-cmath", "200",
        "--output", str(RESULTS_DIR / "ling-mini-2.0-zh.json"),
    ],
    cwd=str(RECIPE_DIR),
    check=True,
)
```

+++

Base model evaluation with the log-likelihood protocol. Download `Ling-mini-base-2.0`, then build an eval directory that reuses its files but disables the unused MTP layer in `config.json`. Increase `--batch-size` on a dedicated GPU if memory allows.

```{code-cell} ipython3
BASE_MODEL_DIR = Path(os.environ.get("BASE_MODEL_DIR", RECIPE_DIR / "models" / "Ling-mini-base-2.0"))
BASE_EVAL_DIR = RECIPE_DIR / "models" / "Ling-mini-base-2.0-eval"
if not (BASE_MODEL_DIR / "config.json").exists():
    subprocess.run(
        ["hf", "download", "inclusionAI/Ling-mini-base-2.0", "--local-dir", str(BASE_MODEL_DIR)],
        check=True,
    )
BASE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
for item in BASE_MODEL_DIR.iterdir():
    if item.name in ("config.json", ".cache"):
        continue
    target = BASE_EVAL_DIR / item.name
    if not target.exists():
        target.symlink_to(item.resolve())
base_config = json.loads((BASE_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
base_config["num_nextn_predict_layers"] = 0
(BASE_EVAL_DIR / "config.json").write_text(json.dumps(base_config, indent=2), encoding="utf-8")

subprocess.run(
    [
        sys.executable, str(RECIPE_DIR / "eval_zh_benchmarks.py"),
        "--model", str(BASE_EVAL_DIR),
        "--trust-remote-code",
        "--protocol", "ll",
        "--tasks", "ceval,cmmu",
        "--device", "cuda:0",
        "--batch-size", "1",
        "--output", str(RESULTS_DIR / "ling-mini-base-2.0-ll.json"),
    ],
    cwd=str(RECIPE_DIR),
    check=True,
)
```

+++

## 7. Inspect Results

```{code-cell} ipython3
summary = json.loads((RESULTS_DIR / "ling-mini-2.0-zh.json").read_text(encoding="utf-8"))
for name, result in summary["results"].items():
    print(f"{name:6s} {100 * result['accuracy']:6.2f}%  ({result['correct']}/{result['num_problems']}, {result['elapsed_s']:.0f}s)")
    if "per_grade" in result:
        for grade, acc in result["per_grade"].items():
            print(f"  grade {grade}: {100 * acc:.1f}%")

# Audit a few predictions (wrong ones first) alongside the raw completions.
pred_path = RESULTS_DIR / "ling-mini-2.0-zh.json.predictions.jsonl"
predictions = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
wrong = [p for p in predictions if p.get("passed") == 0 or (p.get("predicted") != p.get("gold") and p.get("passed") is None)]
print(f"\n{len(wrong)} wrong/unparsed predictions out of {len(predictions)}; first 3:")
for p in wrong[:3]:
    print(p["task"], p["index"], "gold=", p["gold"], "pred=", p["predicted"], "| tail:", repr(p["completion"][-120:]))

base_summary_path = RESULTS_DIR / "ling-mini-base-2.0-ll.json"
if base_summary_path.exists():
    base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
    print("\nLing-mini-base-2.0 (protocol=ll):")
    for name, result in base_summary["results"].items():
        print(f"{name:6s} {100 * result['accuracy']:6.2f}%  ({result['correct']}/{result['num_problems']}, {result['elapsed_s']:.1f}s)")
```
