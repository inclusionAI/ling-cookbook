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

# Choosing a Qwen3.8-27B reasoning budget with Ling-3.0-tiny

For native thinking controls, last-block LoRA and a new holdout, see [ThinkBudget v2](effort/effort.ipynb). This first experiment compares prompt and output-length strategies.

[Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) sees only the math question and selects one of three strategies for [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). At serving time, append the selected instruction to the question and set the corresponding output limit. All three arms use greedy BF16 inference with internal thinking disabled. Both the prompt and the generation cap vary, so the comparison measures the combined strategy.

```{code-cell} ipython3
import json
from pathlib import Path
cfg = json.loads(Path("config.json").read_text())
for arm, (limit, instruction) in zip("ABC", cfg["budgets"]):
    print(arm, limit, instruction)
```

## Results and scope

On 512 test problems, value regression gave six fewer correct answers than always using the long strategy and reduced mean solver output by 49.00%. Routing also consumes 147.14 Ling input tokens on average plus a three-way decision. These figures measure solver decoding only.

| Policy | Correct | Accuracy | Mean output tokens | A / B / C |
|---|---:|---:|---:|---:|
| Direct | 173 | 33.79% | 3.42 | 512 / 0 / 0 |
| Compact | 406 | 79.30% | 65.71 | 0 / 512 / 0 |
| Long | 444 | 86.72% | 272.81 | 0 / 0 / 512 |
| Word count | 429 | 83.79% | 146.22 | 0 / 330 / 182 |
| Calibrated Ling | 405 | 79.10% | 68.35 | 0 / 506 / 6 |
| Calibrated classification LoRA | 406 | 79.30% | 71.46 | 0 / 499 / 13 |
| Value regression, exploratory | 438 | 85.55% | 139.13 | 5 / 329 / 178 |

Classification improved by one answer. Value regression was added after reviewing the first test results and reused the same split. Its 1.76 percentage point accuracy gain over word count had a paired 95% bootstrap interval of −0.59 to 4.10 points. Confirm on new data before generalizing. See [metrics](results/metrics.json) and [error analysis](results/audit.json).

With the full experiment bundle containing run/, use `python replay.py` for CPU-only verification. The steps below reproduce training. Collection used two L40S GPUs and training used one RTX A6000.

## 1. Prepare the questions

Work in this directory. Sample 1,200 training and 200 validation problems from the official [GSM8K](https://huggingface.co/datasets/openai/gsm8k) main training split and 512 problems from the test split. The seed, dataset revision and original row IDs make the split reproducible.

```bash
# Activate the Ling environment in this directory. Use Python 3.12.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps fla-core==0.4.2 flash-linear-attention==0.4.2
python -m unittest -v
python -c "import json; from huggingface_hub import snapshot_download; snapshot_download('openai/gsm8k', repo_type='dataset',revision=json.load(open('config.json'))['data_revision'], allow_patterns='main/*.parquet',local_dir='gsm8k')"
python collect.py --data gsm8k
```

## 2. Observe all three strategies

Use a separate environment. For local weights add `--model /path/to/Qwen3.8-27B`. Each completed batch is written to `run/arm{0,1,2}.jsonl`. Resume with the same settings. Use a fresh output directory when changing models, prompts or splits.

```bash
# Separate Python environment on two free 48 GB GPUs
python -m pip install vllm==0.19.1
VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0,1 python collect.py --tp 2
```

Score the final decimal number exactly. B and C require a final answer after `####`. Among correct attempts choose the one with the fewest generated tokens, breaking ties by arm index. Exclude all-wrong examples from supervised training and retain them in evaluation. A label describes a single greedy observation per strategy.

## 3. Train and reload the adapter

Cache the final real token's hidden vector from the frozen Ling backbone. Apply rank-8 LoRA to the output projection and compute cross-entropy over A, B and C only. Select the epoch by validation loss and save it in `run/adapter`. Review the model's custom code before loading.

```bash
# Switch back to the Ling environment on one free GPU.
python budget.py prepare
python router.py train
python router.py predict
python value_router.py train
python value_router.py predict
python budget.py evaluate
python audit.py
python value_router.py route --question "I have 25 apples, eat 3 and give away half of the remainder. How many apples do I have left?"
```

Value regression uses all 1,200 training questions, including failures. For each arm subtract 0.0005 per output token from the binary success indicator, then subtract the within-question mean. Fit ridge regression on frozen Ling features. Validation mean squared error selected a penalty of 3. Factor the change in the three output rows into a rank-at-most-three update stored in a rank-8 PEFT adapter. The intercept in routing.json is required. Only score the allowed tokens.

## 4. Interpret the replay

Compare raw scores (`base_raw`, `lora_raw`) and validation-calibrated scores (`base`, `lora`). Both models search the same A and B offsets relative to C. The validation objective subtracts 0.05 from accuracy per 100 generated tokens. Recalibrate if changing this trade-off. A length baseline tunes two word-count thresholds on validation. The hindsight oracle is an upper bound on accuracy.

```{code-cell} ipython3
import json
from pathlib import Path
report = json.loads(Path("run/metrics.json").read_text())
for name, row in report["scores"].items():
    print(name, row["hits"], "/", row["n"], round(row["decode"], 2), row["shares"])
```

The solver's output count (`decode`), input count (`prefill`) and router input count (`router_input`) are reported separately. Solver token savings alone cannot establish wall-clock speedups. Batch times describe collection throughput. See `run/audit.json` for error categories and paired 95% bootstrap intervals.

For an offline queue, rank questions by the expected arm index under the raw three-way softmax. Assign about 20%, 50% and 30% to A, B and C. Compare against sorting by word count at the same quotas. Equal arm counts can still yield different numbers of generated tokens.

With a shared maximum-score assignment at exact quotas of 102, 256 and 154, raw Ling scored 388 and the value adapter scored 404. The 95% interval for the difference was −0.39 to 6.64 percentage points.

## AI assistance

Codex helped implement collection, tuning, replay and unit tests. Qwen3.8-27B generated candidate answers. A deterministic scorer used the GSM8K reference answers to derive labels. The router never receives the reference answer.
