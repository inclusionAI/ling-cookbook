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

# Choosing Qwen3.8-27B reasoning effort with Ling-3.0-tiny

How much computation should a math question receive? [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) reads the English question. One forward pass estimates success probability and output length for each [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) strategy. The policy returns JSON and the solver runs just the chosen strategy.

The default `native` mode chooses among `off / low / medium / xhigh` with one user instruction and a 1,536-token cap. The Qwen template controls thinking and can change the input token count. The `extended` menu adds `compact`, a separate non-thinking control with a different prompt and a 96-token cap.

## Download the model and experiment data

- The [model bundle](https://github.com/luesther655-dotcom/ling-cookbook/releases/download/thinkbudget-v2.0/ThinkBudget-effort-model.zip) contains the attention LoRA adapter, prediction head, length calibration and inference scripts. Start with `MODEL.md` and download the base weights separately.
- The [full experiment bundle](https://github.com/luesther655-dotcom/ling-cookbook/releases/download/thinkbudget-v2.0/ThinkBudget-effort-full.zip) includes all 12 training runs, paired solver outputs, training and evaluation data, and the interactive report. From the extracted `ThinkBudget-effort` directory, run `python evaluate.py --check` with Python 3.12 to verify the results on CPU.

Choose either archive. Both extract to the same directory name. See [ThinkBudget v2.0](https://github.com/luesther655-dotcom/ling-cookbook/releases/tag/thinkbudget-v2.0) for release details.

## When routing helps

At a 64-token target, native routing used 68.80 output tokens on average and attained 77.93% accuracy. A question-independent mixture of fixed strategies at this realized cost reached 71.51%. The 6.42 percentage point gap has a paired 95% bootstrap interval of 3.54 to 9.42 points. These exploratory intervals condition on the observed batch assignments and recompute the fixed mixture for each resample, without a multiple-comparison correction.

If about 126 tokens are available on average, fixed low is a simpler choice on this test set. The table uses the default price of 0.05 and the native menu. Ling runs in batches of 16 except in the final row.

| Strategy | Correct / 512 | Accuracy | Mean output tokens | Mean utility |
|---|---:|---:|---:|---:|
| Fixed off | 220 | 42.97% | 4.70 | 0.4273 |
| Fixed low | 496 | 96.88% | 125.77 | 0.9059 |
| Fixed medium | 498 | 97.27% | 143.26 | 0.9010 |
| Fixed xhigh | 486 | 94.92% | 220.15 | 0.8391 |
| Word count | 497 | 97.07% | 133.35 | 0.9040 |
| Raw Ling | 489 | 95.51% | 141.11 | 0.8845 |
| Head only | 495 | 96.68% | 129.70 | 0.9019 |
| Shared expert LoRA | 495 | 96.68% | 129.60 | 0.9020 |
| **Attention LoRA** | **495** | **96.68%** | **129.75** | **0.9019** |
| Joint LoRA | 495 | 96.68% | 130.96 | 0.9013 |
| Attention LoRA, single requests | 494 | 96.48% | 130.47 | 0.8996 |

The four methods reached mean validation utilities of 0.82827, 0.83140, 0.83185 and 0.83165, selecting attention LoRA. The deployed seed 1221 checkpoint is from epoch 1. It trains 123,392 adapter and 15,370 head parameters. The four methods tie in correct count at the default price. The data do not establish an advantage over head-only training here. At a 64-token target, they solved 390, 392, 399 and 402 problems at different actual mean costs of 64.60, 65.21, 68.80 and 70.23.

Relative to raw Ling, batched attention LoRA solved six more problems with 8.05% fewer solver output tokens. Paired 95% intervals span −0.20 to 2.54 percentage points for accuracy and 0.0049 to 0.0299 for utility. The four strategies received 11, 270, 160 and 71 requests. Fixed low solved one more problem with 3.98 fewer tokens per question than default routing.

| Menu | Target | Actual mean | Accuracy | Cost-matched fixed mixture |
|---|---:|---:|---:|---:|
| Native | 48 | 53.17 | 70.90% | 64.55% |
| Native | 64 | 68.80 | 77.93% | 71.51% |
| Native | 96 | 98.81 | 89.65% | 84.87% |
| Native | 128 | 130.52 | 96.68% | 96.98% |
| Extended | 64 | 68.21 | 84.57% | 78.79% |
| Extended | 96 | 100.66 | 93.55% | 88.99% |

Ling reads an average of 156.97 tokens. After three warmups on one RTX A6000, single-request latency on 64 validation questions was 177 ms median and 191 ms p95. Batched and individual inference produced numerically different estimates and agreed on 458/512 default native decisions. Both CLIs encode one question at a time. See `serving` in the [metrics](reference/metrics.json) for that path.

## 1. Replay decisions on CPU

Run from the directory of this notebook using Python 3.12. `reference/routes.jsonl` contains test IDs, predictions and outcomes. `python quickcheck.py` checks both menus, seven prices and six batch budgets. `python -m unittest -v` exercises edge cases. Both checks use only the standard library. Run `python report.py` for an offline interactive dashboard in Chinese.

```{code-cell} ipython3
from pathlib import Path
from observe import read
from policy import decision, choose
from quickcheck import measure
rows = read(Path("reference/routes.jsonl"))
for price in (0.0, 0.05, 0.2, 0.4):
    ids = [choose(r["p"], r["tokens"], price) for r in rows]
    print(price, measure(rows, ids, price))
```

Maximize `predicted success − λ × predicted output tokens / 100`. At the default λ of 0.05, 100 extra tokens need a five percentage point increase in expected success. Break ties by lower cost and then menu order. The JSON lists all estimates, but only eligible strategies compete.

### Single-request example

For the new question below, Ling estimated 96.40% success and 89.45 tokens for low, versus 97.50% and 81.40 for medium. Utilities of 0.9192 and 0.9343 select medium. Qwen generated 96 tokens including 92 reasoning tokens and returned 12. The estimates guide decisions and carry no guarantee for any one question.

```{code-cell} ipython3
print(read(Path("examples.jsonl"))[0]["question"])
import json
plan = json.loads(Path("reference/plan.json").read_text())
answer = json.loads(Path("reference/answer.json").read_text())
print(plan["strategy"], plan["estimates"][plan["strategy"]])
print(answer)
```

Batch mode uses predictions alone. A binary search over prices and deterministic tie splitting target an upper bound on predicted mean cost. Discrete choices may leave slack and actual output can exceed the target. Requests below the cheapest predicted allocation fail explicitly.

```{code-cell} ipython3
from allocate import allocate
for target in (64, 96, 128):
    idx = allocate(rows, target)
    print(target, measure(rows, idx, 0.05))
```

## 2. Prepare data and environments

Use 1,200 training and 200 validation questions from the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) main training split. The [protocol](protocol.json) pins the data revision and seed. Shuffle the official test set, skip the first 512 questions used in v1 and take the next 512. The holdouts differ, so direct score differences across versions do not measure improvement. We collected fresh outcomes for the original training and validation questions.

Use an isolated Linux environment for Ling. Each training run used one RTX A6000. Review Ling’s custom model code before loading. The `--model` flag accepts a local model directory.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps fla-core==0.4.2 flash-linear-attention==0.4.2
python -c "import json; from huggingface_hub import snapshot_download; snapshot_download('openai/gsm8k', repo_type='dataset', revision=json.load(open('protocol.json'))['revision'], allow_patterns='main/*.parquet', local_dir='gsm8k')"
python observe.py --prepare gsm8k
```

Use a separate solver environment with vLLM 0.19.1, Transformers 5.24.1, BF16, greedy decoding and two-way tensor parallelism. We ran two pairs of L40S GPUs concurrently. Both shards can also run sequentially on one pair. Repeating a command resumes completed batches. Start in a fresh directory when changing the model, template or settings.

```bash
python -m pip install -r solver-requirements.txt
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_VISIBLE_DEVICES=0,1
python observe.py --shard 0
python observe.py --shard 1
```

Qwen sees the question and strategy instruction. The parser splits on `</think>` and counts that delimiter in the reasoning length. It discards reasoning text and leaves the answer empty for unfinished thinking. Final numbers must match exactly in decimal form. Compact equations require a `####` separator. Formatting errors count as failures and truncated generations retain their costs. Keep five observations per problem including all-wrong cases, giving 9,560 observations.

## 3. Train and select

Switch back to the Ling environment. All configurations use the same 1,536-to-10 linear head for five success probabilities and five lengths. Standardize features and lengths using training statistics. Optimize binary cross-entropy plus 0.15 times mean squared error on standardized length. Clip predicted lengths to the valid range for each strategy. Validation revealed underestimates for some expensive strategies. After comparing raw costs, flooring and two shrinkage weights, we used 75% prediction plus 25% training mean with a training tenth-percentile floor per strategy. Apply this adjustment after epoch selection to all four methods.

`head` freezes the backbone. Three alternatives add rank-8 LoRA with α=16 to block 24. `attention` adapts five MLA projections, `shared` adapts the gate, up and down projections of the shared expert, and `joint` adapts all eight. The MoE gate and routed experts remain frozen. Cache the first 23 blocks for training and check cosine agreement against a full forward pass. Deployment and reported evaluation use reloaded weights and full forward passes.

Run AdamW for six epochs with batches of 32. Learning rates are 0.001 for the head and 0.0003 for LoRA. Pick the epoch minimizing validation Brier score plus 0.03 times standardized length MSE. Select the method by mean native validation utility over three seeds and seven prices. Deploy seed 1221 by design. `selection.py` records selection and weight hashes before testing. Use a fresh copy when retraining to preserve existing results.

```bash
export CUDA_VISIBLE_DEVICES=0
python assemble.py --splits train val
python backbone.py
python experiment.py fit
python selection.py
python assemble.py --splits test
python experiment.py test
python serving.py
python benchmark.py
python evaluate.py
python evaluate.py --check
python report.py --metrics results/metrics.json
```

In the full bundle, `data` holds raw outcomes and labels, `bundles` holds 12 training runs and `predictions` holds validation and test estimates. `python evaluate.py --check` re-scores observations and verifies selection and stored metrics on CPU. The compact repository version checks final decisions with `quickcheck.py`.

## 4. Run new questions

Generate a plan in the Ling environment, then use the same question and plan in the Qwen environment. For batch allocation, provide a JSON Lines file with `id` and `question` on each line. Output plans retain input order.

```bash
q="A bakery makes 8 trays of 12 rolls each. It sells 36 rolls and packs the rest in bags of 5. How many bags does it fill?"
# Ling
python route.py "$q" > plan.json
python allocate.py examples.jsonl --budget 96 --output plans.jsonl
# Qwen, on two free GPUs
CUDA_VISIBLE_DEVICES=0,1 python solve.py "$q" --plan plan.json
```

## 5. Interpretation

The raw Ling control takes the highest last-position logit among eligible A–E tokens. The word-count baseline predicts costs and success from five training length bins. The fixed mixture uses test aggregates to find the best question-independent random mixture of two strategies within the observed mean cost. This retrospective comparison and the per-question oracle that sees all outcomes are diagnostic only.

Confidence intervals use 5,000 paired question resamples. Each strategy has one greedy observation per question. Results cover English GSM8K problems and this solver. Recalibrate after changes to inputs, decoding, template or model. Decode counts exclude Ling inference and Qwen prefill, so they do not establish end-to-end latency or monetary savings.

Codex assisted with collection, training, evaluation, tests and documentation. Labels come from programmatically comparing Qwen3.8-27B outputs against GSM8K references.
