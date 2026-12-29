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

- Thanks to [@123456789532](https://github.com/123456789532) for contributing this fine-tuning recipe.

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

# Campus Notices to Calendar JSON: BF16 LoRA Fine-Tuning of Ling-3.0-tiny on a Colab L4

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
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square" alt="ModelScope" /></a>
  </td>
</table>

<br><br>

+++

## 1. What This Task Does

Class groups, student clubs and academic offices in China send a steady stream of chat notices: "Thursday next week at 20:15, the LLM salon moves from Room 602 to Room 502", "Term papers are due before 11:00 next Sunday", "It's getting cold, keep warm everyone". This recipe turns such messy Chinese notices into one strict JSON object that can go straight into a calendar:

```json
{"is_event": true, "title": "大模型应用技术沙龙", "event_type": "lecture", "start_time": "2027-04-29T20:15", "end_time": null, "location": "综合楼502", "action_required": null}
```

The hard part is not producing JSON. It is three things:

- **Relative time resolution**: "next Thursday", "the day after tomorrow" and "Saturday evening" must be converted to absolute dates from the time the notice was sent, across week, month and year boundaries.
- **Null for missing fields**: if the notice gives no end time, location or requirement, the output must be `null`, never an invented value.
- **Rejecting non-events**: small talk, cancellations, holiday notices and reminders without a concrete date must all become `is_event: false`.

The recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) with **BF16 LoRA** (no quantization) on one Google Colab L4 (22GB); 195 training steps take about 2.3 hours. On a 150-item synthetic test set, the share of events with both start and end time correct rises from 0.591 (Base 3-shot) to 0.969, and the share with all 7 fields correct rises from 0.433 to 0.933. On 26 anonymized real notices, start + end time correct rises from 0.579 to 0.842 and the rejection rate for non-events from 0.429 to 1.000.

+++

## 2. Notes

- This is **single-event extraction**: one notice yields one calendar entry. Notices with several events, or notices that only make sense with chat context ("same as above", "time to be announced"), are out of scope.
- Times can still be wrong: about 3% of the events in the synthetic test set, and 3 of the 19 events in the real notices, get a wrong start or end time (see Section 7). In a real application, ask the user to confirm before writing it into a calendar; you can also turn on the rule-based check `--check-time` described in Step 7.
- **The date-table format in the input must match the one the adapter was trained with.** The current default matches Release `v1.1`; with the older `v1.0`, add `--calendar grid` at inference.
- The real-notice test set has only 26 items. It checks whether the conclusions from synthetic data hold on real data, and its numbers are noisy (one item is about 4 percentage points).
- **Load the model with `attn_implementation="eager"`.** The default sdpa path makes the model's MLA attention layers bidirectional, so training peeks at the answer. See Section 8.

+++

## 3. Model and Fine-Tuning Framework

| Item | Details |
| :--- | :--- |
| Base model | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.9B total parameters, 1.3B active per token), model code pinned to revision `9a98e35fe1c9ee255f78dd64771c7ae15a799481` |
| Architecture | 24 hybrid-attention layers: in every 4 layers, 3 use KDA linear attention and layers 3/7/11/15/19/23 use MLA; layer 0 has a dense MLP, the rest are MoE |
| Framework | the built-in `Trainer` of `transformers==4.57.6` + `peft==0.22.0` + `flash-linear-attention==0.5.2`; no TRL |
| Precision | BF16 loading and training, no quantization (about 15.8GB for the base model) |
| LoRA | `r=16, lora_alpha=32, lora_dropout=0.05` on all projections of both attention types (KDA `q/k/v/o_proj`; MLA `q_a/q_b/kv_a_proj_with_mqa/kv_b_proj/dense`): 102 modules, 5.61M trainable parameters (0.071%); gates and routed experts are not trained |
| Data and results | [`data/`](data/) (800 + 240 train / 100 + 140 validation / 150 + 140 synthetic test / 26 real test), [`results/`](results/) (metrics, per-item predictions, training log) |
| Released adapter and data | LoRA adapter: [GitHub Release `v1.1`](https://github.com/123456789532/notice-to-calendar-lora/releases/tag/v1.1) (`notice-to-calendar-lora-adapter.zip`, about 21MB); the datasets and test sets are this directory's [`data/`](data/) |

Why BF16 LoRA instead of 4-bit QLoRA: measured on an L4, BF16 trains about 2x faster than 4-bit (1.99 vs 4.18 s per sample) and generates about 2.3x faster, and training and evaluation share the same unquantized base model, which keeps the comparison clean. If memory is short you can fall back to QLoRA (see Section 8).

+++

## 4. Hardware Requirements

| Item | Configuration and measured time |
| :--- | :--- |
| GPU | Google Colab NVIDIA L4 (22GB). The longest training sample has 782 tokens; bs=4 passes the memory test in Step 4 (at least 1.5GB to spare) |
| Training | 3 epochs, 195 steps, about 2.3 hours (about 43 s per step; the first 1–2 steps include Triton compilation and are slower) |
| Evaluation | greedy generation one item at a time, about 9 s per item; 3 modes × 176 items take about 1.3 hours |
| No GPU | all metrics can be recomputed from `results/predictions_*.jsonl` (Section 6, Step 3) |
| Inference only | after Step 1, jump straight to Step 7, which downloads the released adapter; about 10 minutes |

Run the notebook top to bottom in Colab with the **L4 GPU** runtime. Every step can be re-run after a disconnect and continues where it stopped.

+++

## 5. Task Analysis

### Input and output format

The user message has three parts: the reference time with its weekday (when the notice was sent), a "this week + next week" date table derived deterministically from the reference time (one line per day), and the notice text:

```text
reference_time: 2027-04-19T11:11 周一
calendar:
本周一/周一/今天=2027-04-19
本周二/周二/明天=2027-04-20
本周三/周三/后天=2027-04-21
本周四/周四/大后天=2027-04-22
本周五/周五=2027-04-23
本周六/周六=2027-04-24
本周日/周日=2027-04-25
下周一=2027-04-26
下周二=2027-04-27
下周三=2027-04-28
下周四=2027-04-29
下周五=2027-04-30
下周六=2027-05-01
下周日=2027-05-02
notice_text: 大家好，通知一下，大模型应用技术沙龙的时间是下礼拜四 20:15，地点由研究生楼602改为综合楼502，请大家注意。
```

The date table turns "what date is next Thursday" from mental arithmetic into a lookup: the left side of `=` lists the expressions a notice may use, the right side is the full date, and the model only has to find the expression and copy the date. A bare "周X" appears only on the nearest such day on or after the reference date, consistent with the rules below. The table is computed from `reference_time` alone, so a real application can produce it too and no extra information is added. Section 7 compares the three input formats that were tried.

The output is a single JSON object with 7 keys and no explanation or code fence:

| Key | Values |
| :--- | :--- |
| `is_event` | `true` / `false`. When `false`, every other field is `null` |
| `title` | the event name as written in the notice |
| `event_type` | `meeting`, `deadline` (submission due), `lecture` (talk / sharing session), `exam` (exam / defense), `activity` (sports, clubs, volunteering, contests), `other` (any other calendar item) |
| `start_time` / `end_time` | `YYYY-MM-DDTHH:MM`; `YYYY-MM-DD` when only a date or only "morning / evening" is given; `null` if not mentioned |
| `location` | the place, including online meeting IDs; `null` if not mentioned |
| `action_required` | what participants must do ("scan to register", "bring your student ID"); `null` if not mentioned |

Training, evaluation and inference share one system prompt (`SYS_PROMPT` in [`common.py`](common.py)). The chat template is rendered with thinking disabled (`enable_thinking=False`), and the supervised target is the JSON followed by the end token `<|role_end|>`.

### Disambiguation rules

Ground truth for the synthetic data is computed by a program, so the rules must be unambiguous. They are also written into the system prompt:

| Case | Rule |
| :--- | :--- |
| A week | Monday to Sunday |
| "本周X" (this week's X) | day X of the calendar week containing the reference date |
| "下周X" (next week's X) | day X of the following calendar week (on a Monday, "next Wednesday" is not two days later) |
| bare "周X" | the nearest day X on or after the reference date |
| "明天 / 后天 / 大后天" | reference date +1 / +2 / +3 days |
| a date without a year ("January 5") | the nearest such date after the reference date |
| only morning / afternoon / evening, no clock time | output the date only, never invent a time |
| "submit before X" / "deadline" | `event_type=deadline`, the deadline goes into `end_time`, `start_time=null` |
| a duration is given ("about an hour") | `end_time = start_time + duration` |
| time or place is changed | output only the new value |
| cancellations, holidays, small talk, forwarded news, reminders with no concrete date | `is_event=false` |

### Building the dataset

The training, validation and synthetic test sets are built "in reverse": a program generates the ground truth, an LLM rewrites it into a natural notice, and a program checks the result.

1. **Programmatic ground truth** ([`data/build_skeletons.py`](data/build_skeletons.py), [`data/time_rules.py`](data/time_rules.py)): random reference times, event slots and time expressions (such as "下礼拜四 20:15") are generated and resolved to absolute times by the rules above; an independently written solver cross-checks every item.
2. **LLM rewriting** ([`data/paraphrase_llm.py`](data/paraphrase_llm.py), Ling-3.0-flash through an OpenAI-compatible API): slots are rewritten as group-chat, academic-office and other styles of notice. Time expressions, locations and requirements must be kept verbatim; greetings, emoji and unrelated chatter may be added.
3. **Automatic checks** ([`data/checks.py`](data/checks.py), [`data/validate_and_split.py`](data/validate_and_split.py), [`data/audit.py`](data/audit.py)): valid schema; the time expression, location and requirement appear verbatim in the notice; no extra times or places; no time words in negatives; failing items fall back to templates or are dropped.
4. **Leakage control**: reference dates are 2025-08-25 to 2026-07-15 for train / validation and 2026-08-25 to 2027-07-15 for test. Templates, greetings, chatter material and rewriting styles are split into disjoint groups A and B (A for train / validation, B for test). Training items with 5-gram Jaccard ≥ 0.8 to any validation or test item are removed.
5. **Human review**: all 150 synthetic test items were reviewed by hand, 150/150 correct ([`data/review_test_result.json`](data/review_test_result.json)).
6. **Date-focused data** ([`data/build_run4.py`](data/build_run4.py)): after the first rounds of training the remaining errors were mostly dates, so 240 training items were added, balanced over expressions such as "大后天" (in three days), "这周X" (this week's X) and "下周X" (next week's X) and over weekdays, plus contrast pairs of "details to be announced" (still an event) and "time to be announced" (not an event). Two 140-item evaluation sets, `val_dates` and `test_dates`, cover 7 kinds of date expression with 20 items each. These three files are rendered directly from templates, without LLM rewriting and without item-by-item human review; the ground truth comes from the same solver, and the date ranges and template groups A / B are separated in the same way as above.

| Split | Items | Standard | Deadline | Edge cases | Negatives |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 800 | 360 | 160 | 160 | 120 |
| `val.jsonl` | 100 | 45 | 20 | 20 | 15 |
| `test.jsonl` | 150 | 45 | 30 | 52 | 23 |
| `train_extra.jsonl` | 240 | 180 date-focused, 20 vague periods, 20 details to be announced | | | 20 |
| `val_dates.jsonl` / `test_dates.jsonl` | 140 each | 7 kinds of date expression, 20 each | | | 0 |
| `test_real.jsonl` | 26 | 19 events (8 lectures, 3 deadlines, ...) | | | 7 |

Edge cases cover cross-week, cross-year, time changes, place changes, vague periods, durations, absolute weekdays and online meetings. The test set over-weights edge cases and deadlines because the base model already handles simple notices fairly well.

**The real test set** `test_real.jsonl` comes from real notices in the author's class, club and school groups: 30 were collected, 4 with several events or dependent on context were removed, leaving 26. A script replaced names, phone numbers, links, meeting IDs and course codes, generalized school and campus names and produced draft labels; the author then checked every item before finalizing. It is used only for evaluation, never for training.

### Directory layout

```text
notice-to-calendar-lora/
├── requirements.txt            # pinned dependencies
├── common.py                   # SYS_PROMPT, input builder (with date table), target format, schema check
├── model_utils.py              # eager loading + causality self-check
├── infer.py                    # single-notice inference
├── time_check.py               # optional time check (infer.py --check-time)
├── data/
│   ├── build_skeletons.py      # programmatic ground truth and template text
│   ├── time_rules.py           # relative-time expression generator and solver
│   ├── slots.py                # event names, places, templates (groups A / B)
│   ├── paraphrase_llm.py       # LLM rewriting (OpenAI-compatible API, standard library only)
│   ├── checks.py / audit.py    # verbatim checks and semantic consistency scan
│   ├── validate_and_split.py   # validation, de-duplication, split, writes stats.json
│   ├── build_run4.py           # generates the date-focused data (the three files below)
│   ├── train_extra.jsonl / val_dates.jsonl / test_dates.jsonl
│   ├── train.jsonl / val.jsonl / test.jsonl / test_real.jsonl
│   ├── stats.json
│   └── review_test_result.json # human review record of the test set
├── train/
│   ├── check_loss.py           # pre-flight: attention causality + loss shift
│   └── train_lora.py           # BF16 LoRA training (--mem-test, --resume)
├── eval/
│   ├── run_inference.py        # per-item generation in three modes (GPU)
│   ├── evaluate.py             # metrics, chart, bad cases (CPU, deterministic)
│   ├── compare_runs.py         # validation comparison of two runs and adoption rule
│   └── analyze_errors.py       # errors by field and subtype
└── results/
    ├── eval_summary.json       # all metrics
    ├── predictions_*.jsonl     # per-item outputs, 3 modes × 2 test sets
    ├── bad_cases.txt / error_analysis.txt
    ├── test_dates/             # metrics and per-item outputs of run3 and run4 on the date-focused test set
    ├── train_log.json / train_config.json
    ├── requirements-colab.txt  # full dependency versions (recorded for run3; run4 pins the same versions)
    └── val_compare_run2_vs_run3.txt / val_compare_run3_vs_run4.txt
```

The code comments and log messages in the scripts are in Chinese.

+++

## 6. Steps

### Step 1: Install dependencies and get the code

`flash-linear-attention` 0.6.x and transformers 5.x are both incompatible with the model code. Uninstall any preinstalled copies first, then install everything in one command:

```{code-cell} ipython3
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip uninstall -q -y flash-linear-attention fla-core
!pip install -q "transformers==4.57.6" "flash-linear-attention==0.5.2" "peft==0.22.0" "accelerate==1.16.0"
```

pip reports conflicts between `huggingface-hub` and the gradio / diffusers versions preinstalled in Colab; they do not affect this recipe and can be ignored. Later, PEFT warns that support for transformers < 5.6 will be removed in its next release, which is why `peft` is pinned to 0.22.0.

Check out only this recipe's directory:

```{code-cell} ipython3
import os

RECIPE = "guide/finetuning/ling-3.0-tiny/notice-to-calendar-lora"
if not os.path.exists("/content/ling-cookbook"):
    !git clone -q --depth 1 --filter=blob:none --sparse https://github.com/inclusionAI/ling-cookbook.git /content/ling-cookbook
    !git -C /content/ling-cookbook sparse-checkout set {RECIPE}
%cd /content/ling-cookbook/{RECIPE}
```

The `sh()` helper below streams a command's output and raises if the command fails. In Colab a failing `!python ...` does not stop "Run all", so later steps would keep running on a broken state; the key steps therefore use `sh()`. Outputs go to Google Drive by default so a disconnect loses nothing:

```{code-cell} ipython3
import importlib.metadata as md
import json
import subprocess

import torch

assert torch.cuda.is_available(), "No GPU: switch the runtime type to L4 GPU"
vers = {p: md.version(p) for p in ["torch", "transformers", "flash-linear-attention", "peft", "accelerate"]}
print(json.dumps(vers, indent=1))
assert vers["transformers"].startswith("4.") and not vers["flash-linear-attention"].startswith("0.6")


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    assert p.wait() == 0, f"command failed (exit code {p.returncode}): {cmd}"


USE_DRIVE = True  # set to False to write outputs to ./outputs instead of mounting Drive
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/notice-to-calendar-lora"
else:
    OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
```

+++

### Step 2: Look at a training sample

```{code-cell} ipython3
from common import SYS_PROMPT, build_user_text, to_target

rec = json.loads(open("data/train.jsonl", encoding="utf-8").readline())
print(SYS_PROMPT, "\n")
print(build_user_text(rec["reference_time"], rec["notice_text"]), "\n")
print(to_target(rec["output"]))
```

+++

### Step 3: Recompute the metrics without a GPU (optional)

`eval/evaluate.py` is a deterministic pure-Python script. With the per-item predictions in the repository it recomputes every metric in Section 7 and regenerates the chart and the bad-case list:

```{code-cell} ipython3
sh("python eval/evaluate.py --selftest")
sh("python eval/evaluate.py --results-dir results")
sh("python eval/evaluate.py --splits test_dates --results-dir results/test_dates/run4")
```

Main metrics:

| Metric | Definition |
| :--- | :--- |
| JSON valid rate | `json.loads` succeeds on the stripped output and the key set matches the schema exactly (no code-fence extraction, no repair) |
| Event F1 / negative rejection rate | F1 of `is_event`; share of true non-events predicted as `false` |
| Start + end time correct | on true events, both `start_time` and `end_time` equal the ground truth |
| No-hallucination rate | on true events, share of `null` ground-truth fields that are also `null` in the prediction |
| Overall field score | mean over the 7 fields: exact match for booleans, enums and times, character-level F1 after normalization for text fields; invalid JSON scores 0 |
| Exact match rate | share of items where all 7 fields score full marks |

+++

### Step 4: Pre-flight checks

[`train/check_loss.py`](train/check_loss.py) runs forward passes only and checks two things:

1. **Causal attention**: replacing every token in the second half of a sequence must not change the outputs of the first half. MoE computation in bf16 changes slightly with the other tokens in the same forward pass, so the difference is never exactly 0. It is compared against a noise floor (the same sequence, unchanged, batched with a different companion sequence), and the criterion is KL ≤ 3 × noise floor + 2e-3. Measured KL is about 1e-2 under eager, the same order as the noise floor (0.8–1.2e-2), and 0.1–0.2 under sdpa, an order of magnitude higher.
2. **Loss shift**: cross-entropy computed by hand on the next token must match the loss the model returns.

Then measure peak memory on the 4 longest training samples:

```{code-cell} ipython3
sh("python train/check_loss.py")
sh("python train/train_lora.py --mem-test")
```

`--mem-test` first runs the causality self-check, then reports peak memory and time per sample. Measured output of the self-check on an L4:

```text
因果自检  替换未来: argmax一致率=0.980  平均KL=2.26e-03  最大KL=1.36e-02  ...
          噪声基准: argmax一致率=0.980  平均KL=3.46e-03  最大KL=2.80e-02  ...
trainable params: 5,609,472 || all params: 7,898,999,328 || trainable%: 0.0710
LoRA modules: 102
```

If the script warns that less than 1.5GB is left, or you hit OOM, add `--bs 2 --grad-accum 8` to the training command in the next step (same effective batch, about 20% slower). The first training step may print `CUDACachingAllocator ... memory allocation failed with OOM`; this is one failed attempt before the allocator frees cached memory and retries, and can be ignored as long as training continues.

+++

### Step 5: BF16 LoRA training

[`train/train_lora.py`](train/train_lora.py) renders prompt and completion itself and computes loss only on the completion (target JSON + `<|role_end|>`). Batches are right-padded with an all-ones attention_mask, and padded positions get label -100. Main hyperparameters:

| Hyperparameter | Value |
| :--- | :--- |
| Batch | `per_device_train_batch_size=4`, `gradient_accumulation_steps=4` (effective batch 16) |
| Epochs and steps | 3 epochs, 195 steps (1040 training items); evaluated and saved on the validation set every epoch, the checkpoint with the lowest eval_loss is kept |
| Learning rate | `2e-4`, cosine, 5% warmup |
| Other | gradient checkpointing (`use_reentrant=False`; OOM without it), `group_by_length=True`, no packing, `seed=42` |

```{code-cell} ipython3
RUN = f"{OUT}/run"
sh(f"python train/train_lora.py --out-dir {RUN} --resume")

log = json.load(open(f"{RUN}/train_log.json", encoding="utf-8"))
print("best:", log["best_checkpoint"], "eval_loss:", log["best_eval_loss"])
for h in log["log_history"]:
    if "eval_loss" in h:
        print(f"epoch {h['epoch']:.0f}  eval_loss {h['eval_loss']:.4f}")
```

In the author's run ([`results/train_log.json`](results/train_log.json)) the training loss went as follows:

```text
{'loss': 0.0634, 'grad_norm': 0.2998, 'learning_rate': 8e-05, 'epoch': 0.08, 'step': 5}
{'loss': 0.0041, 'grad_norm': 0.0978, 'learning_rate': 0.000161, 'epoch': 1.0, 'step': 65}
{'loss': 0.0006, 'grad_norm': 0.0196, 'learning_rate': 5.65e-05, 'epoch': 2.0, 'step': 130}
{'loss': 0.0006, 'grad_norm': 0.0721, 'learning_rate': 1.44e-08, 'epoch': 3.0, 'step': 195}
```

The three epochs ended with eval_loss 0.0066, 0.0047 and 0.0041, and the third epoch was kept. The loss starts as low as 0.06 because it is computed only on the JSON, and the base model already predicts most of those tokens (keys, punctuation, copied titles and places); `check_loss.py` prints the target tokens with the highest cross-entropy so you can see where the base model is unsure. **If the loss reaches 0.0000 within a few dozen steps, attention is almost certainly leaking** (see Section 8); do not go on to evaluation.

This run was interrupted once after the first epoch and continued with `--resume` from the checkpoint at step 65, so `train_runtime` in the log (5605 s) covers only the last 130 steps; at about 43 s per step, 195 steps take about 2.3 hours.

+++

### Step 6: Inference and evaluation in three modes

All three modes use the same BF16 base model, the same system prompt and the same input with the date table, with greedy decoding one item at a time and `max_new_tokens=256`:

| Mode | Description |
| :--- | :--- |
| `base_zeroshot` | base model + system prompt |
| `base_fewshot` | base model + 3 fixed examples from the training set (a meeting, a deadline and a cancellation) given as multi-turn dialogue |
| `lora` | base model + the LoRA adapter trained above |

Each output is written to disk immediately; re-running the same command after a disconnect skips finished items:

```{code-cell} ipython3
RES = f"{OUT}/results"
sh(f"python eval/run_inference.py --mode lora --adapter {RUN}/adapter --out-dir {RES}")
sh(f"python eval/run_inference.py --mode base_zeroshot --out-dir {RES}")
sh(f"python eval/run_inference.py --mode base_fewshot --out-dir {RES}")
sh(f"python eval/evaluate.py --results-dir {RES}")
sh(f"python eval/analyze_errors.py . {RES}")
```

```{code-cell} ipython3
from IPython.display import Image, display
display(Image(f"{RES}/comparison.png"))
```

+++

### Step 7: Single-notice inference

[`infer.py`](infer.py) loads the base model and the adapter, extracts one notice and checks the output against the schema. If you trained in Step 5 it uses that adapter; otherwise it downloads the author's adapter from the GitHub Release and verifies its SHA-256. Without `--notice` it runs a few built-in examples:

```{code-cell} ipython3
RUN = f"{OUT}/run"
ADAPTER = f"{RUN}/adapter"  # adapter trained in Step 5
if not os.path.exists(f"{ADAPTER}/adapter_model.safetensors"):
    # not trained yourself: download the author's adapter
    import hashlib
    ADAPTER_URL = "https://github.com/123456789532/notice-to-calendar-lora/releases/download/v1.1/notice-to-calendar-lora-adapter.zip"
    !wget -q -O /content/adapter.zip {ADAPTER_URL}
    !unzip -q -o /content/adapter.zip -d /content/released
    ADAPTER = "/content/released/adapter"
    sha = hashlib.sha256(open(f"{ADAPTER}/adapter_model.safetensors", "rb").read()).hexdigest()
    assert sha == "23cc484f1bdbd81fd334053f5a74d6c9155127d1f06bbc962eafb2fd7faa09ad", "adapter checksum mismatch, download it again"
print("adapter:", ADAPTER)
sh(f"python infer.py --adapter {ADAPTER}")
sh(f'python infer.py --adapter {ADAPTER} --reference-time 2026-12-28T09:00 '
   f'--notice "原定周四的组会改到下周一上午10点，地点不变，还是信息楼A座303。"')
```

`--reference-time` is when the notice was sent; it defaults to the current Beijing time. Add `--print-prompt` to only print the assembled input without loading the model.

Measured output on the built-in examples with the author's adapter:

```text
基准时间：2026-12-17T10:30 周四
通知：@全体成员 下周三下午3点在教三楼201开班会，请大家准时参加。
输出：{"is_event": true, "title": "班会", "event_type": "meeting", "start_time": "2026-12-23T15:00", "end_time": null, "location": "教三楼201", "action_required": "准时参加"}

基准时间：2026-12-17T10:30 周四
通知：期末课程报告请于本周五中午12点前提交到学习通，逾期不收。
输出：{"is_event": true, "title": "期末课程报告", "event_type": "deadline", "start_time": null, "end_time": "2026-12-18T12:00", "location": "学习通", "action_required": null}

基准时间：2026-12-28T09:00 周一
通知：原定周四的组会改到下周一上午10点，地点不变，还是信息楼A座303。
输出：{"is_event": true, "title": "组会", "event_type": "meeting", "start_time": "2027-01-04T10:00", "end_time": null, "location": "信息楼A座303", "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：社团迎新晚会定在后天晚上，具体节目单另行通知。
输出：{"is_event": false, "title": null, "event_type": null, "start_time": null, "end_time": null, "location": null, "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：期末周大家注意休息，图书馆这几天人很多，记得早点去占座哈哈
输出：{"is_event": false, "title": null, "event_type": null, "start_time": null, "end_time": null, "location": null, "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：因天气原因，原定本周六上午的校园定向越野赛取消，改期时间另行通知。
输出：{"is_event": false, "title": null, "event_type": null, "start_time": null, "end_time": null, "location": null, "action_required": null}
```

One of the six is wrong: the welcome party "后天晚上" (the evening after tomorrow) was classified as a non-event; it should be `is_event: true` with `start_time` `2026-12-19`. A likely reason is that "另行通知" (to be announced) resembles the wording of cancellation notices in the training set. The added data deliberately includes 20 positive items with "details to be announced", which did not fix this one.

#### Optional: check the time with rules

With `--check-time`, [`time_check.py`](time_check.py) looks for dates and clock times in the notice and compares them with the model output. The result is printed on a separate line and the raw model output is left as is:

```bash
python infer.py --adapter <adapter dir> --check-time --reference-time 2026-12-17T10:30 --notice "大后天晚上9点开班会"
```

It corrects the output only when it is sure: the notice contains exactly one explicit date and the model gave another, or "晚上9点" (9 pm) was written as `09:00`. If the notice has several dates, or expressions such as "三天内" (within three days), "每周" (every week) or "周六、日" (Saturday and Sunday), it only asks the user to confirm. Titles, locations and other fields are never changed.

`python time_check.py --results-dir <results dir>` recomputes its effect on a CPU. On the LoRA predictions in this document, events with a fully correct time rise from 123/127 to 125/127 on `test` and from 137/140 to 140/140 on `test_dates`, and no correct item is broken; it also makes no wrong change on any of the 1,596 ground-truth records in this directory. Please note:

- **There is no gain on the real notices** (16/19 before and after); the errors there are of other kinds.
- The rules were written after looking at the errors in these predictions, and time expressions in synthetic data are fairly regular, so the numbers above are optimistic.
- All metrics in Section 7 are for the raw model output, without this check.

+++

## 7. Results

![Ling-3.0-tiny notice-to-calendar before and after fine-tuning](../../../../resources/assets/notice-to-calendar-lora/comparison.png)

In the chart, Time EM means "start + end time correct". Full numbers (all three modes use the input with the date table):

| Metric | test zero-shot | test 3-shot | test LoRA | real zero-shot | real 3-shot | real LoRA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON valid rate | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Event F1 | 0.992 | 0.981 | **1.000** | 0.927 | 0.905 | **1.000** |
| Negative rejection rate | 0.913 | 0.826 | **1.000** | 0.571 | 0.429 | **1.000** |
| Start + end time correct | 0.291 | 0.591 | **0.969** | 0.316 | 0.579 | **0.842** |
| No-hallucination rate | 0.561 | 0.883 | **0.989** | 0.556 | 0.741 | **0.852** |
| Overall field score | 0.807 | 0.856 | **0.991** | 0.724 | 0.684 | **0.871** |
| Exact match rate | 0.247 | 0.433 | **0.933** | 0.192 | 0.115 | **0.346** |

"test" is the 150-item synthetic test set (127 events, 23 negatives); "real" is the 26 real notices (19 events, 7 negatives). "Start + end time correct" on test, by category:

| Category | Items | Zero-shot | 3-shot | LoRA |
| :--- | ---: | ---: | ---: | ---: |
| Standard | 45 | 0.333 | 0.667 | **0.978** |
| Deadline | 30 | 0.200 | 0.433 | **1.000** |
| Edge cases | 52 | 0.308 | 0.615 | **0.942** |

### Before and after

In these items Base 3-shot is wrong and the LoRA output matches the ground truth exactly (per-item outputs are in [`results/predictions_*.jsonl`](results/)):

| Item | Notice (excerpt, translated) | Base 3-shot | LoRA |
| :--- | :--- | :--- | :--- |
| test-00009, reference 2027-04-02 Fri | Operating-systems lab exam next Thursday 13:45–15:45, Room 502 | 04-09 (off by one day) | 04-08T13:45 – 15:45 |
| test-00104, reference 2026-12-25 Fri | Sports-meet opening ceremony on February 3, 2:00–3:30 pm, Room A101 | 01-02T14:00 – 14:30 | 2027-02-03T14:00 – 15:30 (crosses the year) |
| test-00100, reference 2026-11-01 Sun | Class meeting next Monday evening, Room 201 | invents a clock time `T20:00` | date only, 2026-11-02 |
| test-00060, reference 2026-12-03 Thu | Term paper due before 11:00 next Sunday via the student system | labeled `exam`, deadline put in `start_time` | `deadline`, `end_time` 12-13T11:00 |
| real-030 (real) | No class tomorrow ... the time of session 16 will be announced before the exam | an all-day event titled "no class" | `is_event: false` |
| real-016 (real) | The December 2025 CET-4/6 certificates have arrived, class monitors please collect them soon in Room 313 | uses "December 2025" as the start time | `is_event: false` |

### Analysis

- **Rejection and no-hallucination improve the most reliably**: LoRA rejects every negative in both test sets, and on test it outputs `null` every time `start_time`, `end_time` or `location` should be `null`. Typical base-model errors, such as using the send time as the start time, adding a clock time to "evening", or filling "offline session" in as a location, are essentially gone.
- **3-shot helps only partly**: the examples teach the format and the deadline convention and lift the time metrics well above zero-shot, but they make the model accept more non-events (rejection on the synthetic test set 0.826 vs 0.913 for zero-shot), and the prompt grows to about 1,650 tokens.
- **The remaining errors are scattered**: 10 of the 150 test items are not an exact match. Four have a wrong time: "后天" (the day after tomorrow) is two days too late (test-00022); `1.27` is read as December 27 (test-00090); "这周六" (this Saturday) in a rescheduling notice becomes next Saturday (test-00113); and the end of a 9:00–10:30 pm slot is one hour early (test-00127). Four more differ in `action_required` and two in the wording of `title`. See [`results/error_analysis.txt`](results/error_analysis.txt).
- **Exact match on real notices is only 0.346**, and mostly not because of time: titles and requirements in real notices are phrased freely (for example "港新读研某校区学长学姐案例专属分享会"), so `title` and `action_required` rarely match character for character, and `event_type` gets confused between lecture, other and activity. In three real notices the model also invents an end time or a location that the notice does not give (real-002, real-024, real-027).

### Three iterations: effect of the date table and the date-focused data

| Run | Input | Training items |
| :--- | :--- | ---: |
| run2 | only `reference_time` and `notice_text` | 800 |
| run3 (Release `v1.0`) | plus a one-line grid calendar: `本周 一04-19(今天) 二04-20 …；下周 …` | 800 |
| run4 (Release `v1.1`, the results in this document) | a date table with one line per day: `下周四=2027-04-29` | 800 + 240 |

The remaining errors of run2 were almost all relative dates off by ±1 / ±7 days. Since `reference_time` already contains the weekday, the mistake was in counting from today to day X, so run3 added a calendar. Most errors left in run3 came from picking the neighboring cell in a line of 14 cells, and "大后天" (in three days) was especially error-prone, with only 26 training items. Run4 therefore maps each expression directly to a full date and adds training items.

To avoid tuning on the test set, an adoption rule that looks only at validation data was fixed before each round ([`eval/compare_runs.py`](eval/compare_runs.py)), and the test sets were run only after it passed:

- run2 → run3: `time_both_em` on `val` must improve by at least 0.03, and exact match, negative rejection and no-hallucination must not drop by more than 0.02.
- run3 → run4: `time_both_em` must improve by at least 0.05 on `val_dates` and must not be lower than run3 on `val`; the requirement on the other three metrics is unchanged.

| Metric (LoRA) | val run2 | val run3 | val run4 | test run2 | test run3 | test run4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start + end time correct | 0.800 | 0.871 | **0.953** | 0.661 | 0.756 | **0.969** |
| Exact match rate | 0.790 | 0.840 | **0.920** | 0.693 | 0.753 | **0.933** |
| Negative rejection rate | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| No-hallucination rate | 0.970 | 0.978 | 0.978 | 0.989 | 0.989 | 0.989 |

Wrong `start_time` dates on test fell from 30 (run2) to 22 (run3) to 3 (run4). However, run3's error analysis on test had already been read when run4 was designed, so a never-used set, `test_dates`, was prepared and run once, only after adoption was decided:

| Metric (LoRA) | val_dates run3 | val_dates run4 | test_dates run3 | test_dates run4 | real run3 | real run4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start + end time correct | 0.793 | **0.964** | 0.743 | **0.979** | 0.684 | **0.842** |
| Exact match rate | 0.750 | **0.936** | 0.679 | **0.950** | **0.385** | 0.346 |
| No-hallucination rate | 0.988 | **0.994** | 0.943 | **0.994** | **0.926** | 0.852 |

On `test_dates`, items with a wrong time fell from 36 to 3; for "大后天" they fell from 15 of 20 to 1. Some caveats:

- **Two metrics got worse on the real notices**: exact match lost one item, and among the 27 fields that should be `null`, wrongly filled ones went from 2 to 4. The set is too small to tell noise from a side effect of the added template data.
- **The two changes were trained together** without an ablation, so the contributions of the date table and of the added data cannot be separated.
- `val_dates`, `test_dates` and the added training items come from the same template generator (with different template groups and date ranges). They are easier than real notices, so their numbers are optimistic.

The validation comparisons are in [`results/val_compare_run2_vs_run3.txt`](results/val_compare_run2_vs_run3.txt) and [`results/val_compare_run3_vs_run4.txt`](results/val_compare_run3_vs_run4.txt), and the per-item outputs on the date-focused test set are in [`results/test_dates/`](results/test_dates/). `--calendar` and `--extra-train` reproduce the setup of each run (`--extra-train` with no file name adds no data):

```bash
# run2: no calendar, 800 training items
python train/train_lora.py --out-dir <run2> --calendar none --extra-train
# run3: one-line grid calendar, 800 training items
python train/train_lora.py --out-dir <run3> --calendar grid --extra-train
# run4 (default): one line per day, 800 + 240 training items
python train/train_lora.py --out-dir <run4>

python eval/run_inference.py --mode lora --adapter <run3>/adapter --splits val val_dates --calendar grid --out-dir <val_run3>
python eval/run_inference.py --mode lora --adapter <run4>/adapter --splits val val_dates --out-dir <val_run4>
python eval/evaluate.py --splits val val_dates --results-dir <val_run3>
python eval/evaluate.py --splits val val_dates --results-dir <val_run4>
python eval/compare_runs.py <val_run3> <val_run4> --date-split val_dates --names run3 run4
```

+++

## 8. FAQ and Next Steps

### MLA layers are not causal under the default sdpa (the most serious pitfall)

In the author's first training run the loss hit 0.0000 at step 25 and eval_loss was 1.7e-5, yet at generation time the model repeated values from earlier fields and scored worse than the base model. The cause:

- MLA layers only call `eager_attention_forward`, so causality depends entirely on the 4D mask passed in (the code sets `is_causal=True`, but it is never read).
- The default sdpa path calls `_prepare_4d_causal_attention_mask_for_sdpa`, which returns `None` when the attention_mask is all ones (assuming SDPA will apply causality itself); the flash_attention_2 path also turns an all-ones mask into `None`. The 6 MLA layers then receive `None` and become **bidirectional**.
- During training (teacher forcing) the model can see the next token directly; at inference the prompt prefill is bidirectional too, which also distorts base-model evaluation.
- A related symptom: with zeros in the attention_mask, batched results differ from per-item results, which looks like "padding contaminates other samples in the batch". It is the other way round: a mask containing zeros goes through the branch that builds a causal mask, while an all-ones mask ends up bidirectional.

**Fix**: every script loads the model with `attn_implementation="eager"` (`load_base_model` in [`model_utils.py`](model_utils.py)), which always builds a causal 4D mask. MLA only computes with eager anyway, so speed and memory barely change, and KDA linear attention is recurrent and unaffected. After loading, `assert_causal` runs the self-check and raises if it fails. Layer by layer, the difference is exactly 0 at layer 0 (KDA + dense MLP) and starts at the first MoE layer; under sdpa it grows sharply from the first MLA layer (layer 3).

### Other environment issues

| Problem | Fix |
| :--- | :--- |
| The error message suggests `pip install fla` | the pip package is `flash-linear-attention`; `fla` is only the import name |
| Errors under transformers 5.x | the model's remote code uses interfaces removed in 5.x; pin `transformers==4.57.6` and pin the model code with `revision` |
| fla 0.6.x cannot find `PreTrainedConfig` | 0.6.x needs transformers 5; pin `<0.6` (0.5.2 tested) and install it together with transformers in one command |
| The model rejects `token_type_ids` | set `tokenizer.model_input_names = ["input_ids", "attention_mask"]` |
| Reasoning text appears in the output | the chat template enables thinking by default; pass `enable_thinking=False` in training, evaluation and inference |
| Generation does not stop | `generation_config.eos_token_id` is `None`; set `eos_token_id = pad_token_id = 156895` (`<|role_end|>`) explicitly |
| The first step is very slow | fla compiles its Triton kernels on first use, 1–5 minutes each for training and generation; warm up before timing |
| Loss fluctuates by 0.01–0.02 with batch > 1 | bf16 MoE / KDA kernels give slightly different numbers depending on batch composition; this is not a systematic error |
| Why not TRL `SFTTrainer` | the chat template has no `{% generation %}` markers, so `assistant_only_loss` is unavailable; rendering prompt and completion directly is simpler |
| Not enough GPU memory | first try `--bs 2 --grad-accum 8`; if that is still too much, use 4-bit NF4 QLoRA (measured 9.5GB and 4.18 s per sample at bs=4 with gradient checkpointing) and attach the LoRA to the BF16 base model for evaluation |

### Known limitations

- Event names and places are paired at random in the synthetic data, so they do not always fit together, and the distribution differs from real notices.
- In the holiday material for synthetic negatives, the Dragon Boat Festival dates (June 19–21) happen to match one real holiday notice (real-018), so the result on that real item may be optimistic.
- The real test set has only 26 items from a few groups at one school and does not represent every school's style.
- Notices with several events, notices that depend on context, and dates given as teaching weeks ("Saturday of week 17") are out of scope.
- Only per-item inference was tested; verify that batched inference gives the same results before using it.

### Next steps

- **Improve results on real notices**: the remaining gap is mostly in the wording of titles and requirements and in a few invented fields. Add training samples closer to how real notices are written, and extend the rules in `time_check.py` to more expressions.
- **Separate the two changes in run4**: train once with only the date table and once with only the added data to see what each contributes.
- **Ablations**: add `shared_experts.(gate|up|down)_proj` to the LoRA target modules, or raise the rank to 32 / 48, and see whether date resolution improves.
- **Deployment**: `infer.py --merge` merges the LoRA into the base model, which can then be exported to vLLM or another inference engine (check first that its results match per-item HF inference).

### AI usage

The code of this recipe (data generators, time solver, validation and evaluation scripts, training and inference scripts) was written and debugged with the help of Claude Code and Gemini. The task definition, schema, disambiguation rules and adoption rule were drafted with AI assistance and decided by the author. The natural-language rewriting of the training data called Ling-3.0-flash through ZenMux (OpenAI-compatible API) with a success rate of about 92%; failed items fell back to template text or were dropped. The real notices were collected by the author; a script did the initial anonymization, generalized school information and produced draft labels, and the author checked every item before finalizing. All 150 synthetic test items were reviewed by hand by the author.

A few lessons: error messages can mislead, for example the suggested `fla` is not the right package name. A loss that drops very fast is not necessarily good news: the first run reached 0.0000 within a few dozen steps, which was traced to non-causal attention under sdpa, and the earlier suspected "batch padding bug" had the same cause. A causality self-check cannot require an exact zero difference, because bf16 MoE computation is noisy; measure a noise floor first and compare against it. When iterating, decide adoption on the validation set with a rule fixed in advance, and only then run the test set, so that you do not tune on the test set.
