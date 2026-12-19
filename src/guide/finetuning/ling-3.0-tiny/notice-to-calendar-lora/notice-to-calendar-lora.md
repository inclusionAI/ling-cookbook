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

The recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) with **BF16 LoRA** (no quantization) on one Google Colab L4 (22GB); 150 training steps take about 1.6 hours. On a 150-item synthetic test set, the share of events with both start and end time correct rises from 0.496 (Base 3-shot) to 0.756, and the share with all 7 fields correct rises from 0.393 to 0.753. On 26 anonymized real notices, the rejection rate for non-events rises from 0.571 to 1.000.

+++

## 2. Notes

- This is **single-event extraction**: one notice yields one calendar entry. Notices with several events, or notices that only make sense with chat context ("same as above", "time to be announced"), are out of scope.
- About a quarter of the events still get a wrong date (see Section 7). In a real application, ask the user to confirm, or check the result with rules, before writing it into a calendar.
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
| Data and results | [`data/`](data/) (800 train / 100 validation / 150 synthetic test / 26 real test), [`results/`](results/) (metrics, per-item predictions, training log) |
| Released adapter and data | LoRA adapter: [GitHub Release `v1.0`](https://github.com/123456789532/notice-to-calendar-lora/releases/tag/v1.0) (`notice-to-calendar-lora-adapter.zip`, about 21MB); the datasets and test sets are this directory's [`data/`](data/) |

Why BF16 LoRA instead of 4-bit QLoRA: measured on an L4, BF16 trains about 2x faster than 4-bit (1.99 vs 4.18 s per sample) and generates about 2.3x faster, and training and evaluation share the same unquantized base model, which keeps the comparison clean. If memory is short you can fall back to QLoRA (see Section 8).

+++

## 4. Hardware Requirements

| Item | Configuration and measured time |
| :--- | :--- |
| GPU | Google Colab NVIDIA L4 (22GB). The 4 longest training samples (654 tokens) at bs=4 peaked at 19.5GB |
| Training | 3 epochs, 150 steps, about 1.6 hours (5910 s, about 39 s per step; the first 1–2 steps include Triton compilation and are slower) |
| Evaluation | greedy generation one item at a time, about 9 s per item; 3 modes × 176 items take about 1.3 hours |
| No GPU | all metrics can be recomputed from `results/predictions_*.jsonl` (Section 6, Step 3) |
| Inference only | after Step 1, jump straight to Step 7, which downloads the released adapter; about 10 minutes |

Run the notebook top to bottom in Colab with the **L4 GPU** runtime. Every step can be re-run after a disconnect and continues where it stopped.

+++

## 5. Task Analysis

### Input and output format

The user message has three lines: the reference time with its weekday (when the notice was sent), a "this week + next week" calendar derived deterministically from the reference time, and the notice text:

```text
reference_time: 2027-04-19T11:11 周一
calendar: 本周 一04-19(今天) 二04-20 三04-21 四04-22 五04-23 六04-24 日04-25；下周 一04-26 二04-27 三04-28 四04-29 五04-30 六05-01 日05-02
notice_text: 大家好，通知一下，大模型应用技术沙龙的时间是下礼拜四 20:15，地点由研究生楼602改为综合楼502，请大家注意。
```

The calendar line turns "what date is next Thursday" from mental arithmetic into a table lookup. It is computed from `reference_time` alone, so a real application can produce it too and no extra information is added. Dates in another year are written in full (for example `五2027-01-01`). Section 7 compares results with and without this line.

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

| Split | Items | Standard | Deadline | Edge cases | Negatives |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 800 | 360 | 160 | 160 | 120 |
| `val.jsonl` | 100 | 45 | 20 | 20 | 15 |
| `test.jsonl` | 150 | 45 | 30 | 52 | 23 |
| `test_real.jsonl` | 26 | 19 events (8 lectures, 3 deadlines, ...) | | | 7 |

Edge cases cover cross-week, cross-year, time changes, place changes, vague periods, durations, absolute weekdays and online meetings. The test set over-weights edge cases and deadlines because the base model already handles simple notices fairly well.

**The real test set** `test_real.jsonl` comes from real notices in the author's class, club and school groups: 30 were collected, 4 with several events or dependent on context were removed, leaving 26. A script replaced names, phone numbers, links, meeting IDs and course codes, generalized school and campus names and produced draft labels; the author then checked every item before finalizing. It is used only for evaluation, never for training.

### Directory layout

```text
notice-to-calendar-lora/
├── requirements.txt            # pinned dependencies
├── common.py                   # SYS_PROMPT, input builder (with calendar line), target format, schema check
├── model_utils.py              # eager loading + causality self-check
├── infer.py                    # single-notice inference
├── data/
│   ├── build_skeletons.py      # programmatic ground truth and template text
│   ├── time_rules.py           # relative-time expression generator and solver
│   ├── slots.py                # event names, places, templates (groups A / B)
│   ├── paraphrase_llm.py       # LLM rewriting (OpenAI-compatible API, standard library only)
│   ├── checks.py / audit.py    # verbatim checks and semantic consistency scan
│   ├── validate_and_split.py   # validation, de-duplication, split, writes stats.json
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
    ├── train_log.json / train_config.json / requirements-colab.txt
    └── val_compare_run2_vs_run3.txt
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

Measured `--mem-test` output on an L4 (step 1 includes Triton compilation):

```text
因果自检  替换未来: argmax一致率=0.980  平均KL=2.26e-03  最大KL=1.36e-02  ...
          噪声基准: argmax一致率=0.980  平均KL=3.46e-03  最大KL=2.80e-02  ...
trainable params: 5,609,472 || all params: 7,898,999,328 || trainable%: 0.0710
LoRA modules: 102
mem-test: bs=4 seq_len=654 ids=['train-00604', 'train-00781', 'train-00124', 'train-00647']
  step 1: loss=0.0585  182.9s  (含 Triton 编译)
  step 2: loss=0.0585  10.4s
  step 3: loss=0.0585  11.0s
peak allocated 19.5 / 22.0 GB；2.68 s/条
```

If the script warns that less than 1.5GB is left, or you hit OOM, add `--bs 2 --grad-accum 8` to the training command in the next step (same effective batch, about 20% slower).

+++

### Step 5: BF16 LoRA training

[`train/train_lora.py`](train/train_lora.py) renders prompt and completion itself and computes loss only on the completion (target JSON + `<|role_end|>`). Batches are right-padded with an all-ones attention_mask, and padded positions get label -100. Main hyperparameters:

| Hyperparameter | Value |
| :--- | :--- |
| Batch | `per_device_train_batch_size=4`, `gradient_accumulation_steps=4` (effective batch 16) |
| Epochs and steps | 3 epochs, 150 steps; evaluated and saved on the validation set every epoch, the checkpoint with the lowest eval_loss is kept |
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
{'loss': 0.0906, 'grad_norm': 0.4758, 'learning_rate': 0.0001, 'epoch': 0.1, 'step': 5}
{'loss': 0.0193, 'grad_norm': 0.1392, 'learning_rate': 0.000162, 'epoch': 1.0, 'step': 50}
{'loss': 0.0078, 'grad_norm': 0.0863, 'learning_rate': 5.72e-05, 'epoch': 2.0, 'step': 100}
{'loss': 0.0044, 'grad_norm': 0.0501, 'learning_rate': 2.45e-08, 'epoch': 3.0, 'step': 150}
```

The three epochs ended with eval_loss 0.0142, 0.0101 and 0.0086, and the third epoch was kept. The loss starts as low as 0.09 because it is computed only on the JSON, and the base model already predicts most of those tokens (keys, punctuation, copied titles and places); `check_loss.py` prints the target tokens with the highest cross-entropy so you can see where the base model is unsure. **If the loss reaches 0.0000 within a few dozen steps, attention is almost certainly leaking** (see Section 8); do not go on to evaluation.

+++

### Step 6: Inference and evaluation in three modes

All three modes use the same BF16 base model, the same system prompt and the same calendar-augmented input, with greedy decoding one item at a time and `max_new_tokens=256`:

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
    ADAPTER_URL = "https://github.com/123456789532/notice-to-calendar-lora/releases/download/v1.0/notice-to-calendar-lora-adapter.zip"
    !wget -q -O /content/adapter.zip {ADAPTER_URL}
    !unzip -q -o /content/adapter.zip -d /content/released
    ADAPTER = "/content/released/adapter"
    sha = hashlib.sha256(open(f"{ADAPTER}/adapter_model.safetensors", "rb").read()).hexdigest()
    assert sha == "e28227fc996513b54c9571fdbb5f19684fe7a4d779549a2749957d1c11294815", "adapter checksum mismatch, download it again"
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
输出：{"is_event": true, "title": "班会", "event_type": "meeting", "start_time": "2026-12-23T15:00", "end_time": null, "location": "教三楼201", "action_required": null}

基准时间：2026-12-17T10:30 周四
通知：期末课程报告请于本周五中午12点前提交到学习通，逾期不收。
输出：{"is_event": true, "title": "期末课程报告", "event_type": "deadline", "start_time": null, "end_time": "2026-12-25T12:00", "location": "学习通", "action_required": null}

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

Two of the six are wrong, and they are exactly the two kinds of remaining error described in Section 7: "本周五" (this Friday) was resolved to next Friday (it should be 12-18), and the welcome party "后天晚上" (the evening after tomorrow) was classified as a non-event, possibly because "另行通知" (to be announced) resembles the wording of cancellation notices in the training set (it should be `is_event: true` with `start_time` `2026-12-19`). In practice, ask the user to confirm the date.

+++

## 7. Results

![Ling-3.0-tiny notice-to-calendar before and after fine-tuning](../../../../resources/assets/notice-to-calendar-lora/comparison.png)

In the chart, Time EM means "start + end time correct". Full numbers (all three modes use the calendar-augmented input):

| Metric | test zero-shot | test 3-shot | test LoRA | real zero-shot | real 3-shot | real LoRA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON valid rate | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Event F1 | 0.988 | 0.977 | **0.996** | 0.878 | 0.927 | **0.973** |
| Negative rejection rate | 0.870 | 0.826 | **1.000** | 0.429 | 0.571 | **1.000** |
| Start + end time correct | 0.205 | 0.496 | **0.756** | 0.316 | 0.526 | **0.684** |
| No-hallucination rate | 0.522 | 0.911 | **0.989** | 0.593 | 0.704 | **0.926** |
| Overall field score | 0.765 | 0.844 | **0.950** | 0.673 | 0.726 | **0.858** |
| Exact match rate | 0.180 | 0.393 | **0.753** | 0.154 | 0.192 | **0.385** |

"test" is the 150-item synthetic test set (127 events, 23 negatives); "real" is the 26 real notices (19 events, 7 negatives). "Start + end time correct" on test, by category:

| Category | Items | Zero-shot | 3-shot | LoRA |
| :--- | ---: | ---: | ---: | ---: |
| Standard | 45 | 0.222 | 0.578 | **0.800** |
| Deadline | 30 | 0.133 | 0.333 | **0.767** |
| Edge cases | 52 | 0.231 | 0.519 | **0.712** |

### Before and after

In these items Base 3-shot is wrong and the LoRA output matches the ground truth exactly (per-item outputs are in [`results/predictions_*.jsonl`](results/)):

| Item | Notice (excerpt, translated) | Base 3-shot | LoRA |
| :--- | :--- | :--- | :--- |
| test-00138, reference 2027-03-17 Wed | Oral English test next Tuesday 4 pm, moved from Room A101 to the hall of the CS building | `start_time` 03-16 (this week's Tuesday, already past) | 03-23T16:00, new location |
| test-00104, reference 2026-12-25 Fri | Sports-meet opening ceremony on February 3, 2:00–3:30 pm, Room A101 | 01-04T14:00 – 16:30 | 2027-02-03T14:00 – 15:30 (crosses the year) |
| test-00100, reference 2026-11-01 Sun | Class meeting next Monday evening, Room 201 | invents a clock time `T19:00` | date only, 2026-11-02 |
| test-00060, reference 2026-12-03 Thu | Term paper due before 11:00 next Sunday via the student system | labeled `exam`, deadline put in `start_time` | `deadline`, `end_time` 12-13T11:00 |
| real-023 (real) | Exam-week schedule has been published, check it in the teaching system | treated as an exam event | `is_event: false` |
| real-022 (real) | Please complete the annual counselor evaluation in the campus app | uses the send time as the start time | `is_event: false` |

### Analysis

- **Rejection and no-hallucination improve the most reliably**: LoRA rejects every negative in both test sets, and on test it outputs `null` every time `start_time`, `end_time` or `location` should be `null`. Typical base-model errors, such as using the send time as the start time, adding a clock time to "evening", or filling "offline session" in as a location, are essentially gone.
- **3-shot helps only partly**: the examples teach the format and the deadline convention and lift the time metrics well above zero-shot, but on the synthetic test set they make the model accept more non-events (rejection 0.826 vs 0.870 for zero-shot), and the prompt grows to about 1,100 tokens.
- **Remaining errors are almost all dates**: on test, LoRA still gets 22 `start_time` dates wrong, mostly by +1 day (12), then −1 day (6) and −6 / +7 days (3 each). Typically the model picks the neighboring cell of the calendar: with a Friday reference, "下个星期四" (next Thursday) becomes next Friday; "the day after tomorrow" across the new year is also off by one (test-00001). Only one date is wrong on the real notices. See [`results/error_analysis.txt`](results/error_analysis.txt).
- **Exact match on real notices is only 0.385**, and mostly not because of time: titles and requirements in real notices are phrased freely (for example "港新读研某校区学长学姐案例专属分享会"), so `title` and `action_required` rarely match character for character, and `event_type` gets confused between lecture, other and activity.

### Effect of the calendar line

The calendar line was added after the first training run. The first run (run2) had only `reference_time` and `notice_text` in the input, and its remaining errors were almost all relative dates off by ±1 / ±7 days. Since `reference_time` already contains the weekday, the mistake was in counting from today to day X, so the second run (run3) added the calendar and changed nothing else. To avoid tuning on the test set, an adoption rule on the validation set was fixed in advance ([`eval/compare_runs.py`](eval/compare_runs.py)): `time_both_em` must improve by at least 0.03, and exact match, negative rejection and no-hallucination must not drop by more than 0.02. Only after it passed was the test set run.

| Metric (LoRA) | val run2 | val run3 | test run2 | test run3 |
| :--- | ---: | ---: | ---: | ---: |
| Start + end time correct | 0.800 | **0.871** | 0.661 | **0.756** |
| Exact match rate | 0.790 | **0.840** | 0.693 | **0.753** |
| Negative rejection rate | 1.000 | 1.000 | 1.000 | 1.000 |
| No-hallucination rate | 0.970 | 0.978 | 0.989 | 0.989 |

Wrong `start_time` dates on test fell from 30 to 22. On real notices the time metric stayed at 0.684, no-hallucination rose from 0.852 to 0.926, and exact match fell from 0.423 to 0.385, a difference of one item. The cost was one synthetic event classified as a non-event (Event F1 on test from 1.000 to 0.996). The base model did not move in a consistent direction between the two inputs (zero-shot rejection actually dropped), so the main table uses the same calendar-augmented input for all three modes. The validation comparison is in [`results/val_compare_run2_vs_run3.txt`](results/val_compare_run2_vs_run3.txt); `--no-calendar` reproduces the run2 input exactly:

```bash
python train/train_lora.py --out-dir <run2 dir> --no-calendar
python eval/run_inference.py --mode lora --adapter <run2 dir>/adapter --splits val --no-calendar --out-dir <val_run2>
python eval/run_inference.py --mode lora --adapter <run3 dir>/adapter --splits val --out-dir <val_run3>
python eval/evaluate.py --splits val --results-dir <val_run2>
python eval/evaluate.py --splits val --results-dir <val_run3>
python eval/compare_runs.py <val_run2> <val_run3> --names run2 run3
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

- **Fix the remaining date errors**: they cluster on phrasings such as "下个星期X" and "礼拜X" and on "the day after tomorrow" across the new year. Add training samples for these expressions, or validate dates with calendar rules in post-processing.
- **Ablations**: add `shared_experts.(gate|up|down)_proj` to the LoRA target modules, or raise the rank to 32 / 48, and see whether date resolution improves.
- **Deployment**: `infer.py --merge` merges the LoRA into the base model, which can then be exported to vLLM or another inference engine (check first that its results match per-item HF inference).

### AI usage

The code of this recipe (data generators, time solver, validation and evaluation scripts, training and inference scripts) was written and debugged with the help of Claude Code and Gemini. The task definition, schema, disambiguation rules and adoption rule were drafted with AI assistance and decided by the author. The natural-language rewriting of the training data called Ling-3.0-flash through ZenMux (OpenAI-compatible API) with a success rate of about 92%; failed items fell back to template text or were dropped. The real notices were collected by the author; a script did the initial anonymization, generalized school information and produced draft labels, and the author checked every item before finalizing. All 150 synthetic test items were reviewed by hand by the author.

A few lessons: error messages can mislead, for example the suggested `fla` is not the right package name. A loss that drops very fast is not necessarily good news: the first run reached 0.0000 within a few dozen steps, which was traced to non-causal attention under sdpa, and the earlier suspected "batch padding bug" had the same cause. A causality self-check cannot require an exact zero difference, because bf16 MoE computation is noisy; measure a noise floor first and compare against it. When iterating, decide adoption on the validation set with a rule fixed in advance, and only then run the test set, so that you do not tune on the test set.
