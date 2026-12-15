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

# Chinese conversational search with Ling-3.0-tiny

[In this issue](https://github.com/aqiu817/magpie-atomcode/issues/6), a comment reports a timeout on 0.3.1 and a later one asks why 0.3.5 has not been merged. Native Ling, the previous head and a rule plus SVM blend all search both versions. The updated head yields just `repo:aqiu817/magpie-atomcode is:issue "0.3.1"`.

The input is a chronological pair of comments from one issue, each containing one distinct dotted version, possibly the runtime environment. Tune Ling to decide which versions have an explicit failure report. A formatter writes one query per selected version. Ask for clarification if neither qualifies. A separate QLoRA exercise at the end generates an entire follow-up query.

## Where does the gain come from?

[Download the bundle including features](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-cpu-20261215/ling-issue11-cpu-20261215.zip) and open **新工单复核.html**. Compare with the previous head (上版输出层) and search for `n059`, the correction above. In [n185](https://github.com/threatexpert/ProxyLane/issues/12) the previous model correctly selected 1.5.1 and the new one skipped both versions. The recall-priority setting (优先召回) trades more extra searches for fewer missed reports.

**Primary result.** The updated head gets 156/202 exact sets, the matched native mean 67 and the rule plus character SVM blend 131. Of the 25 additional correct issues versus the blend, 24 come from correctly requesting clarification. On the 116 issues with reports, it gains just one. Review excluded versions when missing reports is costly.

| Method | Exact /202 | Reports /116 | Clarify /86 | Extra | Missed |
|---|---:|---:|---:|---:|---:|
| Rules | 127 | 75 | 52 | 54 | 26 |
| Character SVM | 117 | 63 | 54 | 57 | 41 |
| Rule + SVM | 131 | 79 | 52 | 50 | 25 |
| Native, local | 66 | 56 | 10 | 175 | 15 |
| Native, quote in context | 78 | 56 | 22 | 132 | 21 |
| Native, same two prompts | 67 | 55 | 12 | 154 | 15 |
| Calibration only | 114 | 41 | 73 | 34 | 70 |
| Prior head, 230 issues | 154 | 77 | 77 | 21 | 30 |
| **Updated head, 451 issues** | 156 | 80 | 76 | 21 | 27 |
| Updated, recall priority | 152 | 81 | 71 | 29 | 23 |
| Blend, recall priority | 125 | 79 | 46 | 69 | 16 |

Both decisions must be correct. The last two columns count versions across 149 reported and 255 other mentions. The tuned model alone was correct on 100 issues versus 11 for native alone, a 44.06-point gain. Against the blend the split is 44 to 19, or +12.38 percentage points with a 95% interval from +4.95 to +19.80. Against the previous head it is 12 to 10, or +0.99 points with an interval from −3.47 to +5.45. There is one issue per repository. Intervals use 5,000 paired bootstrap samples and are descriptive. **The gain over the prior tuned model is uncertain.**

## Replay saved predictions

Run this cell in the recipe directory with the Python 3.10+ standard library. It checks digests, retrains the conventional controls and saves decisions per issue. For a quick terminal run use `python -B -S fresh_check.py`.

```{code-cell} python
import json
from pathlib import Path
import subprocess
import sys

def run(*args):
    subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", *args], check=True)

run("fresh_check.py")
run("challenge.py")
run("fresh_view.py", "--output", "fresh-replay/issues.html")
run("dialogue_query.py", "--id", "n059")
run("dialogue_query.py", "--id", "n185")
report = json.loads(Path("fresh-replay/results.json").read_bytes())
print(report["slices"]["all"], report["paired"]["hybrid"])
```

**Independent evaluation.** We combined 230 previous training issues and 221 previously evaluated issues into 451 development examples from 389 repositories. The new model is evaluated only on another 202 repositories. The new panel includes 138 newly searched issues and 64 previously indexed but unscored candidates. On newly searched issues alone, both heads get 102/138, the blend 91/138. There are 68 adjacent pairs and 96 pairs beyond the previous length limit. Different authors and components may share a thread. We excluded development repositories and duplicates after masking versions and normalizing whitespace and case, keeping one issue per repository. This sample cannot establish production prevalence or rule out pretraining exposure.

Codex helped clean, train and audit. Three isolated AI readers from the same model family saw only comments, each in a different shuffled order. Reproduction, persistence or explicit agreement with symptoms count. Suggestions, bare questions, environment details alone and resolved cases do not. The reference is the per-comment majority. Among 195 unanimous issues, tuned gets 153 and the blend 127. There are no independent human labels. The 404 public excerpts were checked against the GitHub REST API for source, date and body digest. An optional online spot check is `python -B -S dialogue_source.py --id n059`.

## Train 3,075 parameters on CPU

Mask version numbers. Ask about each comment alone, then show both comments and quote the target with the A/B mapping reversed. The same frozen Ling supplies two 1,536-dimensional states and logit margins. Native averages the aligned margins. Calibration learns two scales and an intercept. Tuning also learns two output projections. At prediction time the model receives no rules, repository, version ordering or previous LoRA.

The bundle's `cache/` directory contains final prompt states and margins from actual GPU runs. For CPU retraining add PyTorch to a Python environment. Tested with PyTorch 2.9.1 on Windows, one CPU thread. Each cache has input, encoder and binary digests. These commands select regularization using five development folds grouped by repository, refit the head and predict without test labels. Use `python -B -S -m unittest discover` for the test suite.

```bash
python -B -S refit.py export
python -B refit.py fit
python -B refit.py predict
python -B -S fresh_check.py --predictions work/scores.jsonl --weights work/head.json --output refitted
```

Training took about 7.7 seconds excluding import. The selected penalty was 0.03. By default predict positive for a margin above zero. The alternative cutoff targets 90% recall using out-of-fold development scores only. Held-out recall rose from 81.9% to 84.6%, below target. Missed versions fell from 27 to 23 while extra searches rose from 21 to 29. The native mean missed just 15 but selected 154 extra versions. Other runtimes can differ numerically.

## Checks added after seeing the main result

All primary decisions, labels and thresholds remain fixed. We searched 205 combinations of rule weight and SVM threshold, using only development-fold exact accuracy for selection. Weight 0.5 and threshold −0.05 scored 130/202. The prespecified blend in the main table performed slightly better. 

For the 116 issues with a reported failure, we also ran all 149 required version queries. A pass requires exact selection and the original thread in the first five results of every required GitHub issue search within its repository. The new head and rules plus SVM both passed 59/116, with 14 unique wins each. The previous head passed 55 and the two-prompt base model passed 40. Even perfect selection would pass only 88. Recovering a known source does not establish the cause of a bug or verify a fix.

## Regenerate features from the official model

The [official model](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) is pinned to `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. Tested on Linux with Python 3.10, CUDA 11.8, one A40, double-quantized NF4 and BF16 compute. Set `RECIPE_GPU` to the UUID of one available device. Downloading uses Linux file locks. Review the model's custom code before loading it. Including model load, the two runs took 454.11 and 331.49 seconds. Peak reserved memory was 10,838 MiB.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
```

```bash
python -B -S refit.py export
python cache_ling.py --model "$MODEL" --inputs work/dev-inputs.jsonl --output gpu-cache/dev
python cache_ling.py --model "$MODEL" --inputs work/test-inputs.jsonl --output gpu-cache/test
python refit.py fit --cache gpu-cache --output gpu-refit
python refit.py predict --cache gpu-cache --output gpu-refit
python -B -S fresh_check.py --predictions gpu-refit/scores.jsonl --weights gpu-refit/head.json --output gpu-check
python dialogue_query.py --model "$MODEL" --repo example/app --policy updated --turns "1.2.0 打不开" "1.2.1 还会吗？"
```

The last command uses the published updated head. Use `--policy recall` to try the other cutoff. Omitting the option retains the original weights for compatibility.

## Historical replay of the original 221 issues

These cells use only the archived predictions and search snapshots. The previous head trained on 230 issues and got 174/221 exact, the native mean 77 and the blend 163. On 121 issues with reports, requiring both exact selection and the original issue in the first five results for every required version gave 69, 37 and 62. These issues now contribute to training and cannot be pooled with the new test. On a separate 63-case forced-choice set native scored 61 or 62 depending on batching, the single-choice head 62 and original LoRA 60. See the [previous tutorial](https://github.com/cai-56/ling-cookbook/blob/7afd8e33e67476659ef787baa4416db8dee3acd7/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite.md).

```{code-cell} python
from dialogue_query import replay

for case in ["d149", "d011", "d131", "d004"]:
    sample = replay(case)
    print(case, *sample["turns"], sep=" | ")
    print(sample["advice"], [q["query"] for q in sample["searches"]])
    print("Ling / tuned / label", sample["native"], sample["selected"], sample["annotated"])
```

```{code-cell} python
import json
from pathlib import Path
import subprocess
import sys

subprocess.run([sys.executable, "-B", "-S", "search_replay.py",
                "--output", "replay", "--html", "replay/issues.html"], check=True)
report = json.loads(Path("replay/results.json").read_bytes())
for metric in ["selection", "top1", "top5"]:
    result = report["gold"][metric]["all"]
    print(metric, result["n"], result["exact"])
print(report["gold"]["top5"]["all"]["paired"]["hybrid"])
```

## Optional exercise · Rewrite an elliptical follow-up

In `example.json` a question about the Python 3.9 release date is followed by “那它什么时候停止维护？” The QLoRA rewrite is “Python 3.9 停止维护的时间”. Copy `data/` and `results/` from the [evaluation bundle](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-issue11-evaluation.zip) and `adapter/` from the [LoRA package](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-lifecycle-adapter.zip) to this directory. Keep the current scripts. The first command is CPU-only. The others use the GPU environment above. The rank-8, alpha-16 run in `train.json` selected step 120 on development data.

```bash
python -B -S evaluate.py score --split test --data-dir data \
  --predictions results/test/predictions.jsonl --output replay/cpu
python evaluate.py rewrite --model "$MODEL" --adapter adapter --dialogue example.json
python train_qlora.py --config train.json --model "$MODEL" --data-dir data --run-dir runs/train
python evaluate.py predict --split dev --model "$MODEL" --data-dir data \
  --train-run runs/train --output replay/dev
```

On 120 templated lifecycle queries with fixed BM25, nDCG@10 was 0.4680 for native rewriting, 0.8165 for concatenated user history and 0.8825 for QLoRA. See the [full study](https://github.com/cai-56/ling-cookbook/blob/6b7438d5efcf65e9c54ca2bbc6c4174970e12379/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite.md) and [17-group replay archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-dialogue-20261214/ling-issue11-dialogue-20261214.zip) for the earlier experiments and limitations.
