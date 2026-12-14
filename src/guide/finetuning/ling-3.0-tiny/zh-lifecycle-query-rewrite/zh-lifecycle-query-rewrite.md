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

In [this issue](https://github.com/Moriafly/SaltPlayerSource/issues/1178), a user reproduced the problem on Steam version 1.4.20. A later comment asks if it persists in 1.7.0 EA. Only the first comment reports a failure. Native Ling searches both versions, while a rule and character SVM blend selects neither. Tuning the output layer gives `repo:moriafly/saltplayersource is:issue "1.4.20"`. The source thread was the first search result.

This recipe covers two parts of conversational retrieval. First choose which constraints the evidence supports. A separate QLoRA exercise at the end turns a follow-up into a stand-alone query. The two experiments use different weights, data and metrics.

## Inspect one correction and one error

[Download the review bundle](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-search-20261214/ling-issue11-search-20261214.zip) and open **工单复核.html** to compare methods and labels or inspect individual errors. The offline viewer uses saved scores and search snapshots. Only outgoing links open GitHub. Run the cells in the recipe directory with Python 3.10+ and its standard library.

Each input has two chronological comments with one distinct dotted version per comment. The two bits select searches in that order. Search both if both report failures. Ask for clarification if neither does.

```{code-cell} python
from dialogue_query import replay

for case in ["d149", "d011", "d131", "d004"]:
    sample = replay(case)
    print(case, *sample["turns"], sep=" | ")
    print(sample["advice"], [q["query"] for q in sample["searches"]])
    print("Ling / tuned / label", sample["native"], sample["selected"], sample["annotated"])
```

- **d011** requests localization. The model mistakes the second request for a failure. Searching 2.9.12 still returns the thread, so rank alone misses this error.
- **d131** calls for two searches. In **d004**, the correct version 1.3.3 fails to return the source in the top five.

## Recompute from saved scores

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

The shell equivalent is `python -B -S search_replay.py --output replay --html replay/issues.html`. Use `python -B -S -m unittest discover` for tests. This checks input hashes, provenance records and prediction alignment, refits the SVM and scores all methods. Use the GPU section for new model predictions.

| Method | Exact set /221 | Adjacent /81 | Clarify /100 | Top 1 /121 | Top 5 /121 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Failure and negation rules | 151 | 54 | 74 | 40 | 58 |
| Character SVM | 144 | 56 | 81 | 30 | 48 |
| Rule and SVM blend | 163 | 58 | 82 | 41 | 62 |
| Native Ling, local question | 63 | 27 | 10 | 19 | 39 |
| Native Ling, quote in context | 92 | 40 | 32 | 26 | 43 |
| Native Ling, two-view mean | 77 | 33 | 21 | 17 | 37 |
| Two scales and bias only | 136 | 60 | 79 | 29 | 42 |
| **Tuned Ling output layer** | **174** | **66** | **84** | **43** | **69** |

**Exact set is primary.** A correct issue requires all and only versions with a reported failure. Against the matched native mean, the tuned model alone was correct 102 times and native alone 5 times. The net gain against rules was 23 issues, or 10.41 percentage points with a 95% interval from 4.17 to 16.82. Against the blend the gain was 11 issues with an interval from −0.48 to 10.80 points. Intervals use 5,000 paired repository bootstrap samples and are descriptive.

**Retrieval uses only 121 positive issues.** Require exact selection and the source issue among the first one or five results for every required query. Clarification on the other 100 issues gets no retrieval credit. Perfect selection reaches at most 97 issues at five and 60 at one.

- At five, tuning recovers 50/82 single-report and 19/39 double-report cases. Native two-view gets 22/39 on the latter. On the first 23 sampled single-report issues the tuned model and rules tied at 13. On the remaining 59 they achieved 37 and 30. All decisions were kept fixed.
- The top-five gain over the native mean is 32 issues, with an interval from 17.21 to 35.83 points. The intervals against rules and the blend are 0.00 to 17.95 and −1.69 to 13.39 respectively.
- One search per selected version gives 320 proposed searches for the native mean (172 extra versions, 12 missed), 162 for tuned (30 extra, 28 missed) and 153 for the blend (29 extra, 36 missed). Review excluded versions when missed reports are costly.

## Data audit

There are 230 training issues from 183 repositories and 221 test issues from 206 other repositories. One chronological pair per thread, 81 adjacent. Authors may differ. A version can name the runtime environment. Active failures, reproduction or agreement with symptoms count. Questions, suggestions, environment details alone and resolved cases do not. See `dialogue/protocol.txt` and `dialogue/labels.jsonl`. Sampling favors short version discussions. Pretraining exposure is possible.

Codex helped clean, label and verify excerpts, run training and write the evaluation. Three isolated AI reviewers from the same model family saw only the two comments. Per-turn majority agreed with the initial set on 215/221 issues. With those votes the tuned model gets 174/221 exact and 71/122 at five. There are no independent human labels. We re-fetched 442 public comments and saved SHA-256 receipts. For an optional online spot check use `python -B -S dialogue_source.py --id d149`.

GitHub issue searches used `repo:owner/name is:issue "version"` and the first five issues in default relevance order. Both versions were checked on 60 IDs selected by hash. We added 115 queries for versions marked positive by either annotation and then the remaining 207, covering all 442 positions in `dialogue/search*.jsonl`. This extends the same test. Indexes change. Finding the source does not establish causality or a fix.

At the version level, 135/160 reported versions and 228/282 other versions returned the source at five. Counting selected, reported and retrieved versions per proposed search gives 109/162 tuned, 123/320 native mean, 106/174 rules and 103/153 blend. Native retrieves more reported versions in total. This diagnostic permits partial success on a thread and is separate from exact issue scoring.

## Run new inputs and train on GPU

Replace both versions with a shared placeholder. Ask a local question for each comment, then show both comments and quote the target, reversing the second A/B mapping. Average aligned margins for native. Calibration learns two scales and a bias. Tuning adds two 1,536-dimensional output corrections for 3,075 parameters total. Five folds grouped by repository selected penalty 0.03 before refitting. Select positive scores. The issue model uses no LoRA, rule, version ordering, repository or test label as input.

Use the [official model](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) at revision `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. Tested on Linux, Python 3.10, CUDA 11.8 and one A40 with double-quantized NF4 and BF16 compute. Set `RECIPE_GPU` to the UUID of one available device. Downloading uses a Linux file lock. Review the model repository's custom code before loading. See `dialogue/training.json` and `fit_dialogue.py`. The first example uses the bundled `dialogue/dialogue-head.json`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python dialogue_query.py --model "$MODEL" --repo example/app --turns "1.2.0 打不开" "升级到 1.2.1 正常了"
python fit_dialogue.py --model "$MODEL" --inputs dialogue/train-inputs.jsonl \
  --labels dialogue/train-labels.jsonl --output fitted
python fit_dialogue.py --model "$MODEL" --inputs dialogue/inputs.jsonl \
  --weights fitted/dialogue-head.json --output predicted
python -B -S search_replay.py --predictions predicted/external.jsonl --output fresh
```

Including loading, the training and test runs took 349.09 and 285.83 seconds. Peak reserved memory was 10,834 MiB. Batch composition can flip borderline cases. On a separate 63-issue forced-choice study native scored 61 or 62 depending on batching, the single-selection head 62 and earlier LoRA 60. Those results are excluded from the table.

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
