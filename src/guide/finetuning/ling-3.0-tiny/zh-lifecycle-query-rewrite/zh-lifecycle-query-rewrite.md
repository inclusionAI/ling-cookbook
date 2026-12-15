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

# Choosing which versions to search with Ling-3.0-tiny

Both comments in [p131](https://github.com/vocoder712/OpenUtauMobile/issues/5) end in a question mark. The first asks if a bug persists in 1.0.7. The second describes a failed attempt on 1.1.3 with permissions already granted. The two-prompt base, the rules/SVM blend and both earlier projections queried both versions. The new decision head requested only the second version. The original thread was fourth in the recorded results.

```text
repo:vocoder712/openutaumobile is:issue "1.1.3"
```

There is a counterexample in [p016](https://github.com/yuping1989/YPTabBarController/issues/31). The first comment reports a failure in 2.4.1 and the second a fix in 2.4.3. The new head missed both comments while the older heads and blend correctly queried the first. A workflow where misses are costly needs review of omitted versions.

Use two chronological comments from one Chinese software issue. Each contains a distinct dotted version candidate. A simple pattern can also match metrics. The authors may differ. Ling learns which versions have explicit failure reports. Code formats the query or requests clarification. A version can refer to the environment. Returning the original thread does not verify a cause or a fix.

## Start with the standard library

Run in the tutorial directory with Python 3.10+. The compact snapshots store query permutations, binary choices, labels, sources and search ranks. The next cell replays every budget and displays the outcome at 100 requests. Use `python -B -S pair_replay.py --bootstrap` for intervals.

```{code-cell} python
from pathlib import Path
from pair_replay import replay

for snapshot in ("pair_snapshot.json", "priority_snapshot.json"):
    r, curves = replay(Path(snapshot))
    print(snapshot, r["n"], "issues,", r["positive"], "with a report")
    for method in ("native", "hybrid451", "hybrid", "control", "old230",
                   "old451", "old230Policy", "old451Policy", "raw", "tuned"):
        row = r["methods"][method]
        print(method, "at 100", curves[method]["issues"][100],
              "mean", row["avg"], "strict", row["strict"])
```

In the [replay archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-reviewed-20261215/ling-issue11-reviewed-20261215.zip), open **成对检索复核.html** or **双问排序复核.html**. The offline viewers offer a budget slider, comparison methods and original comments for wins and regressions. Only explicit clicks on source links require the network.

## Two questions

**Strict retrieval** requires selecting all and only reported versions and finding the original thread in the first five GitHub issue results for every selected version within the same repository. A miss or an extra lookup fails the issue. No-report cases are excluded.

**Batch coverage** counts an issue once when at least one required version recovers the original thread within the first five results. Take the top B version positions sorted by score. To avoid spending two early requests on one issue, multiply the lower probability by `1 − 0.75 × higher probability`. Average the count across all integer budgets from 1 to 2N, weighting each equally. Only lookup counts are matched. Model compute is additional.

Strict and exact counts use per-issue decisions. Misses and extras count versions. The raw row uses a zero cutoff. The new policies use a dedicated decision head. An extra native three-prompt baseline on the first panel averaged 89.10 recoveries and passed 44 strict cases.

### First panel · 240 unseen repositories

| Method | Covered at 100 | Mean covered | Strict / 143 | Exact / 240 | Missed | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Native, two prompts | 68 | 90.84 | 50 | 77 | 13 | 199 |
| Original rules + SVM (451) | 67 | 95.56 | 79 | 163 | 37 | 48 |
| Retrained rules + SVM (653) | 66 | 96.35 | 76 | 168 | 43 | 35 |
| Tuned controls (653) | 72 | 98.62 | 78 | 167 | 35 | 48 |
| 230 head | 77 | 101.29 | 84 | 190 | 35 | 17 |
| 451 head | 72 | 100.21 | 85 | 191 | 36 | 15 |
| 230 with scheduler | 85 | 103.25 | 84 | 190 | 35 | 17 |
| 451 with scheduler | 84 | 102.49 | 85 | 191 | 36 | 15 |
| New ranking scores alone | 78 | 100.82 | 86 | 189 | 35 | 18 |
| **New policies** | 87 | 103.18 | 91 | 199 | 28 | 15 |

The strict model passed 12 more issues than the 451-example rules/SVM blend. Against the retuned blend trained on 653, it won 24 and lost 11, gaining 9.09 percentage points with a paired 95% interval from +1.40 to +17.48. Even perfect selection would pass only 118 of the 143 reported issues.

Average coverage rose from 101.29 for the earliest head to 103.18 for the new pipeline. The same scheduler gave the earliest head 103.25. The new raw scores alone averaged 100.82. This motivated a separate second experiment on ranking quality.

### Second panel · 160 additional repositories

We kept the strict decision head and redesigned ranking after inspecting the first experiment. We did not use any of those 240 labels for fitting, threshold selection or testing the new ranking weights. We report the panels separately. The second panel only ran two prompts. The interval code was corrected to skip the unavailable three-prompt baseline. Predictions remained byte-identical.

| Method | Covered at 100 | Mean covered | Strict / 84 | Exact / 160 | Missed | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Native, two prompts | 44 | 49.15 | 28 | 51 | 10 | 123 |
| Original rules + SVM (451) | 52 | 51.72 | 35 | 113 | 32 | 22 |
| Retrained rules + SVM (653) | 52 | 52.37 | 34 | 110 | 36 | 20 |
| Tuned controls (653) | 52 | 53.89 | 35 | 110 | 32 | 24 |
| 230 head | 60 | 56.18 | 45 | 133 | 22 | 7 |
| 451 head | 57 | 56.03 | 44 | 131 | 21 | 8 |
| 230 with scheduler | 61 | 56.69 | 45 | 133 | 22 | 7 |
| 451 with scheduler | 61 | 56.81 | 44 | 131 | 21 | 8 |
| New ranking scores alone | 60 | 56.29 | 45 | 130 | 21 | 10 |
| **New policies** | 61 | 56.38 | 47 | 130 | 17 | 13 |

**Raw ranking.** The two-prompt ranker gained 0.11 and 0.27 issues over the 230 and 451 heads. The respective 95% intervals were [−0.70, +1.01] and [−0.52, +1.16]. Against the retuned control's raw scores, the gain was 3.47 [+1.25, +5.90]. At 100 requests all three learned heads with the same scheduler covered 61 issues. Over all budgets, the new one trailed the two scheduled controls by 0.31 and 0.44 issues. Both intervals included zero. There is no clear coverage advantage over the earlier heads.

**Strict retrieval.** The decision head passed 47/84, versus 35 for the retuned blend. It gained 14 and lost 2, a 14.29 percentage point difference [+5.95, +23.81]. The two policies issued 101 and 97 requests. Perfect selection could recover 61. The adjacent-comment subsets scored 41/64 versus 35/64 and 23/40 versus 17/40. Using the ranker directly at its development cutoff would pass 49 with five extra requests. We keep the planned 47 as primary. Overall exact selection was lower than for the two older heads.

### How many complete recoveries fit into the same budget?

We also checked strict retrieval at each prefix of the same request queues. An extra query for an unreported version can cost a previous success. The table averages strict counts at all budgets independently of the per-issue thresholds above.

| Panel | New | 230 scheduled | 451 scheduled | Tuned control |
|---|---:|---:|---:|---:|
| First · 1 to 480 | 63.53 | 64.93 | 62.92 | 59.18 |
| Second · 1 to 320 | 38.88 | 35.20 | 34.85 | 30.93 |

Paired intervals against the two identically scheduled earlier heads were [+1.53, +5.89] and [+2.30, +5.84] on the second panel, versus [−3.12, +0.29] and [−1.18, +2.42] on the first. These intervals are an additional check of recorded curves after seeing the main results. For broad coverage, keep an earlier order if preferred. For complete recovery without extras, try the second panel's two-prompt ranker.

### Check whether a dotted number is a version

The sampler checks syntax. In the second panel [u001](https://github.com/whai362/PSENet/issues/45) uses 0.6 and 2.3 for frame rates. [u123](https://github.com/eriklindernoren/PyTorch-YOLOv3/issues/202) refers to mAP. These numbers also match. The main tables keep the original denominators. A post-hoc check requires at least three numeric components in both comments. The table counts strict recoveries.

| Subset | Native | Tuned blend | 230 head | 451 head | New decision head |
|---|---:|---:|---:|---:|---:|
| First, 99 issues with 58 positives | 21 | 36 | 42 | 41 | 45 |
| Second, 68 issues with 35 positives | 13 | 13 | 21 | 20 | 22 |

This discards legitimate short versions and cannot validate every longer number. We also swept all single cutoffs for the native two-prompt scores on each full test set. Even the most favorable test-informed cutoffs passed only 71 and 30 issues. These optimistic ceilings help check whether the gain could be explained by threshold selection alone. No such cutoff is deployed.

Use `python -B -S version_review.py` in the new main ZIP for this analysis. For new input, `python -B -S version_review.py --inputs incoming.jsonl --out mine` separates short or malformed cases into `mine/review.jsonl` for review. Only export features for the retained `mine/test-inputs.jsonl`.

## Training

The original 230 issues retain their first labels. Two previously evaluated panels of 221 and 202 now contribute majority labels. Six decisions changed in the 221 panel. These 653 issues span 591 repositories. Use five repository-grouped folds. The 423 historical issues with saved ranks are the only ones used to select on out-of-fold retrieval. Both new panels exclude previous repositories and repeated comments after masking versions and whitespace normalization. Keep one issue per repository.

1. Freeze NF4 Ling, replace dotted versions with a placeholder and ask once locally and once with the two comments and reversed answer options. Each prompt yields 1,536 values. The native baseline averages aligned A/B margins. The strict head learns two projections, two scales and one bias, or 3,075 parameters. Development chose a penalty of 0.01 and cutoff of −0.2.
2. The first ranking experiment added a prompt about the author of the failure report and used its final state plus another six layers earlier. We selected on scheduled coverage. For the second experiment, we selected on raw coverage. The selected ranker uses the original two prompts, subtracts 0.3 times the other comment's state and mixes 35% individual binary loss with 65% pairwise logistic loss. The latter encourages a positive comment to outrank a negative one. The strict policy retains its original cutoff.
3. All methods share the same recorded issue searches. Controls include rules, a character SVM, their fixed blend and a blend with training-only weight, scale, cutoff and scheduler selection. The learned projections see no repository name, issue number, rule score or version order.

Three isolated readers from the same AI family read comments in independent orders for each panel. Votes were unanimous on 225 and 146 issues respectively. Independent human labels remain unavailable. Comment hashes and timestamps were checked via another endpoint. Search terms, dates and available pages limit generalization. Not all pairs are adjacent. Intervals use 5,000 paired repository resamples and are descriptive. Codex assisted with data collection, implementation, training, verification and writing.

## From replay to new issues

Use the root of the extracted [main archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-reviewed-20261215/ling-issue11-reviewed-20261215.zip). Rebuild the compact snapshots against full recorded predictions. The second panel uses the files under `reserve-report/`. These steps use the standard library.

The main archive includes the exact GPU states for this one example. Run the following command in the extracted folder before installing anything. The verified decision is `10`, requesting version `2.1.3` only. Keep the original JSONL bytes between feature export and projection.

```bash
python -B -S priority_queue.py --data demo --repo owner/project --output demo-check.jsonl
python -B -S pair_replay.py --rebuild
python -B -S pair_replay.py --snapshot priority_snapshot.json --rebuild
python -B -S budget_check.py --output checked-first
python -B -S -m unittest discover
```

Extract the [state archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-paired-20261215/ling-issue11-states-20261215.zip) into the same directory. PyTorch 2.9.1 on CPU is sufficient for fitting. The standard library handles projection from saved states. The last two commands generate per-issue decisions or a prioritized request list without making network requests.

```bash
python -B train_pair.py --output cpu.json
python -B rank_fit.py --output cpu-rank.json
python -B -S predict_pair.py --weights cpu.json --output cpu.jsonl
python -B -S budget_check.py --predictions cpu.jsonl --output cpu-first
python -B -S reserve_check.py --strict cpu.json --ranking cpu-rank.json --output cpu-second
python -B -S priority_queue.py --output decisions.jsonl
python -B -S priority_queue.py --budget 100 --output requests.jsonl
```

Use `--budget 100 --order-by old451Policy` to retain the 451 head with the same scheduler. Other options include `old230Policy`, `old230`, `old451` and `raw` for the earlier scheduled head, the original two orders and the new unscheduled ranking. Only queue order changes. The new decision head still supplies `strict_selected`.

## Regenerate the features on a GPU

Use the [official checkpoint](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) at `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. Inspect its custom code before running. The recorded runs used Linux, Python 3.10, CUDA 11.8, one A40, double-quantized NF4 and BF16 with peak reservation of 10,838 MiB. Set `RECIPE_GPU` to the selected GPU UUID. Start with a clean copy of the main archive. Repeat the CPU steps above after feature extraction.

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
python cache_ling.py --model "$MODEL" --inputs work/dev-inputs.jsonl --output experiment/cache/first
python cache_ling.py --model "$MODEL" --inputs work/test-inputs.jsonl --output experiment/cache/second
python perspective.py --model "$MODEL" --inputs experiment/dev-inputs.jsonl --output experiment/cache/devplus
python cache_ling.py --model "$MODEL" --inputs experiment/test-inputs.jsonl --output experiment/cache/test
python perspective.py --model "$MODEL" --inputs experiment/test-inputs.jsonl --output experiment/cache/testplus
python cache_ling.py --model "$MODEL" --inputs reserve/test-inputs.jsonl --output reserve/cache/test
```

For new inputs put one JSON object per line in `mine/test-inputs.jsonl`. With the selected two-prompt ranker, one feature export suffices. Replace `owner/project` with the intended repository. Use `--budget` for prioritization.

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```bash
python cache_ling.py --model "$MODEL" --inputs mine/test-inputs.jsonl --output mine/cache/test
python -B -S priority_queue.py --data mine --repo owner/project --output mine/actions.jsonl
```

## Earlier panels now used in training

The following cells replay the old heads and their original 202- and 221-issue evaluations. Neither panel is counted as a new test. The [earlier tutorial](https://github.com/cai-56/ling-cookbook/blob/f99404bedb447c9a672df8cfa1cc6b271f56bb7e/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite.md) preserves sampling details, alternative thresholds and regressions.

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
