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

# Which version should we search for in a two-message Chinese issue?

A version number might identify the environment, the broken release or a working alternative. Searching both numbers uses a request that could help another user. Here we train Ling's output layers to attribute the failure and prioritize searches. We then build GitHub queries with the selected version and a known repository. Start with one CPU replay, then compare the entire queue at equal search budgets.

## Replay a real search

[Issue z140](https://github.com/byJoey/warp-masque-actions/issues/14) mentions 4.19.0 and 4.20.0. All three AI readers attributed the failure to 4.20.0. The historical query `repo:byjoey/warp-masque-actions is:issue "4.20.0"` returned the source at rank 1 among the first five. The 15 December paired model scheduled that query at position 284. The current model scheduled it at 43. This illustration was selected from unanimous, correctly attributed, retrievable cases. A delayed result appears below.

Run the cells in the recipe directory or unpack the [quick archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-early-20261216/ling-issue11-early-20261216.zip) and run `python -B -S case.py`. This uses the Python 3.10+ standard library offline. `case.json` includes the excerpts, features and search responses. The script constructs the two candidate views, computes the output layer again, checks the rank and looks up both positions in the batch replay.

```{code-cell} python
import subprocess
import sys

def run(*args):
    output = subprocess.check_output([sys.executable, "-B", "-S", "-X", "utf8", *args],
                                     stderr=subprocess.STDOUT)
    print(output.decode("utf-8"))

run("case.py")
```

`logit` measures attribution. `before_schedule` includes the historical retrieval factor. `priority` also accounts for the other candidate. A `rank` of zero indicates a miss in the first five. `previous` and `current` are request positions in the two queues.

## Turn two messages into a query

Try a simple failure followed by a successful upgrade.

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```{code-cell} python
run("triage.py")
run("reproduce.py")
```

`10` means to search for the first version only. `00` means to ask for clarification. `example.json` includes the Ling features for these messages. To change the input, regenerate features using the GPU instructions below.

If either message mentions both versions, `focus_pair.py` builds one view for each in first-mention order. It replaces the other version with 【另版】. We mask the target before encoding too. An extra attribution prompt labels the target 甲 and the other version 乙, and repeats the clauses that mention 甲. Ask for clarification if the input has fewer or more than two distinct candidates. Dates and decimal values can be mistaken for versions.

## Which searches are worth the first 100 requests?

Each request uses `repo:owner/project is:issue "version"`. All main comparisons use the same top-five GitHub responses, historical rates R and scheduler. Every method spends the entire specified budget. Coverage counts each issue once, at its first successful search for an affected version. Strict credit requires a nonempty set of affected versions, all of them retrieved, and no other version queried. An extra request can undo strict credit.

```{code-cell} python
from triage import read
from evaluate_triage import report

budget = 100
summary, curves = report(read("snapshot.json"))
print("method            mean 1..100   covered   strict")
for name in ("head1053+R", "joint+R", "rules_svm+R", "calibrated+R",
             "expanded_cal+R", "first+R", "reduced+R", "new+R"):
    counts = curves[name]
    early = summary["methods"][name]["early"]
    print(f"{name:18} {early:10.2f} {counts['covered'][budget]:9} {counts['strict'][budget]:8}")
```

The second evaluation has **320 previously unused repositories**. In 240 issues a message mentions both candidates. The other 80 put them in separate messages. The primary endpoint averages the number of distinct issues recovered across budgets 1 through 100. The exact count at 100 is a separate result. Neighboring budgets are highly correlated.

|Method|Hit@25|@50|@100|@200|Strict@100|Early hits|Early strict|All hits|All strict|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|`native3+R`|19|33|50|79|28|29.87|16.94|94.17|42.39|
|`native_role+R`|15|29|45|72|29|26.46|15.46|88.99|36.55|
|`rules_svm+R`|14|28|53|82|27|28.06|14.58|97.50|37.47|
|`calibrated+R`|16|28|59|84|32|29.27|15.51|98.80|35.89|
|`expanded+R`|15|30|51|83|27|28.20|14.15|96.81|38.17|
|`expanded_cal+R`|17|30|54|84|29|28.85|14.64|97.66|38.29|
|`head1053+R`|19|37|67|95|41|35.26|19.28|103.87|44.16|
|`joint+R`|20|38|70|101|43|37.32|21.75|106.98|49.78|
|`first+R`|20|40|71|105|43|38.83|23.23|107.12|48.89|
|`reduced+R`|23|41|68|102|41|39.29|23.77|107.17|51.18|
|`new+R`|23|42|77|108|51|42.16|27.20|109.85|58.05|

**Start with the early columns.** The early coverage gain over the released paired model `joint+R` is 4.84 issues. The new model leads at 87 budgets, ties at 12 and trails by one at budget 11. It gains 12.89 to 14.10 over four rule and character SVM variants, and 12.29 over native three-prompt scoring `native3+R`. `native_role` uses the native attribution answer on comparison cases. `expanded` and `expanded_cal` use the additional training views. The latter tunes the rule weight and scale. `reduced` refits on the same data without the extra prompt, matching the previous four forward passes per candidate. Inference costs otherwise vary.

The table gives individual two-sided 95% intervals from 5,000 paired repository bootstrap draws without multiplicity correction. Six of the seven prespecified early coverage comparisons have positive lower bounds. The interval against the intermediate `first+R` model crosses zero, so the seven-way criterion remains unmet. The full range spans budgets 1 through 640. Its coverage interval against the released model also crosses zero.

|New minus control|Early hits|Early strict|All hits|All strict|
|---|---:|---:|---:|---:|
|`joint+R`|+4.84 [+0.77, +8.74]|+5.45 [+1.48, +9.45]|+2.87 [-0.13, +5.94]|+8.27 [+4.06, +12.47]|
|`head1053+R`|+6.90 [+2.22, +11.48]|+7.92 [+3.03, +12.87]|+5.98 [+2.66, +9.58]|+13.89 [+9.20, +18.77]|
|`first+R`|+3.33 [-0.35, +7.32]|+3.97 [+0.01, +7.96]|+2.74 [+0.03, +5.49]|+9.16 [+5.20, +13.35]|
|`rules_svm+R`|+14.10 [+8.38, +19.54]|+12.62 [+6.90, +17.99]|+12.35 [+7.62, +17.22]|+20.58 [+14.12, +27.16]|
|`calibrated+R`|+12.89 [+7.44, +18.12]|+11.69 [+6.25, +16.88]|+11.05 [+6.61, +15.64]|+22.16 [+15.87, +28.59]|
|`expanded+R`|+13.96 [+8.28, +19.27]|+13.05 [+7.35, +18.51]|+13.04 [+8.13, +18.16]|+19.88 [+13.34, +26.50]|
|`expanded_cal+R`|+13.31 [+7.80, +18.53]|+12.56 [+7.18, +17.82]|+12.19 [+7.44, +17.22]|+19.76 [+13.38, +26.27]|
|`native3+R`|+12.29 [+6.72, +17.92]|+10.26 [+4.10, +16.48]|+15.68 [+9.53, +21.73]|+15.66 [+7.89, +23.68]|
|`native_role+R`|+15.70 [+10.86, +20.59]|+11.74 [+7.19, +16.50]|+20.86 [+15.23, +26.51]|+21.50 [+13.71, +29.53]|
|`reduced+R`|+2.87 [+0.62, +5.64]|+3.43 [+1.10, +6.12]|+2.68 [+0.32, +5.19]|+6.87 [+3.32, +10.54]|

## Did we recover the right issue earlier?

For a retrievable issue with one affected version, strict credit starts at the correct query and ends just before the irrelevant query. Replace these positions with the new positions in both possible orders, then average each contribution. Count dual failures separately. This decomposes the scoring rule.

```{code-cell} python
run("timing.py", "--baseline", "joint+R")
```

|Budgets|Coverage Δ|Strict Δ|Required timing|Extra timing|Dual|Earlier|Later|
|---|---:|---:|---:|---:|---:|---:|---:|
|1–100|+4.840|+5.450|+4.895|+0.555|+0.000|53|35|
|1–640|+2.870|+8.272|+2.510|+4.757|+1.005|83|53|

The comparator is `joint+R`. Changing the timing of the correct single-failure query accounts for 89.8% of the early strict gain. Over all budgets, postponing extra queries remains the largest contribution. Earlier and later counts in the first row cap first hits at position 101. Both methods eventually find 138 issues. Of the 165 with reported failures, 129 have all required versions retrievable in the first five.

In [z142](https://github.com/rachpt/lanzou-gui/issues/131), 0.5.1 is the software version and 12.24 looks like a date in context. Both became candidates. The correct search moved back from position 3 to 98. Ask what the numbers refer to in ambiguous cases.

## Refit and verify on CPU

1. Extract the [standalone full archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-early-20261216/ling-issue11-early-cpu-20261216.zip) into an empty directory. Run `python -B -S reproduce.py` to verify the hashes, 24 tests and all budgets. Open `coverage.html` offline to switch methods, drag the budget slider and inspect ranks and positions.
2. In a separate environment with PyTorch 2.9.1 and NumPy, run `python -B reproduce.py --refit --bootstrap`. The reference run used Python 3.13.5. It refits both branches and a control without the attribution prompt and checks weights, scores, decisions, rankings and requests. It checks the queue separately because floating-point scores may vary.
3. Run `python -B audit.py` to independently reconstruct the curves and paired intervals from the votes, top five and scores. For the timing breakdown alone, run `python -B -S timing.py`.
4. To check training sensitivity, run `python robustness.py --fit --out folds` then `python robustness.py --out folds` on a fresh directory. Each fit drops one group of training repositories. Comparator weights and R stay fixed.
5. Optionally run `python -B -S verify_source.py --id z140` online. The public text may change. The offline replay does not contact GitHub.

## Train the model

- **Separate messages.** Freeze NF4 Ling-3.0-tiny and use three questions and token pooling. Select 360 of the original 1,273 training pairs by hash. Join each pair to create a harder training view. Keep its labels and repository fold. Fit a projection with 9,221 parameters and nine ranking parameters.
- **Two versions in one message.** After closing the first evaluation, use its 180 real comparison cases for development along with the 360 merged training views. Add the 甲/乙 attribution representation. Weight a real case three times as much as a merged one. Fit 12,304 parameters including the ranker. Train this ranker on out-of-fold scores from five groups and only the 180 real cases' logged searches. Each input uses one branch.
- **Loss.** Binary cross entropy teaches which candidates have reported failures. On a single failure, a paired loss favors the affected version over the other. A smooth approximation to rank rewards full coverage, strict credit and early first hits. See `config.json` for weights. The current case's votes and search results are reserved for offline checks at test time.
- **Scheduling.** Apply a sigmoid and multiply by R, fixed from 823 earlier logged pairs. When the first digit follows v or V, another English letter, or anything else, the rates are about 0.147, 0.290 and 0.944 respectively. Multiply the lower score by `1 - 0.75 × higher score`. Sort descending and break ties with `SHA256(id|slot)`. The model has no input field for the repository, raw version number or actual search result.

**Locate the gain.** Removing R on both sides leaves +5.14 early recoveries with interval [+0.94, +9.09]. The new projection with the previous ranker covers 43.26 early. The previous projection with the new ranker covers 37.74. The complete model fixed before this test covers 42.16, below the first swap, and gains 2.13 full-range strict credits over that swap.

**Separate version choice from search.** Run the additional diagnostic `python -B -S attribution_check.py` in the full archive. Without R or scheduling the current model puts the affected version first on 98 of 119 single-failure issues. The previous model gets 91 and calibrated SVM 75. The two models are uniquely right on 16 and 9 respectively, two-sided sign test p=0.23. In threshold mode without a budget, exact choices rise from 178 to 212, requests fall from 310 to 177 and missed versions rise from 37 to 80. Use the budget queue with human review where omissions are costly.

## What should transfer?

The earlier 260 issues informed development. On the first 320 additional repositories, the intermediate model raised early coverage only from 35.43 to 36.35. Full coverage fell from 107.57 to 107.07. We kept that result and moved only its 180 same-message cases into training. The second sample excludes earlier repositories and repeated version-masked texts. Replaying subsets separately against the released model, early coverage gains 5.12 on 240 same-message cases and loses 0.02 on 80 separate-message cases. Dropping each of five training groups and refitting gives overall early gains from 3.75 to 5.52. These fits overlap.

Each issue supplies two chronological public Chinese messages. The authors may differ. Messages may include the opening post or nonconsecutive comments. In the second evaluation 242 pairs were adjacent, 68 had a search returning more than five candidates and 204 had one message containing no version. Each evaluation has 320 issues. Only the second sample independently tests the final model. The stress-test quotas may differ from real traffic. Finding the source in a known repository measures verification of a version-specific query. Open-domain rewriting and successful repairs remain untested.

**Data and AI assistance.** I used Codex for collection, training, debugging, tests and writing. In each round three isolated AI readers from the same model family read the two original excerpts in different orders. The reference is the majority per candidate. They agreed on the entire decision for 289 of the second sample. Human labels are still needed. All 640 source messages in that sample were checked via REST. The full archive includes independent human ballots and adjudication instructions under `blind/`. See the [release](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-early-20261216) for the protocol, sampling details and replay files.

## Export features from the base model

Review the custom code in the [official model](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) before running it. The reference environment used Linux, Python 3.10, CUDA 11.8, one A40, double-quantized NF4 and BF16. Both encoding jobs for the second test together took 464.4 seconds with 10,840 MiB peak reserved. Set `RECIPE_GPU` to the selected card's UUID. Save the example above in UTF-8 as `mine-raw.jsonl`, one pair per line. Replace the repository name in the command.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python -B -S -X utf8 focus_pair.py mine-raw.jsonl > mine.jsonl
python encode_ling.py --model "$MODEL" --inputs mine.jsonl --output mine.bin
args=()
if grep -q '【另版】' mine.jsonl; then
  python role.py --model "$MODEL" --inputs mine.jsonl --output mine-role.bin
  args=(--roles mine-role.bin)
fi
python -B -S triage.py --inputs mine.jsonl --states mine.bin "${args[@]}" --repo owner/project
```

Add `--budget 1` for the first request. Omit the budget for per-issue decisions with varying request counts. For multiple projects replace `--repo owner/project` with `--projects projects.json` using a mapping like `{"demo1":"owner/project"}`. Re-export to fresh paths if input or row order changes. The commands print queries without submitting them.

In the full archive you can rebuild the four groups of features used by this model. The last step verifies decisions and rankings. Historical controls use archived data. Hardware, quantization and batch composition can change numerical results.

```bash
for part in dev practice adapt test; do
  python encode_ling.py --model "$MODEL" --inputs "records/$part-inputs.jsonl" --output "$part-new.bin"
done
for part in practice adapt test; do
  python role.py --model "$MODEL" --inputs "records/$part-inputs.jsonl" --output "$part-new-role.bin"
done
python train_triage.py --states dev-new.bin --practice-states practice-new.bin \
  --adapt-states adapt-new.bin --practice-roles practice-new-role.bin \
  --adapt-roles adapt-new-role.bin --output trained.json
python -B comparison.py --states test-new.bin --roles test-new-role.bin --weights trained.json --output scored.json
python -B -S evaluate_triage.py --predictions scored.json
```

[Previous paired ranker](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-joint-20261215) · [Earlier generative QLoRA](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
