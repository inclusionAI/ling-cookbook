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

# Which version should we search for first?

An issue can mention a runtime version next to the release that actually failed. An upgrade can also leave both releases broken. This recipe uses Ling-3.0-tiny to identify the affected set and prioritize GitHub issue searches across a batch. It assumes the repository is known and generates a quoted query for each selected version.

## Why keep the v in a version string?

In [public report p083](https://github.com/terwer/siyuan-plugin-picgo/issues/360), a local PicList integration fails with v3.0.9. A reply suggests upgrading to 1.10.1. Search the failing version first. The quoted query `"3.0.9"` misses the source in the first five hits. The query `"v3.0.9"` ranks it first. Each costs one request.

Run the next cell from the recipe folder or open workshop.html in the [offline demo](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-rank-20261216/ling-issue11-rank-20261216.zip). Toggle spelling while keeping every queue and the historical recovery estimates fixed. In the output, the number next to a version is its position in the request queue. A source rank of zero means the original issue was absent from the five results.

```{code-cell} python
from first_hit import run as replay_queue

replay_queue(100, 'p083', '300')
replay_queue(100, 'p083', '300', prefix=True)
```

### Pick a queue for your objective

Try the first ranker for coverage. Keep [e241f364](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-full-20261216) for strict results under a tight budget. Both keep the attached letter prefix and issue exactly one query per slot. In the CPU bundle, `plan_queries.py` uses the previous queue by default. Choose `--method first` to try the first ranker or `--bare` for numeric queries.

The two studies use separate public repositories and two chronological messages per issue. Of 740 issues, 300 introduce versions in separate messages and 118 report two failures. These subsets can overlap. A shared spelling change raises the final number of recoverable sources from 185 to 205 and 130 to 145. Only the first study added this diagnostic after seeing the primary result. The second specified it before voting and search. Both queues below use the same spelling, fixed recovery table, scheduler and budgets.

|Study|Previous coverage|First ranker|Coverage difference|Strict difference|Share from later extra queries|
|---|---:|---:|---:|---:|---:|
|440 issues, 880 budgets|163.784|164.765|+0.981 [0.245, 1.738]|+1.692 [0.017, 3.342]|29.0%|
|300 issues, 600 budgets|113.793|115.360|+1.567 [0.850, 2.372]|+0.923 [−0.288, 2.187]|2.1%|

Means cover all positive budgets. Intervals are marginal paired 95% percentiles from 5,000 repository resamples, without multiplicity correction. The first ranker saves 863 and 940 request positions in total. Both area measures beat four hybrid SVM controls. The second strict interval crosses zero. Its first-100 strict mean drops by 1.19 relative to the previous model. Treat the 2.1% estimate cautiously.

### What does the trained output layer contribute?

Run `python -B -S first_board.py` in the [standalone check](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-rank-20261216/ling-issue11-timing-20261216.zip). Both studies use `first` for the first ranker, `previous` for e241f364 and `only head` for the isolated output layer. Native Ling averages decision scores over three prompts. The isolated layer uses frozen Ling representations, lexical cues and the shared priority mapping, with no blending or manual score adjustment. All methods share the prefix rule, recovery estimates, scheduler and budgets. Coverage counts issues retrieved via at least one failing version. Strict retrieval requires every failing version and no extra request. The @100 columns report counts after 100 requests. The means average counts over all positive budgets.

|Issues|Queue|Covered @100|Strict @100|Mean covered|Mean strict|
|---:|---|---:|---:|---:|---:|
|440|Native Ling|66|33|136.082|63.917|
|440|Matched rules + SVM|67|39|145.897|65.911|
|440|Previous|83|60|163.784|98.041|
|440|Isolated head|84|63|164.486|102.186|
|440|First ranker|86|60|164.765|99.733|
|300|Native Ling|53|27|96.743|43.760|
|300|Matched rules + SVM|67|41|107.162|59.628|
|300|Previous|74|55|113.793|74.452|
|300|Isolated head|78|55|115.823|76.623|
|300|First ranker|78|52|115.360|75.375|

Relative to native Ling, the isolated layer adds 28.405 and 19.080 covered issues on average and 38.269 and 32.863 strict successes. Relative to a lexical-only refit it adds 15.075 and 10.002 covered issues. Against the previous model, the interval includes zero for coverage on 440 issues [−0.526, 1.880] and for strict retrieval on 300 [−0.188, 4.558]. These supplementary comparisons leave some differences unresolved.

Run `python -B -S timing_check.py` for the paired intervals. After removing the contribution from deferring extra queries, the first ranker still gains 1.201 [0.317, 2.170] and 0.904 [0.155, 1.668] strict successes over the previous queue, mostly by completing both failures earlier. Run `python -B -S ablation.py PATH_TO_CPU_KIT` with an extracted CPU kit to verify the native and isolated queues.

### Primary numeric-only comparison

The first ranker on 440 issues gains 1.04 in early coverage, only 0.025 overall and 0.603 in strict retrieval. Later extra queries account for 81.5% of strict improvement. Both overall intervals include zero. After observing errors that reversed two single-failure pairs, a second attempt constrained the candidate order before scheduling. On 300 new issues it gains 0.540 in coverage and loses 0.638 in strict retrieval. Both intervals include zero. In the replay, new denotes each study's own candidate. The first ranker is called attempt in the second study.

We train output layers on 2,173 genuine issues with frozen NF4 Ling representations, a four-state loss and a first-correct-candidate ranking term. The first ranker mixes new and prior state scores 85 to 15, then constrains updates relative to the previous priority. We reuse 8 prompts for split mentions and 10 for comparisons. Removing the pairwise loss yields 154.744 versus 154.732 numeric coverage with it. The marginal contribution of this loss remains unproven. The second study streams one layer at a time and uses the same feature cache for all Ling methods. The minimum cosine similarity across 64 control representations is 0.99008, with some numerical drift.

### Evidence in another issue

Three independent AI readings per pair cover 628 distinct comparisons on the 440-issue study. Excerpts must predate the second message and cannot have later edits. We exclude titles. In the first 100 requests, changing the search term from version to symptom increases matching failures from two to six, with no supported remedy in either arm. At 880 requests the counts are nine and fourteen, with only two and one supported remedies. With version queries, native Ling finds four matching issues and two supported remedies in the first 100 requests. Both the first ranker and its predecessor find zero supported remedies at that budget. With symptoms, native Ling finds six matching issues and zero supported remedies. These are leads for investigation. The index is contemporary and human review is pending.

In the [CPU bundle](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-rank-20261216/ling-issue11-rank-cpu-20261216.zip), run `python -B -S replay_both.py` for both studies and `python -B -S shared_search.py` for the comparison intervals. To refit the outputs, install the CPU dependencies in README and run `python -B replay_both.py --refit --bootstrap`. The README also covers new inputs and human review. See the [release](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-rank-20261216) for checksums.

## Learn the original training workflow

The remaining steps walk through the earlier 400 and 280 development issues. Use the [earlier packages](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-full-20261216) for those steps.

## Replay one public conversation

In [WheelPicker w078](https://github.com/zyyoona7/WheelPicker/issues/44), text sometimes disappears after repeated measurement on 1.0.9. A rollback to 1.0.8 works. The next message asks for another remedy. All three AI readers picked 1.0.9. The query `repo:zyyoona7/wheelpicker is:issue "1.0.9"` ranks the source first. The first study model moves this search from request 105 to 66.

Run the following cell in the tutorial directory, or extract the [quick archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-full-20261216/ling-issue11-full-20261216.zip) to an empty folder and run `python -B -S case.py`. Python 3.10+ with its standard library is enough. The script reconstructs both candidate views from two excerpts in `case.json`, recomputes the trained output and priority from saved representations, checks the search ranks and looks up each request in the batch. The demonstration was selected from correctly retrieved comparisons with unanimous votes.

```{code-cell} python
import subprocess
import sys

def run(*args):
    output = subprocess.check_output([sys.executable, "-B", "-S", "-X", "utf8", *args],
                                     stderr=subprocess.STDOUT)
    print(output.decode("utf-8"))

run("case.py")
```

`rank` is the source position within the first five results, with 0 for absence. `previous` and `current` tell you how many requests it takes to reach this query in the batch. These are different measurements.

In the synthetic exercise below the first version still crashes on startup, and upgrading to the second fixes it. The expected mask is `10`. The bits follow first mention. Use `11` for two failures and `00` to ask for clarification. The exercise was excluded from training and testing. `example.json` contains cached features. Changing a message requires re-encoding.

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```{code-cell} python
run("triage.py")
run("reproduce.py")
```

## Train an output layer for Ling

1. **Prepare the input.** Each JSONL row has a unique `id` and two chronological messages in `turns`. Require exactly two distinct dotted candidates. Each message may have one version. If either mentions both, `focus_pair.py` joins the context and produces two views, replacing the other version by `【另版】`. Versions can refer to different components. The authors can differ.
2. **Ask a joint question.** Keep the per-version evidence and comparison prompts in `encode_ling.py` and `role.py`. In `joint_state.py` replace versions by two markers. Collect layer 18, the final layer and four answer logits in one additional frozen pass per issue. The options represent only A, only B, both or neither. An environment list, suggestion or successful fix alone is insufficient.
3. **Fine-tune the head.** There are 2,173 real training pairs from 2,111 repositories, including 320 dual failures. Previous evaluations now count as development data only. Fit separate heads for 1,753 split and 420 mixed messages. The 39,994 learned coefficients include the classifier and priority weights. Ling remains frozen. `train_sets.py` combines four-class cross-entropy with single-version and dual-failure objectives. In `joint_model.py` the probability for A sums the A-only and both-failed probabilities. The loadable output is `weights.json`.
4. **Train for first recovery.** Use five repository folds and 1,943 training issues with saved searches. Fit smooth ranks using out-of-fold predictions. Reward first recovery over the whole queue, early recovery and completing both required queries, with no direct reward for postponing spurious searches. Compare four development configurations per branch. The final settings are in `config.json`. Per-issue use applies a threshold. Batch use spends the requested budget exactly.
5. **Hold search conditions fixed.** Multiply the sigmoid priority by the same historical factor R from 823 earlier pairs. The character immediately before the number determines the group. The values are about 0.147 for v/V, 0.290 for other Latin letters and 0.944 otherwise. Multiply the lower score by `1 - 0.75 × higher score`. Sort globally, breaking ties by `SHA256(id|zero-based slot)`. Every arm uses `repo:owner/project is:issue "version"`. Retrieval results never change the queue. The new system encodes 9 inputs per split issue and 11 per mixed issue, up from 8 and 10. Search budgets match, compute costs differ.

## Test what is actually retrieved

On 16 December 2026 we fixed local code and model hashes before locking 400 new repositories with one issue each, 240 split and 160 with both versions in at least one message. This deliberately hard sample targets upgrades and reproductions. It does not estimate live traffic. Pairs need not be adjacent. We verified the message hashes and chronology against public sources. Three independently shuffled AI readers from the same family voted per candidate without scores or search outcomes. 210 issues have a reported failure, including 54 dual failures, 33 of them split. The readers agree on both bits in 382 cases. In the saved results, 170 sources can be recovered and 156 can earn strict credit. Shared errors remain possible. The full archive includes a human re-annotation kit under `blind/`.

**Coverage** credits each source once, starting when a query for an affected version retrieves it in the top five. **Strict credit** requires a nonempty affected set, retrieval for every required version and no other query for that issue. Extra searches can lose strict credit. Per-issue threshold decisions have variable request counts and are reported separately.

Replay all prefixes of the same 800 real searches. The primary endpoint is mean coverage over budgets 1 through 800. All methods necessarily tie at the last budget. Earlier retrieval increases this mean. Mean strict count is secondary. Early means budgets 1 through 100. @100 uses exactly 100 queries. `early+R` is the immediately preceding b4cff330 system. `native_set+R` reads the raw four-way answer scores. Both `expanded` controls retrain the rules and character SVM on the identical training set. `cal` tunes the blend on training folds. `reduced+R` retrains the same objectives without the added joint pass.

|Method|Cov. @25|@50|@100|@200|Strict @100|Early cov.|Early strict|Mean cov.|Mean strict|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|native3+R|18|32|56|89|30|31.750|18.520|119.644|56.426|
|native_role+R|16|32|55|83|34|30.680|18.980|113.791|48.480|
|native_set+R|17|28|43|80|22|25.550|10.520|117.578|52.026|
|rules_svm+R|17|32|65|109|39|33.190|19.920|130.050|65.597|
|calibrated+R|16|36|67|116|37|34.610|20.310|129.143|63.624|
|expanded+R|19|38|66|114|39|36.870|21.280|131.750|66.412|
|expanded_cal+R|19|40|68|113|37|38.200|21.520|131.645|66.093|
|reduced+R|22|42|83|135|54|43.690|27.440|140.105|80.243|
|projection+R|22|43|81|131|56|42.810|30.070|137.646|86.454|
|transfer+R|22|42|81|130|53|42.850|27.070|138.734|80.016|
|report+R|21|44|83|130|52|42.680|25.200|138.660|78.316|
|early+R|22|42|81|130|54|42.610|29.880|138.994|85.299|
|**new+R**|**22**|**43**|**82**|**129**|**54**|**42.900**|**26.530**|**138.482**|**79.978**|

```{code-cell} python
from triage import read
from evaluate_triage import report

budget = 100
summary, curves = report(read("snapshot.json"))
print("method            mean 1..100   covered   strict")
for name in ("head1053+R", "early+R", "native_set+R", "rules_svm+R", "calibrated+R",
             "expanded_cal+R", "first+R", "reduced+R", "new+R"):
    counts = curves[name]
    early = summary["methods"][name]["early"]
    print(f"{name:18} {early:10.2f} {counts['covered'][budget]:9} {counts['strict'][budget]:8}")
```

The first model beats the four hybrid controls. Its gains over b4cff330 are -0.511 [-2.480, +1.317] for mean coverage and -5.321 [-8.449, -2.420] for mean strict. Retraining without the extra joint question gives 140.105 mean coverage. The difference from that control is -1.623 [-2.923, -0.434]. This motivated removing the extra question in the follow-up. `projection` applies previous priority weights, `transfer` uses weights fitted without the joint question and `report` uses the failure logits directly.

|Comparator|Coverage gain [95% CI]|Strict gain [95% CI]|Coverage wins / ties / losses|
|---|---:|---:|---:|
|early+R|-0.511 [-2.480, +1.317]|-5.321 [-8.449, -2.420]|332 / 143 / 325|
|rules_svm+R|+8.432 [+3.796, +13.225]|+14.380 [+8.094, +20.401]|774 / 25 / 1|
|calibrated+R|+9.340 [+4.970, +13.869]|+16.354 [+10.450, +22.489]|713 / 85 / 2|
|expanded+R|+6.732 [+2.407, +11.230]|+13.565 [+7.724, +19.449]|733 / 61 / 6|
|expanded_cal+R|+6.837 [+2.697, +11.057]|+13.885 [+8.257, +19.607]|717 / 80 / 3|

Per-issue mode earns 101 strict successes on 251 requests versus 86 on 229. The budgets differ. Without R, mean coverage changes by -0.466 [-2.664, +1.595] versus the previous system.

Resample whole repositories with replacement 5,000 times, seed 20261216, keeping both queries and recomputing budget positions. Our internal `protocol.txt` requires positive lower bounds in all five paired two-sided 95% intervals against the preceding version and four hybrid controls before calling an aggregate improvement stable. The intervals are marginal. Budget points are dependent.

### Separate the sources of strict credit

First retrieval improves on 88 sources, worsens on 81 and ties on one, with a net delay of 409 positions. The strict difference consists of -0.706 from correct single queries, -5.824 from extra queries and +1.209 from dual completion, totaling -5.321. Calling extra queries earlier lost strict credit. A share of positive gain is undefined here.

For single failures `timing.py` swaps the correct and extra query times, averaging over both replacement orders. Dual completion is a separate term. The three terms must sum to the strict gain. This is a decomposition of the observed queue.

```{code-cell} python
run("timing.py", "--baseline", "early+R")
```

### Can the same search find a different relevant issue?

Keep the same queue and top-five pages. Skip the source and assess only the first remaining result. Three other shuffled AI readers see the dialogue, queried version and public target excerpts. Require the same concrete malfunction or directly applicable reproduction or remedy. A shared version alone is insufficient. The source version must also be affected. Missing or insufficient evidence scores zero. Never advance to a more convenient example. Count each source at most once.

480 of 800 searches returned no alternative. The other 320 queries produced 311 distinct targets, with 16 unusable excerpts. Readers judged 43 pairs related. Twelve queries also involved an affected version, covering 11 source issues. Restricting targets to those already open before the second message leaves seven. Mean coverage is 8.363 versus 8.148, a difference of +0.215 [-0.225, +0.641]. This does not establish a reliable advantage.

For [Topit #14](https://github.com/lihaoyun6/Topit/issues/14) the settings window stopped opening in 0.1.4. [Issue #10](https://github.com/lihaoyun6/Topit/issues/10) has a keyboard-shortcut title but a comment describes the same settings failure. All three readers judged this relevant. The query moved from request 41 to 26.

Target issues can be newer than the conversation. Even older targets can contain later comments. These results describe the saved search snapshot. They cannot establish historical availability, exhaustive recall or actual resolution.

### Inspect a regression

[w084](https://github.com/FIRHQ/flow.ci/issues/102) mentions local configuration 2.14.1 and a conflicting 2.10 reported at runtime. The majority chose the former. The first model delays that query from 234 to 482. A support agent should clarify which component each version identifies.

## Follow-up on 280 separate repositories

After inspecting study one, we used its 400 issues to select a revision. Only the next 280 repositories evaluate that revision. They include 100 split and 180 mixed cases, 152 with a reported fault and 43 with two failures. Keep the two studies separate.

Remove the joint pass. Match the 8 or 10 Ling inputs used in b4cff330. `context_head.py` adds local indicators for failure, recovery and suggestions in the version clause, on either side of the marker, in nearby context and in the entire message. Train a four-class head using those indicators and Ling states on the same 2,173 training pairs. We compared 18 configurations and examined score mixing and priority constraints on study one, then fixed the code and weights before the next test. `revise.py` blends new and earlier failure log odds with weights 0.65 and 0.35. Reuse the previous priority weights. For the candidate the previous classifier considered less likely, retain at least its previous priority before applying R. The final position can still change after scheduling.

Here `new+R` refers to the revision. `direct` uses the new head alone. `ling_only` omits local cues and `cue_only` omits Ling representations. All three omit both blending and the floor. `no_floor` blends without the floor. All other controls have the same definitions. Mean scores use budgets 1 through 560.

|Method|Cov. @25|@50|@100|@200|Strict @100|Early cov.|Early strict|Mean cov.|Mean strict|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|native3+R|23|40|63|85|35|38.670|19.430|91.079|40.612|
|native_role+R|21|37|53|79|32|32.680|16.730|84.479|32.438|
|rules_svm+R|18|34|56|91|31|31.320|16.870|92.682|40.812|
|calibrated+R|19|34|55|88|32|31.570|17.000|91.870|38.763|
|expanded+R|19|37|61|94|34|34.760|19.410|94.970|42.543|
|expanded_cal+R|18|38|65|91|37|35.450|19.490|94.679|41.377|
|cue_only+R|20|34|71|93|46|36.520|25.300|95.943|54.123|
|ling_only+R|25|46|84|104|54|45.120|29.170|102.864|58.846|
|direct+R|24|46|83|109|54|44.850|29.940|103.293|61.795|
|no_floor+R|23|45|82|106|55|44.250|29.940|102.886|61.227|
|early+R|24|45|80|103|53|43.800|28.670|101.975|56.964|
|**new+R**|**23**|**45**|**82**|**105**|**55**|**44.250**|**29.940**|**102.475**|**58.741**|

|Comparator|Coverage gain [95% CI]|Strict gain [95% CI]|Coverage wins / ties / losses|
|---|---:|---:|---:|
|early+R|+0.500 [-0.912, +1.871]|+1.777 [+0.118, +3.539]|204 / 265 / 91|
|rules_svm+R|+9.793 [+5.984, +13.887]|+17.929 [+12.696, +23.411]|451 / 47 / 62|
|calibrated+R|+10.605 [+6.779, +14.743]|+19.979 [+14.330, +25.686]|488 / 43 / 29|
|expanded+R|+7.505 [+3.827, +11.188]|+16.198 [+11.168, +21.334]|434 / 43 / 83|
|expanded_cal+R|+7.796 [+4.170, +11.470]|+17.364 [+11.989, +22.686]|448 / 46 / 66|
|direct+R|-0.818 [-1.768, +0.004]|-3.054 [-5.052, -1.020]|97 / 224 / 239|
|cue_only+R|+6.532 [+3.539, +9.673]|+4.618 [-0.439, +9.966]|476 / 20 / 64|
|ling_only+R|-0.389 [-1.766, +0.777]|-0.105 [-1.866, +1.659]|98 / 264 / 198|
|no_floor+R|-0.411 [-0.805, -0.045]|-2.486 [-3.755, -1.221]|33 / 351 / 176|

Mean coverage misses the five-comparator criterion. Mean strict clears it. First hits move earlier in 73 cases and later in 52. Versus b4cff330, correct single timing contributes +0.404, dual completion +0.455, and extra timing +0.917, totaling +1.777. The first two terms represent 48.4% and extra timing represents 51.6% of the net change. Offsetting terms can make these ratios fall outside 0 to 100%.

**What does Ling add?** The exploratory `paired_extra.py` compares the new head alone with its retrained cue-only control. Mean coverage improves by 7.35 [4.30, 10.59] and strict by 7.67 [3.61, 12.06]. Without R the revision changes coverage by +0.47 [-1.11, 2.02] and strict by +1.96 [0.15, 3.89] versus b4cff330. The direct head has larger means but delaying extras explains about 88.5% of its 4.83 strict gain. We keep the designated revision as the main follow-up. After freezing the scores we added a required R-only diagnostic row and fixed tuple-versus-array validation in the replay. `verify_lock.py` checks the changes against the preserved source.

```{code-cell} python
run("reproduce.py", "--followup")
```

Open `followup.html` offline. Run `python -B -S reproduce.py --followup --bootstrap` for intervals. In the full archive `python -B revise.py --refit --bootstrap` retrains from cache, and `python -B -S revise.py --query --budget 10` prints the first ten requests. For new input generate `mine.bin` and, if needed, `mine-role.bin` as below. Skip `joint_state.py`. Use `python -B -S revise.py --inputs mine.jsonl --states mine.bin --projects projects.json --budget 1` with `--roles mine-role.bin` for mixed comparisons. The follow-up has no new alternate-issue judgments.

## Reproduce and maintain

- Run `python -B -S reproduce.py` to verify the package hashes, 28 tests and replay. Open `coverage.html` offline and switch between source and alternate retrieval. Use `python -B -S evaluate_triage.py --budget 50 --bootstrap` to recompute paired intervals.
- Extract the [full archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-full-20261216/ling-issue11-full-cpu-20261216.zip) separately. Install CPU PyTorch 2.9.1 and NumPy in an isolated environment. We used Python 3.13.5. Run `python -B reproduce.py --refit --bootstrap` to refit both branches with and without joint features, rebuild the SVM controls and verify predictions and requests. Numerical precision can vary. The script also checks queue and decision equality. `python -B audit.py` independently rebuilds the source metrics and intervals with NumPy.
- Run `python -B -S cross_score.py --bootstrap` in the full archive to verify non-source selection, votes and metrics. `cross/links.jsonl` contains links, dates and evidence hashes. Target bodies are omitted. Run `python -B -S verify_source.py --id w078` online to check a source example. Later edits may trigger a mismatch. Add `--gh` with a signed-in GitHub CLI if anonymous requests are limited.
- If results differ, run `python -B -S verify_lock.py`, check row order and pair each binary with its own `*.meta.json`. Use a fresh output directory. See `report/` for curves, attribution and sensitivity, `variation.json` for training group omissions and [the release](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-full-20261216) for archives.

## Use of AI

Codex assisted with extraction, training code, evaluation and test design. Delaying spurious requests can raise strict scores, so we measured first retrieval separately and isolated completion of both required queries. AI readers provided provisional judgments. Source links, ballots and an offline human review workflow support verification.

## Export features from the base model

Review the custom code in the [official model](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) before running it. The reference environment used Linux, Python 3.10, CUDA 11.8, one A40, double-quantized NF4 and BF16. The three encoding jobs for the 400 test pairs together took 676.42 seconds with 10,840 MiB peak reserved. Set `RECIPE_GPU` to the selected card's UUID. Save the example above in UTF-8 as `mine-raw.jsonl`, one pair per line. Replace the repository name in the command.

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
python joint_state.py --model "$MODEL" --inputs mine.jsonl --output mine-state.bin
args=()
if grep -q '【另版】' mine.jsonl; then
  python role.py --model "$MODEL" --inputs mine.jsonl --output mine-role.bin
  args=(--roles mine-role.bin)
fi
python -B -S triage.py --inputs mine.jsonl --states mine.bin --joint-states mine-state.bin "${args[@]}" --repo owner/project
```

Add `--budget 1` for the first request. Omit the budget for per-issue decisions with varying request counts. For multiple projects replace `--repo owner/project` with `--projects projects.json` using a mapping like `{"demo1":"owner/project"}`. Re-export to fresh paths if input or row order changes. The commands print queries without submitting them.

In the full archive you can rebuild the feature caches used by this model. The last step verifies decisions and rankings. Historical controls use archived data. Hardware, quantization and batch composition can change numerical results.

```bash
mkdir -p fresh
cp records/*.json records/*.jsonl fresh/
for part in dev j adapt z test; do
  python encode_ling.py --model "$MODEL" --inputs "fresh/$part-inputs.jsonl" --output "fresh/$part.bin"
done
for part in adapt z test; do
  python role.py --model "$MODEL" --inputs "fresh/$part-inputs.jsonl" --output "fresh/$part-role.bin"
done
for part in all test; do
  python joint_state.py --model "$MODEL" --inputs "fresh/$part-inputs.jsonl" --output "fresh/$part-state.bin"
done
python train_sets.py --data fresh --output trained.json
python train_sets.py --data fresh --without-state --output fresh/matched.json
python -B comparison.py --data fresh --weights trained.json --output scored.json
python -B -S evaluate_triage.py --data fresh --predictions scored.json
```

[Previous model (b4cff330)](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-early-20261216) · [Earlier generative QLoRA](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
