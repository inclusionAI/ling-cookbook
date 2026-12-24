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

# Rewriting a follow-up for search when an upgrade fixes a bug

In a [Parakeet issue](https://github.com/PaddlePaddle/Parakeet/issues/121#issuecomment-867291658), a user could not find the reference audio for 1.2. The [reply](https://github.com/PaddlePaddle/Parakeet/issues/121#issuecomment-867917066) said that 1.3 included it. A search based on the reply alone might start with 1.3. To locate the report of missing files, start with `repo:paddlepaddle/parakeet is:issue "1.2"`.

Both queries returned the source issue at rank one in our snapshot. The challenge is **which version to look up**. In this Chinese dialogue recipe, Ling-3.0-tiny helps identify the affected versions. We turn the decision into standalone queries, allocate a limited budget across requests, then test whether we can also find a useful **different** issue.

**Try it locally.** Run `python -B -S walkthrough.py` in the recipe folder or execute the cells in order. All cells use the Python standard library. We tested 64-bit Python 3.11 and 3.13. The small cache and compressed weights are included. No GPU, network access or package installation is needed. Add `--out saved` to the command to keep the two adapters. The notebook uses its own temporary directory.

**Start with a failure case.** Run `python -B -S role_check.py --demo` from the recipe folder in this PR. Compare `upgrade` and `regression`. Section 5 checks stability under renaming. Section 7 takes your own two messages on CPU.

## 1. Fit an output adapter

The extractor treats two distinct dotted numbers as candidate versions and names them by order of appearance. It can also pick up addresses (b001) or mAP measurements (b009). Even when these are classified as having no fault, they still consume budget. We map answer tokens A, B, C and D to `10`, `01`, `11` and `00`. These indicate a reported fault in the first version only, the second only, both or neither. A suggested upgrade, a line in an environment list and a successful recovery are common traps.

The NF4 base model has already read each prompt. The cache stores the state just before the first answer token. When we only adapt `lm_head`, the upstream input x stays fixed. On CPU we recover the final normalized state and compute four logits as `Wx + 2 B(Ax)`. We update 4 × 1,536 entries of A and just four rows of B with four entries each. At export the other vocabulary rows of B are zero. This PEFT adapter learns a four-way decision with cross entropy. It has no training objective for open-ended generation.

```{code-cell} python
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

root = Path.cwd()
if not (root / "lesson-cache.zip").is_file():
    root = root / "guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite"
if not (root / "lesson-cache.zip").is_file():
    raise FileNotFoundError("Open the recipe folder or the repository root")
sys.path.insert(0, str(root.resolve()))

from walkthrough import compare, published
from lesson_checks import worksheet, numerical
from quickfit import run as fit_lora, CONFIG
from lesson_search import example_rows, run as search
from replay import run as replay, read, describe

worksheet(root)
numerical()
session = TemporaryDirectory()
trial = Path(session.name) / "fit"
params = dict(CONFIG, epochs=6)
results = fit_lora(root, trial, params)
small = trial / "adapter"
full = published(trial / "reference", root)
print(params)
print(json.loads((small / "training.json").read_bytes())["optimized"])
```

We check row order, query spellings and derivatives before training on the first 128 development tickets. We use Adam with rank 4, alpha 8, learning rate 0.002, batches of 16 and seed 1216. In six epochs, reference training loss falls from 2.4198 to 1.1291. After reloading `adapter_model.safetensors`, correct decisions rise from 3 to 19 and 5 to 15 on the first 32 cases of A and B respectively. Change `epochs=6` to 1 to retrain the small adapter. The published `full` adapter stays fixed. It used the same configuration on 3,593 development tickets.

## 2. Change one reply

```{code-cell} python
examples = example_rows(root)
for item in examples[:2]:
    print(item["id"], *item["turns"])
mini, reference = compare(small, full)
print({k: round(v, 3) for k, v in reference["decisions"][0]["probabilities"].items()})
```

The first two fictional cases have the same opening. Export crashes on v1.8.2. In the first reply an upgrade to v1.8.3 fixes the problem, so we expect `10`. In the second reply it still crashes, so we expect `11`. The small adapter predicts `01` and `00`. The full one gets all four examples right, but its two best scores on the first case are close at about 0.398 and 0.345. Clarification is useful when confidence is low. We also flag `00` for review. During evaluation we still charge for every scheduled request.

**Try a budget of two.** Change the call to `compare(small, full, budget=2)`. Will the user who still has the fault see both versions checked? The example repository is fictional. These are query previews. Editing the message text requires fresh encoding as described below.

## 3. Can a better decision lead to worse retrieval?

We issue one GitHub query per version and inspect the top five. Repeated keywords still cost a request. **Ordinary coverage** counts tickets where the source is found for at least one affected version. **Complete coverage** requires a match for every affected version. **Strict completion** additionally requires that no extra version has been queried so far. If only the first version fails, a match for it earns a strict completion, which a later search for the second version revokes. Tickets with no reported fault earn no points.

```{code-cell} python
limit = 10
use_prefix = False
for adapter in (small, full):
    jobs, curves, gain = search(adapter, budget=limit, prefix=use_prefix, root=root, show=2)
    assert curves["base"][-1] == curves["fitted"][-1]
```

| 64 practice cases | Ordinary / strict at 10 | Mean ordinary | Mean strict | Mean complete |
|---|---:|---:|---:|---:|
| Native | 5 / 3 | 14.586 | 5.125 | 10.320 |
| Fit on 128 | 6 / 3 | 15.586 | 4.234 | 11.938 |
| Fit on 3,593 | 6 / 2 | 17.328 | 5.594 | 14.188 |

Each mean averages the count after every request from 1 through 128. On strict completion, the small adapter gains 0.461 tickets by moving required queries earlier. It loses 1.352 by also issuing extra queries earlier. With the full adapter these contributions are +2.191 and −1.723. The net gain is 0.469 before rounding, even though it loses one strict completion at request 10. Change `limit` or set `use_prefix=True`. The second option keeps adjacent letter prefixes without changing the schedule. The 64 cases are already included in the main evaluation.

## 4. Audit a real ticket

The next cell replays a frozen search snapshot. `trained` learns readout layers over seven masked Ling inputs. `first` is the [preceding release](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-rank-20261216). Both use the same extraction, scheduler, estimated findability and budget. The `requests` column gives the position in the global queue. The `source ranks` column gives the position within each search result. A zero means the source was absent from the first five.

```{code-cell} python
_ = replay("A", 200, case="a288", method="trained", against="first")
for ticket in ("a415", "a113"):
    describe(read("A"), ticket, "bare", ["trained", "first"])
```

| Case | Previous → new readout | Interpretation |
|---|---|---|
| [a288, missing audio](https://github.com/PaddlePaddle/Parakeet/issues/121#issuecomment-867917066) | First hit 507 → 186 | We find the affected 1.2 release within 200 requests. |
| [a415, installed but incompatible](https://github.com/buxiangzhiren/DDCap/issues/9#issuecomment-1333163257) | First hit 215 → 363 | The new queue looks up the environment version 0.6.12 first. The later match for 0.3.4 cannot earn strict credit. |
| [a113, both affected](https://github.com/BlueMatthew/WechatExporter/issues/7#issuecomment-796557858) | First hit 110 → 127, complete 672 → 536 | Finding both sooner can still mean waiting longer for the first match. |

These examples explain the counts. Use the whole cohorts for comparisons. Finding the original report cannot establish that a query leads to a remedy. The cross-issue experiments below examine that question separately.


## 5. Where does the gain come from at equal budgets?

**Separate development and evaluation.** Of 3,593 development tickets, 2,173 were used for initial fitting and four groups totaling 1,420 for selection. Final fitting used all 3,593. We keep the original scoring of published baselines and also provide controls with a common decoder. The 3,222 evaluation tickets come from separate public GitHub repositories. Each has two chronological messages. In 2,313 cases the speakers differ. Versions occur in separate turns in 1,722 cases and in the same message in 1,500. The sample deliberately favors ambiguity and cannot estimate the prevalence of failures in ordinary support traffic.

| Cohorts | Tickets each | Primary method at the time | Full mean change vs `first` in ordinary / strict tickets |
|---|---:|---|---|
| A / B | 500 | `trained`, seven input views | +4.38 / +6.89 and +2.58 / +3.15 |
| C / D | 500 | `enhanced`, 30% linear and 70% evidence reader | +4.21 / +9.34 and +4.31 / +3.51 |
| E / F | 111 | Same `enhanced`, split turns only | +0.55 / +1.02 and +0.63 / +1.19 |
| G / H | 500 | `selected`, numeric roles and block 20 LoRA | +6.09 / +16.32 and +4.81 / +12.66 |

The first three rows describe earlier experiments. Errors on A–F influenced later hypotheses, so only G and H test `selected`. On C, delaying extra searches accounted for 5.36 tickets or about 57.4% of the strict gain. On D, ordinary coverage fell by 0.08 over the first 100 budgets. Early strict gains on E and F were 2.80 and 2.53 tickets, with 2.52 and 2.89 from earlier required actions. Both intervals for full ordinary coverage included zero.

**Isolate the lesson’s output adapter.** Using the same prompt before and after fitting, `course` gives 110 → 325, 94 → 341, 80 → 310 and 74 → 341 correct four-way decisions on A–D respectively. Full ordinary coverage improves by 15.79, 20.91, 18.73 and 19.31 tickets. Strict completion changes by +0.71, +0.97, −3.90 and +1.41. The single-prompt adapter is useful for learning and retraining. It trails the previous ranker, particularly when it issues a second query too early.

### Would choosing the later mention more often be enough?

Run `python -B -S order_check.py --ticket a001` before reading the table.

Replay the 2,000 tickets in A–D with one initial query per ticket. A **joint hit** requires both an affected version and the source issue in the top five. The 1,003 tickets with neither version affected still consume budget. All four arms share the prompt, frozen states, candidates, historical recovery rates and scheduler. Earlier and later refer to mention order.

| Output | Joint hits | Earlier only / 461 | Later only / 319 | Both / 217 | Source alone |
|---|---:|---:|---:|---:|---:|
| Native `base` | 612 | 266 | 166 | 180 | 1,710 |
| Default `lesson` | 640 | 326 | 137 | 177 | 1,685 |
| Default plus offset `shift` | 633 | 261 | 195 | 177 | 1,687 |
| Conditional supervision `order` | 673 | 301 | 194 | 178 | 1,671 |

`shift` adds the mean development logit difference between `order` and `lesson` to the default scores. It also recovers later mentions but loses more earlier ones. Use `--ticket a001` for a correction shared by both, `a028` for an earlier fault retained by `order` over `shift`, and `a114` for a regression. Ignoring source rank, accuracy on earlier-only and later-only cases moves from 83.73% and 50.16% to 74.40% and 72.73%. AUC of the single-fault logit difference rises from 0.8069 to 0.8409. A constant offset cannot change that ordering.

Compare `order` with the default adapter ticket by ticket. Where either term could retrieve the source, `order` gained 79 joint hits and lost 42. Where just one term could retrieve it, the counts were four gains and eight losses. Better version choice in the first group accounts for the entire net improvement of 33.

**We keep the default.** Against `lesson`, `order` gains 83 joint hits and loses 50, yet retrieves 14 fewer source issues. In shared queues, mean ordinary and strict coverage over the first ten budgets fall from 5.15 / 4.65 to 5.10 / 4.35. Delaying extra requests accounts for about 84% of the full strict gain. Archived rules plus SVM and the older `first` ranker score 666 and 721 joint hits. These previously studied AI judgments cannot establish a reliable lead over strong controls or generalization to new repositories.

**Verify the weights.** The quick command reschedules cached scores. Fetch `course` in section 7 and run `python -B -S verify_order.py course` from the recipe folder to recompute all logits from frozen states and both adapters. To solve the objective again, use `python verify_order.py course --refit` with NumPy and SciPy. After development selection we fit `order` on all 3,593 development tickets. Rank-4 B is fixed to the identity on the four answer rows and zero elsewhere. L-BFGS optimizes A with four-way supervision plus a single-fault comparison term weighted by 0.25. Earlier and later groups receive 40% and 60% of that term. The solver also changed, so this comparison cannot isolate the loss term.

### Did we pick the right version first or serve the ticket earlier?

In [b007](https://github.com/crazecoder/open_file/issues/92), both versions have reports of failure. At request 31, `order` searches for 3.2.1 and misses the source issue. At request 254 it searches for 3.0.3 and finds the issue at rank five. Swapping just these two requests would give a hit by request 100, although one version would still be missing. Try keeping both positions for every ticket and changing which version goes first.

```{code-cell} python
from statistics import mean
from order_check import choice, packet, schedule
from replay import curves, read

cache = packet()[0]
batches = [read(tag) for tag in "ABCD"]
for batch in batches:
    schedule(batch, cache)


def coverage(slots, pick, budget=100):
    covered = []
    for batch in batches:
        for row in batch:
            # Keep both positions and choose which version goes first.
            row["test"] = sorted(row[slots], reverse=bool(choice(row, pick)))
        covered.extend(n for n, _, _ in curves(batch, "test", "bare")[:budget])
    return mean(covered)


for slots in ("lesson", "order"):
    print(slots, coverage(slots, "lesson"), coverage(slots, "order"))
```

Each row names the model that allocates positions. The two columns use `lesson` and `order` to choose the first version. Averaged over A–D and the first 100 budgets, ordinary coverage rises from 39.6775 to 41.0250 tickets. Switching only the choice adds 0.1375 at the default positions and 0.2625 at the `order` positions. Averaging these two differences splits the interaction equally. **Version choice contributes 0.2000 tickets and changes in queue positions contribute 1.1475.** Try setting `budget` to 10 or 1000 and compare both contributions.

### Does the choice survive renaming the versions?

Run `python -B -S role_check.py --demo` from this recipe folder. In `upgrade`, `order` identifies 1.8.2 as the only affected version under both assignments of the Chinese labels 甲 and 乙. In `regression`, only 1.8.3 fails. Here `order` switches from a correct to an incorrect choice when we reverse the labels. The default adapter gets both right. We exclude these four authored cases from evaluation.

Reuse the 354 archived tickets from section 8. Here we take the majority vote of Sol, Qwen and Gemma separately for each version. Section 8 also reports the primary reading, so the two tables cannot be subtracted directly. Each ticket gets one forced first query. We hold version strings, estimated recovery rates, scheduling and archived rankings fixed. The `original` column uses one pass. The `swapped` column exchanges the labels and their quotes. We realign the answers before comparing. The `mean` column averages the aligned logits and costs two passes. This test keeps the order of the messages unchanged.

```{code-cell} python
from role_check import run as check_roles

check_roles("j007b0c2da117c")
```

On the original prompt, joint hits are 117 for `base`, 126 for `lesson`, 122 for `shift`, 114 for `order`, 126 for rules plus SVM and 137 for the previous ranker. Compared with the default, `order` gains 18 hits and loses 30. Later-only hits rise from 27 to 44, but earlier-only hits fall from 63 to 36 and dual-fault hits from 36 to 34.

**Similar totals can hide very different decisions.** Renaming leaves `order` with 115 hits, yet 221 first choices change. In 211 of those cases it picks whichever version is called 乙 both times. Later-only hits drop to 12. Averaging both passes gives 130 for both adapters. The base also improves to 125. Compare two-pass inference with a two-pass control.

Replace the ID in the cell above with `j0c67fe95c7dcc`. The user [reported an error in Xcode 6.3](https://github.com/rickytan/RTImageAssets/issues/36#issuecomment-96862555) and [only planned to try 6.3.1](https://github.com/rickytan/RTImageAssets/issues/36#issuecomment-97280603). Both queries rank the source first, yet `order` picks 6.3.1 on the original prompt. Try `j0f6177256cad1` for a gain over the default. All three readers agree within each example.

All 276 repositories are separate from the training repositories. Only 19 tickets come from repositories absent from A–H. The three AI readings can share errors. This is a regression check on historical material. It provides no independent confirmation of the faults.

**How can we recompute the scores offline?** This run uses the BF16 checkpoint with FP32 computation on CPU. Keep it separate from the NF4 run above. Four base vocabulary rows and four rows from each adapter's LoRA A matrix span at most twelve dimensions. Projecting the normalized 1,536-dimensional state into this span preserves every dot product these three heads need. Each pass contributes twelve coordinates to `roles.csv`. The script reloads the weights and computes logits before reading the votes or ranks. Other weights or new text require fresh features.

### Check first-hit times on two new cohorts

G and H each contain 250 split-turn and 250 same-message cases. Together they include 391 non-adjacent pairs and 474 pairs at least one day apart. Predictions and queues were sealed before collecting version judgments or top-five search responses. The two cohorts have 50 / 44 double-fault cases and 428 / 459 unanimous judgments respectively. Each cohort gets its own queue.

Let u, v and w be probabilities of a fault affecting only this version, only the other version or both. Common decoding computes `sigmoid(logit(u + 0.9w) − v)` and multiplies it by a recovery rate estimated on the same 823 historical cases. Estimated rates are about 0.944 for plain numbers, 0.147 for v prefixes and 0.290 for other letter prefixes. Multiply the lower priority within the ticket by `1 − 0.75 × higher priority`, then rank globally with SHA-256 tie breaking. `first`, `previous` and rules plus SVM retain their scoring and share the same rates, discount, budget and pages. The prior_state, earlier_state and svm_independent rows use the common decoder. The retrieval budget is fixed. Model passes and training costs differ.

```{code-cell} python
from checkpoints import compare as compare_requests

for cohort in ("G", "H"):
    for control in ("first", "svm_all_tuned", "matched_frozen", "matched_disabled"):
        summary = compare_requests(cohort, against=control, budget=100, root=root)
        assert summary["selected"]["end"] == summary[control]["end"]
session.cleanup()
```

The primary analysis uses bare numbers. Each cell gives G / H, in mean tickets gained by `selected` over the comparator. We resample repositories in pairs 5,000 times per cohort and rerank each draw. A metric qualifies as a stable gain only when both marginal 95% lower bounds exceed zero. Bold entries meet this criterion. There is no joint multiple-comparison correction. All methods tie once every request has been issued.

| Comparator | First 100 ordinary | First 100 strict | All 1,000 ordinary | All 1,000 strict |
|---|---:|---:|---:|---:|
| first (1680bf22) | +2.25 / +1.68 | **+8.33 / +9.60** | **+6.09 / +4.81** | **+16.32 / +12.66** |
| previous (e241f364) | +2.70 / +1.72 | **+8.12 / +7.94** | **+6.68 / +5.28** | **+17.90 / +13.90** |
| SVM + rules | **+6.10 / +7.24** | **+16.65 / +19.62** | **+18.87 / +18.01** | **+37.10 / +38.94** |
| enhanced (C–F) | +0.81 / −0.30 | +2.96 / +0.86 | +0.54 / +0.61 | **+3.51 / +3.15** |
| native (7) | **+12.69 / +11.53** | **+16.03 / +16.18** | **+24.14 / +21.34** | **+33.68 / +35.52** |
| prior_state | +2.86 / +0.87 | **+5.73 / +4.70** | **+6.82 / +5.14** | **+18.62 / +15.18** |
| earlier_state | +2.92 / +1.17 | **+5.96 / +5.10** | **+7.00 / +5.13** | **+18.03 / +14.01** |
| svm_independent | **+5.01 / +6.56** | **+14.37 / +16.77** | **+17.96 / +17.65** | **+33.30 / +35.08** |
| matched_frozen | +0.00 / +0.07 | +0.13 / +0.52 | −0.01 / +0.09 | +0.27 / +0.57 |
| matched_disabled | −0.19 / +0.00 | −0.57 / +0.17 | −0.10 / −0.11 | −1.17 / −0.40 |
| reader | −0.21 / +0.05 | +0.38 / +0.85 | +0.04 / −0.04 | −0.30 / −0.01 |

**Full-queue ordinary coverage consistently exceeded both published versions at the same search cost.** The 95% intervals against `first` were [+3.68, +8.79] in G and [+2.61, +7.14] in H. Removing historical estimates from both sides left changes of +6.87 and +4.96 tickets. All four comparisons passed against the seven-view native readout and against rules plus SVM. Against the stronger C–F predecessor `enhanced`, only full-queue strict completion passed in both cohorts.

At exactly 100 requests, ordinary hits for `first` → `selected` were 85 → 92 and 86 → 94. Strict completions were 65 → 73 and 67 → 77. For **mean** ordinary coverage through 100 requests the intervals were [−1.05, +5.66] and [−0.91, +4.54]. An early advantage remains uncertain. Requests for split tickets fell from 79 and 85 to 68 and 64 in the first hundred. Their contributions to early ordinary coverage fell by 7.89 and 12.81 tickets. Same-message contributions rose by 10.14 and 14.49. With a dedicated split-only queue the early ordinary changes were +2.31 and +1.29, with both intervals crossing zero.

Compared with `first`, counts of reachable tickets whose first correct hit moves earlier, stays put or moves later are 108 / 4 / 82 in G and 113 / 0 / 85 in H. Sum the positions saved and divide by 1,000 to obtain the full ordinary difference. For strict completion, replace the time of the last required match and the time of the first extra search in both possible orders and average the contributions. A double fault contributes entirely to required actions. The two components are +6.79 / +9.53 tickets in G and +6.14 / +6.51 in H. **All of the early strict gain came from earlier completion of required searches.** Delaying extra requests contributed zero in both cohorts through 100 requests. It still accounted for 58.4% and 51.5% of the full-queue gain. Required actions had positive intervals of [+4.46, +9.18] and [+3.88, +8.56] but did not contribute more than the extra component. Among double faults with reachable pages for both versions, 25 of 31 in G finished earlier and 6 later. In H, 28 of 37 finished earlier and 9 later. The median savings were 81 and 50 request positions.

### Change only the attention adapter

Mix `enhanced`, a reader that sees the original numbers before a masked pass, and a reader with visible numeric roles at weights 30%, 35% and 35%. That mixture supplies 75% of `selected`. The remaining 25% comes from the block 20 branch at temperature 2. Development selection minimized negative log likelihood. The selected system got 1,144 of 1,420 correct, versus 1,140 for the frozen control. `matched_disabled` switches off LoRA only at inference. `matched_frozen` also swaps in an independently fitted readout on frozen states. The mixture weights, decoder and scheduling stay fixed.

**The evidence does not isolate a retrieval advantage for attention LoRA.** On 1,000 tickets the primary combination got 828 four-way classifications right, the independently frozen control 823, the disabled control 823 and the remaining `reader` without the entire attention branch 834. Relative to disabling the adapter, mean strict completion fell by 1.17 and 0.40 tickets, with intervals [−1.74, −0.60] and [−1.01, +0.20]. The joint branch by itself got 794 correct versus 806 for the independently frozen branch. The table retains the combination chosen before reading these results. For a new workload, compare `reader` and the disabled variant before paying for the additional computation.

**A failed numerical check.** The fixed-batch attention reload and disable checks both had zero error. At development epoch 9 we ran 1,420 held-out items separately and again within all 3,593. The maximum absolute score difference was 0.040185, above the specified 0.0001. No four-way decision flipped. Of 2,840 slots, 16 moved by one position and none crossed the first 100. Mean strict completion changed by about 0.00086 tickets. No comparison changed direction. The archive preserves the failed check and the replay script. The primary branch uses epoch 6 as chosen in development.

**Did the scores change the held-out order?** The CPU readers before and after the reload fix had identical weight digests. The largest absolute differences for the primary method were below 3.28×10⁻⁸ in G and 1.64×10⁻⁸ in H. No four-class prediction or request position changed across the 2,000 slots, even without historical estimates. A separate adapter-only inference run failed at the final check after writing predictions because it lacked frozen states. After retaining per-example states the joint, disabled and frozen files matched the original bytes on both cohorts. In `replication-fit` run `python reload_effect.py --verify` and `python -B -S inference_receipt.py G H`. Numerical differences can depend on the CPU environment.

**How much do the readers disagree?** Four-class Fleiss’ κ was 0.849 in G and 0.912 in H. It measures agreement only. Run `python -B -S robustness.py --against first svm_all_tuned matched_frozen` in `replication` to examine individual readers, removal of the historical estimates and retaining version prefixes. The script restores the majority vote from the shuffled answers, recomputes single-reader outcomes and reports contributions in the original queue. Split and same-message contributions add up. Double faults overlap both groups.

## 6. Did we retrieve a different, earlier ticket?

Use the first two Chinese messages to select query terms and look for older issues explicitly cited in a later reply from the same repository. A neutral date query supplies up to 100 candidates before filtering. Use only eligible historical bodies from before the second message. Each source gets one weighted BM25 query. The model cannot see the later citation, target ID or candidate bodies. Sources without a retrievable reference stay in the denominator.

The first study used 289 sources from 243 repositories. The adapter scored 0.22617 nDCG@10, versus 0.22248 for native with an interval of [−0.00375, +0.01170] on the change. Concatenation scored 0.22663. For the new study, five repository folds on 341 development sources selected the settings. Each causal prompt groups up to 32 terms from the messages and scores them without feeding earlier answers back. This separate rank-8 LoRA targets the last shared expert and output layer.

Discovery was interrupted after 1,153 windows and stopped early as recorded before scoring. The new panel has 101 sources in 100 new repositories, 105 cited targets and 5,740 eligible historical bodies. With identical score transforms, native and adapted nDCG@10 were 0.29181 and 0.26168, a paired difference of −0.03013 [−0.06425, +0.00008]. Wins, losses and ties were 9, 15 and 77. The follow-up alone scored 0.19458, concatenation 0.26519, lexical learning 0.28238 and separately tuned native 0.28646. Only 71 sources had a cited target in the page. Native found one in the top ten on 43 sources, and the adapter on 41.

**Where it failed.** Of 60 adapted misses, 30 had no cited target in the page and 15 had no shared query term in a target body. The other 15 shared a term but missed the top ten. Relative to native, adaptation lost seven first-place hits and added one. For example, [NodeClub #561](https://github.com/cnodejs/nodeclub/issues/561#issuecomment-147045406) later linked to [#560](https://github.com/cnodejs/nodeclub/issues/560). The weight on `fork` rose from 1.34 to 3.32. [#524](https://github.com/cnodejs/nodeclub/issues/524) took first place, pushing #560 to second. That one term accounted for 7.96 points of the change in the score gap. Run `python sparse_diagnose.py` to check the decomposition. We kept the failures and did not retune on this panel.

A citation shows an explicit connection. The cited issue may fail to resolve the current problem, and uncited issues can be relevant. Because the two panels use different repositories, a change in their raw means cannot identify a model effect.

## 7. Use your own tickets

Start each download in the notebook folder. The installer checks the SHA-256 of every part and the complete archive, then extracts into a new directory. Run `python -B -S get_lab.py --list` to see network and disk requirements. Each option is self-contained. Use `--offline` after caching.

| Goal | Download | Run inside the extracted directory |
|---|---|---|
| Fit the full output LoRA on 3,593 tickets | `python -B -S get_lab.py course` | `python -B -S course.py --out mine` |
| Try the G/H predictor on CPU | `python -B -S get_lab.py serving` | `python selected_reader.py plan --budget 4` |
| Check estimates and intervals by ticket | `python -B -S get_lab.py replication` | `python -B -S compare_panels.py --against first previous svm_all_tuned native` |
| Regenerate scores and queues for G/H | `python -B -S get_lab.py replication-fit` | `python validation_score.py recompute` |
| Replay citation retrieval from the postings | `python -B -S get_lab.py sparse` | `python sparse_review.py evaluate --verify` |

The `course` path uses the standard library for fitting and reloads the newly saved adapter. Python 3.11 and 3.13 produced the same adapter digest here. In `replication`, the table script recomputes point estimates from CSV and prints the stored intervals. Use `python validation_report.py G H --verify` to resample from scratch or `python human_review.py prepare readers --kind version --cohorts GH` for blank review forms. The `sparse` evaluation needs NumPy. For the other CPU fitting or model commands, install `python -m pip install -r requirements-cpu.txt` in a separate environment. The reference environment used Python 3.13.5, NumPy 2.1.3, PyTorch 2.9.1+cpu and safetensors 0.7.0.

To explore a single ticket with a budget slider, run `python dashboard.py --arms ABCD --out preview.html` in `replication` with NumPy installed. Open the resulting file in a browser. The bilingual viewer covers the 2,000 cases in A–D. Use `checkpoints.py` above for E–H.

### Try the output adapters on your own messages

The offline `--demo` uses files in this PR. To change the text, use a local [Ling-3.0-tiny](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) checkpoint at revision `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. The weights occupy about 15.8 GB. From the recipe directory, replace `Ling` with the model path.

```sh
python -m pip install numpy==2.1.3 tokenizers==0.22.1
python role_check.py --model Ling --input example.jsonl
```

Edit a copy of `example.jsonl` and pass its path. Use one to four rows, each with a unique `id`, a `project` and two de-identified messages in `turns`. Each ticket needs exactly two distinct dotted numbers. The limit is 768 tokens per prompt. Our four examples took about five minutes with one CPU thread on Windows and Python 3.13.5. Disk speed and hardware matter. The script checks the files and uses the bundled CPU implementation without importing Python from the checkpoint.

`preview only` prints one proposed query and sends nothing. The script asks for review if renaming changes the state or first choice, if neither version has clear evidence, or if the choice contradicts the predicted state. When both versions fail, the other still needs checking. This safeguard leaves the forced first-query scores unchanged.

### Run the attention branch on GPU

Run `python serving_checks.py` in `serving` to check budget limits, cache alignment, input validation and output protection. Then run the table’s `plan` command. The first four requests are 1.8.2 for `upgrade`, 1.8.3 for `regression` and both 1.8.2 and 1.8.3 for `still`. These are authored examples excluded from test results.

Use `example.jsonl` in `serving` as the UTF-8 template. Each line has a unique `id`, a `project` such as `owner/repository` and a chronologically ordered `turns` list with two strings of up to 350 characters each. The reader expects two distinct dotted version numbers. Repository names are used only to form queries. Supply authorized, de-identified text without labels or search outcomes. Encode again after changing the wording. You can reuse the cache when changing the budget.

The tested GPU path used Linux, Python 3.10, CUDA 11.8 and a single A40. Allow host memory for the base model. Inspect the [model code](https://huggingface.co/inclusionAI/Ling-3.0-tiny) before running it. Use a separate GPU environment and set `RECIPE_GPU` to one available BF16 device. The downloader pins ModelScope revision `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. Encoding executes the model’s Python code. You can point to an existing verified snapshot.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.6.0
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps fla-core==0.5.0
python download_model.py --output Ling
python workshop.py check --model Ling
export CUDA_VISIBLE_DEVICES="$RECIPE_GPU"
python selected_reader.py encode --input example.jsonl --model Ling --out new-cache
python selected_reader.py plan --data new-cache --budget 4
python selected_reader.py plan --data new-cache --budget 4 --variant matched_disabled
```

`plan` prints queries without sending them. `state` is the ticket prediction, `slot` selects a candidate and `request` is the physical position. If `review` is true, consider asking which release actually failed. Add `--prefix` to retain adjacent letters. The study always fills the budget. A request near the end of the queue can be a fallback and does not assert a fault.

### Retrain the attention adapter

Run the following from `replication-fit` in the GPU environment. PEFT updates six attention projections at block 20 with rank 8 and alpha 16. There are 135,808 trainable Ling parameters and 216,380 additional readout parameters. The early-exit classifier uses hidden states from blocks 11 and 17 and the attention residual at block 20. Upstream NF4 layers stay frozen. The classifier skips the block 20 feed-forward network and the last four blocks. Training also saves a matched frozen control, checks that disabling the adapter restores the frozen output and scores after reloading from disk.

```bash
python attention_review.py --inputs deep-full/raw.jsonl --labels deep-full/status.jsonl --evidence deep-full/decisions.jsonl --entities deep-full/roles.jsonl --config deep-full/setup.json --train 3593 --epochs 6 --rank 8 --lr 0.0008 --blend 0.8 --batch 8 --accum 6 --seed 196 --model Ling --output my-attention
python attention_infer.py --inputs G/raw.jsonl --model Ling --adapter my-attention --output my-G
```

The second command explicitly uses your fitted model. Compare `joint.jsonl`, `disabled.jsonl` and `frozen.jsonl` inside `my-G`. The ensemble has additional readers trained separately. Keep the archived models intact for `--verify`. See `START.md` for individual experiments, human review and failed checks. The [release](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-evidence-20261216) groups downloads by experiment. Historical discovery scripts document sampling. Since search indexes change, reproduction starts with archived messages and result snapshots. See `NOTICE.txt` for sources and scope.

## 8. Which tickets did attention tuning recover?

**Make a prediction.** If both versions put the original ticket in the top five, will a better version choice recover one more ticket? Look for an example before reading the table. The weights and defaults in sections 1–7 stay unchanged.

Extract the bundled `version-lab.zip` in this tutorial directory. Open `version-lab/workshop.html` for an output-layer exercise or `audit.html` to explore budgets. The following Python 3.11 standard-library commands replay saved predictions and rankings offline.

```sh
python -m zipfile -e version-lab.zip version-lab
cd version-lab
python -B -S check_files.py
python -B -S first_run.py --ticket a001
python -B -S devices.py
python -B -S new_sample.py
python -B -S reg_trial.py
python -B -S single/replay.py
```

**One query per ticket.** Within each row, switch only the attention LoRA in the last nine blocks. Keep the readout, scheduler and retrieval priors fixed. A Chinese first hit requires a correct version and the original issue in the top five. All tickets count.

| Chinese tickets | Off → on | Interpretation |
|---|---:|---|
| 3,222 on A40 | 1,173 → 1,194 | 46 gains and 25 losses |
| Same tickets, laptop reload | 1,177 → 1,188 | Net +11, with zero inside the paired 95% interval stratified by batch |
| Same tickets, laptop retraining | 1,174 → 1,191 | These three rows reuse the same tickets |
| 354 additional tickets, primary AI reading | 164 → 163 | Four gains and five losses. The other two AI readings give 0 and +1 net |

Why isolate attention? On the 354 tickets, changing from the base model to the full shared system raises first hits from 155 to 165. The attention switch alone loses one hit. On the original 3,222 tickets the shared system loses just six hits on reload, yet 221 first choices change. Hardware, batching and numerical implementation all vary.

**Try a registry with affected versions.** Search the summaries of 3,093 original tickets in 103 held-out [Apache Jira](https://doi.org/10.5281/zenodo.14253918) project families. Compare `github_disabled` and `github_enabled` to isolate the attention update learned on Chinese data. Both yield 527 top-five hits, with 12 gains and 12 losses. Requiring an affected-version match as well gives 241 → 249. Only 169 tickets can move across the top-five cutoff by switching versions. Boosting both in one query retrieves 569 but cannot identify a unique version. A missing field does not imply a working release.

**Keep the eight-ticket pilot separate.** Each comes from a different unseen Chinese repository. The sole version in the hidden title serves as a proxy. With the native readout, base and experimental weights achieve six and eight joint hits. With one trained readout, base, earlier and experimental weights achieve seven, eight and seven. The experiment gains one and loses one against base. The title supplies no independent fault confirmation and the pilot fell short of its planned size.

**Train locally.** The extracted `README.md` includes source verification, a two-step smoke test and four epochs of attention training. On a 12 GB laptop GPU, 2,173 tickets took 544 updates and peaked at 7,448 MiB reserved by PyTorch. Check the input and label hashes before comparing `pc/logs/trained`. Training ends with the attention adapter. The tables above always replay archived predictions.

## AI assistance

I used Codex to help prepare public inputs, implement training and checks and write the bilingual tutorial. For A–H, three independent, shuffled readings from the same AI model family were combined by majority vote per version. Readers did not see predictions or search pages. E–H used GPT-6.1-Sol, a different reader configuration from A–D. Development evidence spans and numeric roles were also AI-assisted. Human relabeling remains open. Readers can share systematic errors.

A useful correction was to separate finding required items sooner from delaying extra requests. A model can improve strict completion just by moving the wrong version to the end. The recorded request positions, the attribution split and the failed rebatching check let readers examine the effect directly.

Section 8 reports three AI readings, registry fields and title proxies separately. None has been independently validated by human annotators.
