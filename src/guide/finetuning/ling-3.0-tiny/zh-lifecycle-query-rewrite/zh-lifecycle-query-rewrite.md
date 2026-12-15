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

# After a hit, when should the other search wait?

Only comment 2 of [j212](https://github.com/vivominigame/issues/issues/213) reports a failure. The previous model found the thread at request 71 and queried the extra version at 215. The new positions are 87 and 436. An extra request leaves ordinary coverage intact but loses strict credit. This example motivates the paired objective.

## Start with one pair

Use Python 3.10+ in the tutorial folder or extract the [quick archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-joint-20261215/ling-issue11-joint-20261215.zip). Only the standard library is required. From a shell, run `python -B -S triage.py` for the example and `python -B -S reproduce.py` to verify the results offline.

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```{code-cell} python
from pathlib import Path
import subprocess
import sys

def run(*args):
    subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", *args], check=True)

run("triage.py")
run("reproduce.py")
```

The first comment reports a crash on 2.1.3. The second reports recovery after upgrading to 2.1.4. Decision `10` produces `repo:owner/project is:issue "2.1.3"`. A decision of `00` asks for clarification. The CPU just ran the learned projection on real Ling states in `example.json`. New comments require feature extraction.

## Measure both outcomes with a fixed budget

Each GitHub search uses the repository, the issue filter and a quoted version string. Replay the same 520 responses in each model's order. Change `budget` below to any integer from 1 through 520.

```{code-cell} python
from triage import read
from evaluate_triage import report

snapshot = read("snapshot.json")
metrics, curves = report(snapshot)
budget = 100
for name in ("head1053+R", "calibrated+R", "refit+R", "report+R", "new+R"):
    series = curves[name]
    print(name, series["covered"][budget], series["strict"][budget],
          round(metrics["methods"][name]["mean"], 2), round(metrics["methods"][name]["mean_strict"], 2))
```

Each row gives the method, ordinary and strict counts at that budget, then the two means over all budgets.

- Ordinary coverage counts a thread once at least one required version returns the original issue in the top five.
- Strict retrieval requires a nonempty set of reported versions. Search all of them and only them, finding the source every time. An extra search can lose credit. Of 260 issues, 136 have a report and 105 can be fully retrieved.
- Every system uses every allocated request, including unsuccessful ones. Each prefix gets the same weight. All systems must tie at the final budget. The comparison matches search counts. Feature extraction costs differ.

| Model | Any@50 | Any@100 | Strict@100 | Any@200 | Mean any | Mean strict |
|---|---:|---:|---:|---:|---:|---:|
| `native3+R` | 36 | 62 | 46 | 87 | 86.46 | 45.98 |
| `rules_svm+R` | 43 | 77 | 59 | 101 | 93.15 | 54.95 |
| `calibrated+R` | 44 | 73 | 54 | 98 | 92.57 | 52.61 |
| `head653+R` | 47 | 89 | 72 | 104 | 96.72 | 64.78 |
| `head1053+R` | 47 | 89 | 70 | 107 | 97.42 | 59.53 |
| `refit+R` | 46 | 89 | 70 | 107 | 97.60 | 60.21 |
| `report+R` | 46 | 90 | 72 | 107 | 97.33 | 61.31 |
| `transfer+R` | 47 | 88 | 70 | 108 | 97.46 | 64.99 |
| `new+R` | 46 | 90 | 73 | 107 | 97.53 | 67.58 |

Mean ordinary counts for the published model, the new model and tuned rules with SVM are 97.42, 97.53 and 92.57. Mean strict counts are 59.53, 67.58 and 52.61.

Every `+R` row uses the previously published recovery estimates. The character before the first version occurrence selects one of three rates. They are 14.71% for v/V, 29.01% for other ASCII letters and 94.37% otherwise. Apply sigmoid to the model scores, multiply by the same R, discount the lower score within a thread by `1 − 0.75 × higher score` and sort globally. Test lookups never inform these estimates.

- `native3` averages three original signed A/B margins. `rules_svm` adds half the rule score to a character SVM. `calibrated` tunes the blend across five development folds. Both SVMs use all 1,273 pairs.
- `head653` is an earlier checkpoint. `head1053` uses the original [published weights](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-coverage-20261215). `refit` retrains that architecture with fixed hyperparameters on the same 1,273 pairs as the new model.
- `report` uses the new classification projection alone at the old temperature of 1.6. `transfer` attaches the new paired output to the published projection. `new` combines both new components. These controls separate the two training effects.

| New minus control | Any Δ [95% CI] | Strict Δ [95% CI] | Any W/T/L | Strict W/T/L |
|---|---:|---:|---:|---:|
| `head1053+R` | +0.11 [-0.61, +0.77] | +8.05 [+6.02, +10.11] | 140/287/93 | 477/23/20 |
| `refit+R` | -0.07 [-0.80, +0.59] | +7.37 [+5.40, +9.36] | 127/273/120 | 462/27/31 |
| `head653+R` | +0.81 [+0.06, +1.71] | +2.80 [+0.83, +4.91] | 246/226/48 | 390/76/54 |
| `calibrated+R` | +4.96 [+2.42, +7.67] | +14.97 [+9.87, +20.02] | 450/70/0 | 517/3/0 |
| `rules_svm+R` | +4.38 [+1.83, +7.05] | +12.63 [+7.65, +17.54] | 478/42/0 | 512/7/1 |
| `native3+R` | +11.07 [+7.61, +14.85] | +21.60 [+16.17, +26.92] | 477/43/0 | 514/6/0 |
| `report+R` | +0.20 [-0.22, +0.63] | +6.27 [+4.90, +7.70] | 145/301/74 | 467/32/21 |
| `transfer+R` | +0.07 [-0.59, +0.72] | +2.59 [+1.04, +4.28] | 111/276/133 | 416/41/63 |

Use 5,000 paired resamples of entire repositories, rebuilding both differences for every sample. The percentile intervals are marginal, with no multiple-testing adjustment. Win/tie/loss counts compare the new model with each control across highly correlated budgets. For ordinary coverage, at least one lower bound is nonpositive. Stable superiority to all three controls remains unproven. For strict retrieval, all three lower bounds exceed zero.

Per-thread decisions can abstain. With threshold -0.6 the new model makes 168 requests and passes 87 issues strictly. The previous model makes 156 requests and passes 82. Use the mean strict count above for a matched-budget comparison.

**Where is the gain?** Against the published release, mean ordinary coverage gains 0.11 and mean strict retrieval gains 8.05. With matched training examples the differences are −0.07 and +7.37. Attaching the paired output to the old projection moves mean strict retrieval from 59.53 to 64.99. The new projection raises it to 67.58. At 50 requests the old system still covers one more thread.

## Inspect the cost of an extra request

For illustration select unanimous cases with a single required and retrievable version. The first row shows a delayed extra search. The others show the largest advance and delay of the correct request. The cell prints positions in comment order.

| Issue | Required comment | Old correct / extra position | New correct / extra position |
|---|---:|---:|---:|
| [j212](https://github.com/vivominigame/issues/issues/213) | 2 | 71 / 215 | 87 / 436 |
| [j014](https://github.com/xiaoquantou/jd_spider/issues/3) | 1 | 229 / 495 | 156 / 481 |
| [j246](https://github.com/mayabot/mynlp/issues/32) | 2 | 152 / 95 | 275 / 107 |

```{code-cell} python
for case in ['j212', 'j014', 'j246']:
    j = next(i for i, r in enumerate(snapshot["issues"]) if r["id"] == case)
    row = snapshot["issues"][j]
    print(case, row["url"], row["votes"], row["ranks"])
    for name in ("head1053+R", "new+R"):
        order = snapshot["orders"][name]
        print(name, [1 + order.index(2*j + i) for i in (0, 1)])
```

Open `coverage.html` in the [quick archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-joint-20261215/ling-issue11-joint-20261215.zip). Switch to the strict curve and filter for threads where only one side scores. Inspect both comments and their request positions.

## Refit both heads on CPU

Extract the [full archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-joint-20261215/ling-issue11-joint-cpu-20261215.zip) into an empty directory. It includes all three Ling caches, excerpts, sources, old weights, search results and individual scores. Use a separate CPU environment. For intervals alone, run `python -B -S reproduce.py --bootstrap` in either archive.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -B reproduce.py --refit --bootstrap
```

1. **Represent each comment.** Freeze NF4 Ling and mask dotted candidates. Collect the last-position representations from a standalone prompt and a contextual prompt with reversed labels. A third prompt with short examples supplies states at layer 17 and the final layer. Mean-pool masked comment tokens without prompts at layers 10 and 19. This requires four passes per comment compared with two previously. The model has no version value, repository field, issue number or live search feature.
2. **Detect reports.** `train_triage.py` normalizes the six 1,536-dimensional blocks separately. Fit a 9,221-parameter logistic projection on them and four margins with regularization 0.14. In five repository folds, score each pair using a model trained without that repository. Refit the projection on all development examples.
3. **Learn paired priorities.** Use the 1,043 out-of-fold pairs with historical searches. A shared nine-weight output takes a comment score, the two report probabilities and interaction terms. Smooth pairwise comparisons approximate ranks. When only one version is required, strict credit lasts from a valid hit until the extra request, with a minimum duration of zero. When both are required, credit starts at the later hit. Optimize mean ordinary coverage plus 0.06 times mean strict count, penalizing departure from the initial weights. The two heads have 9,230 trainable parameters together.
4. **Verify.** `comparison.py` reads development data and unlabeled inputs. `evaluate_triage.py` joins votes and test lookups. The refit checks weights, predictions, decisions, every ranking and the final request queue. Floating-point behavior may vary across environments.

## Vary the training repositories

After the external evaluation we ran a sensitivity check. Drop one of five development repository groups at a time, refit both architectures and tuned rules with SVM, and reuse the same 260 external issues and fixed R. The strict gain over the matched old architecture is positive in all five fits, ranging from 5.97 to 8.59. The ordinary difference ranges from −0.20 to +0.25 and is positive in two fits. Both gains over tuned rules with SVM are positive in all five fits. These fits share data.

Run `python -B variance.py` in the full archive to compare `variation-replay.json` to `variation.json`. The history section tests omitted logged cases with training-only R. The external section retains the same published R. No model selection used this check.

## Sources, limitations and use of AI

The 1,273 development pairs from 1,211 repositories include the previous 220 test cases. The current 260 test pairs each come from a new repository and have no duplicated masked comment with development. Authors may differ and 145 pairs are adjacent. Dates, keywords, public availability and short-number filters affect the sample. Some dotted numbers may be measurements. Finding a known source does not establish resolution.

I used Codex for collection, implementation, training, tests and writing. Tracking only the first hit missed the cost of subsequent false searches, so I also checked the exact set at every budget. Three isolated AI readers from one model family reviewed independently shuffled pairs. A majority per comment sets the reference. All three agreed on 256/260 whole pairs. Independent human labels are still missing. All 520 original comments were verified through another endpoint. The snapshot retains up to five results per search.

The full archive includes two offline ballots under `blind/`. Send only the individual HTML ballot to each rater for independent review. The Chinese instructions in that folder explain adjudication and recomputing both curves and intervals with human labels.

## Export new features on a GPU

Use the pinned [official checkpoint](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) after reviewing its custom code. The test export used Linux, Python 3.10, CUDA 11.8, a single A40, double-quantized NF4, BF16 and 10,838 MiB peak reserved memory. Save the example as `mine.jsonl` with one object per line. Set `RECIPE_GPU` to the selected GPU UUID and replace the repository name. Use a separate environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python encode_ling.py --model "$MODEL" --inputs mine.jsonl --output mine.bin
python -B -S triage.py --inputs mine.jsonl --states mine.bin --repo owner/project
```

Add `--budget 1` for a single prioritized request. For multiple repositories replace `--repo` with `--projects projects.json` using a mapping like `{"demo1":"owner/project"}`. Short numbers are flagged for review. Re-export to a fresh path if contents or row order change. Whitespace outside strings and JSON key order are ignored by the input digest.

To regenerate both feature sets in the full archive from the base model, run these extra steps. The last command checks predictions against the saved rankings and decisions. Hardware, quantization and batch composition can affect the result.

```bash
python encode_ling.py --model "$MODEL" --inputs records/dev-inputs.jsonl --output train-new.bin
python encode_ling.py --model "$MODEL" --inputs records/test-inputs.jsonl --output test-new.bin
python train_triage.py --states train-new.bin --output trained.json
python -B comparison.py --states test-new.bin --weights trained.json --output scored.json
python -B -S evaluate_triage.py --predictions scored.json
```

[Previous release](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-coverage-20261215) · [Earlier two- and three-prompt tutorial](https://github.com/cai-56/ling-cookbook/blob/b377e82060dbb462e52deb461a60dd67fb881aaa/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite.md) · [Earlier training and individual results](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-reviewed-20261215) · [Generative QLoRA exercise](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
