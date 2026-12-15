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

# Which threads can we recover with 100 searches?

In [c074](https://github.com/jd-opensource/nutui/issues/1551) someone reports a persistent failure after upgrading to 3.5.6. The next person asks about its cause and mentions 3.6.32. In a batch of 220 repositories, the 3.5.6 query moved from position 107 to 62. That changes whether the first 100 requests recover the thread.

## Start with one pair

Use Python 3.10+ in the tutorial folder or extract the [quick archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-coverage-20261215/ling-issue11-coverage-20261215.zip). Only the standard library is required. From a shell, run `python -B -S triage.py` for the example and `python -B -S reproduce.py` to verify the results offline.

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

## Measure coverage with identical scheduling

Each request searches one repository for one quoted version. An issue earns one point the first time a reported version finds its source within the first five results. Average the count over all integer budgets B from 1 to 440. Open `coverage.html` in either ZIP to inspect the comments behind a win or loss at a chosen budget.

```{code-cell} python
from evaluate_triage import report
from triage import read

snapshot = read(Path("snapshot.json"))
summary, curves = report(snapshot)
budget = 100
for key in ("native", "calibrated+R", "head653", "head653+R", "new", "new+R"):
    stats = summary["methods"][key]
    print(key, "covered", curves[key]["covered"][budget],
          "mean", round(stats["mean"], 2), "strict", stats["strict"])
```

**R estimates retrieval success.** When dotted numbers immediately followed a Latin letter in historical comments, a search for just the number was less likely to return the thread. Group by the character directly before the first occurrence. For v or V, another ASCII letter and everything else, the estimated rates were 14.7%, 29.0% and 94.4%. Use (hits + 1) / (requests + 2) in each group over 1,646 saved lookups from 823 earlier issues. This is an empirical association. The ranking model sees no test search results, repository names, issue numbers or numerical version order.

Multiply the masked Ling report probability by R when enabled. Every row below uses the same scheduler, multiplying the lower score within an issue by `1 − 0.75 × higher score` before sorting. Ties use a hash of issue id and position. Budgets count searches only. Inference cost is separate.

| Same scheduler | B = 50 | B = 100 | B = 200 | Mean covered | Strict /129 | Lookups for strict policy |
|---|---:|---:|---:|---:|---:|---:|
| Native Ling | 34 | 56 | 76 | 73.63 | 40 | 325 |
| Tuned rules + SVM | 35 | 64 | 99 | 82.57 | 65 | 163 |
| Tuned rules + SVM + R | 40 | 73 | 98 | 84.53 | 65 | 163 |
| 230 head | 36 | 71 | 97 | 83.96 | 71 | 145 |
| 451 head | 34 | 69 | 98 | 83.44 | 64 | 129 |
| Previous 653 head | 38 | 71 | 97 | 83.43 | 67 | 135 |
| 230 head + R | 39 | 77 | 98 | 85.64 | 71 | 145 |
| 451 head + R | 39 | 76 | 99 | 85.39 | 64 | 129 |
| 653 head + R | 41 | 80 | 98 | 85.40 | 67 | 135 |
| New head alone | 37 | 70 | 97 | 83.76 | 74 | 153 |
| **New head + R** | 40 | 77 | 97 | 86.01 | 74 | 153 |

**What changed?** The new model with R gained 2.58 issues over the previous 653 head, paired 95% interval [+0.99, +4.34] from 5,000 repository resamples. It won at 358 budgets, tied at 76 and lost at 6. These budgets are correlated. Without R the new head gained only 0.33. Applying R to both heads left a gap of 0.61 [−0.19, +1.58]. The older head with R covered three more issues at B = 100. Most of the gain comes from estimating retrieval success. The independent contribution of swapping projections remains uncertain. R alone averaged 61.50.

**Read the final columns separately.** A strict decision must choose all and only reported versions and find the source for each one within five results. Of 129 reported issues, at most 95 were recoverable in full. The new head passed 74 versus 67 for the previous model, issuing 18 more requests. When each budget must be spent in full, average strict counts instead fell from 56.08 to 52.37. Check the strict curves if missed versions or extra lookups carry high costs.

## Inspect a success and a regression

```{code-cell} python
for name in ("c074", "c189"):
    j = next(i for i, row in enumerate(snapshot["issues"]) if row["id"] == name)
    print(name, snapshot["issues"][j]["url"])
    for key in ("head653", "head653+R", "new", "new+R"):
        position = 1 + snapshot["orders"][key].index(2 * j)
        print("  ", key, "first comment at", position)
```

[c189](https://github.com/agentscope-ai/AgentTeams/issues/809) uses both `v1.1.2` and `1.1.2` for one version in the first comment. The first occurrence alone led R to demote a valid hit from request 58 to 226. Even in c074, the per-issue policy incorrectly includes the second version. Recovering the known thread does not establish a resolution.

## Refit on CPU

Extract the [full archive](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-coverage-20261215/ling-issue11-reproduce-20261215.zip) on its own. It includes cached states, prior projections, training labels, review votes, public search records and the protocol. Use a fresh CPU environment. For intervals alone use `python -B -S reproduce.py --bootstrap`.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -B reproduce.py --refit --bootstrap
```

- `train_triage.py` learns 3,072 projection coefficients, two A/B margin coefficients and a bias over frozen NF4 Ling. One prompt reads the target alone, the other includes both comments with reversed choices. Each yields 1,536 values. Choose among 60 configurations in `config.json` by out-of-fold coverage in five repository groups. The selected penalty, contrast and temperature are 0.05, 0 and 1.6. The cutoff −0.2 optimizes strict retrieval near the best exact decision count.
- `comparison.py` computes scores using only development data and unlabeled inputs. `evaluate_triage.py` joins votes and search results afterwards. Try `python -B -S evaluate_triage.py --budget 50` for a different budget. The refit checks weights, predictions, all orders, decisions and the actual queue. Floating-point results may differ across environments.
- Training uses 1,053 issues across 991 repositories. Keep initial labels for the original 230. Previously evaluated sets of 221, 202, 240 and 160 now contribute majority labels to development only. The 220 test repositories are disjoint from development. Reject repeated comments after version masking and whitespace normalization. Sampling depends on keywords, dates and available pages. Authors may differ and 88 pairs are adjacent. Each comment must name one distinct dotted candidate. Short numbers have extra context checks and can still be measurements.
- Codex assisted with collection, code, fitting, tests and writing. Three isolated readers from one AI family voted in different orders. Use a majority per comment. All three agreed on 199 issues. No independent human labels are available. All 440 source comments were checked through a second endpoint. All 440 searches retained the first five results or all available results if fewer.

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
python -B -S comparison.py --states test-new.bin --weights trained.json --output scored.json
python -B -S evaluate_triage.py --predictions scored.json
```

[Earlier two- and three-prompt tutorial](https://github.com/cai-56/ling-cookbook/blob/b377e82060dbb462e52deb461a60dd67fb881aaa/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite.md) · [Earlier training and individual results](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-reviewed-20261215) · [Generative QLoRA exercise](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
