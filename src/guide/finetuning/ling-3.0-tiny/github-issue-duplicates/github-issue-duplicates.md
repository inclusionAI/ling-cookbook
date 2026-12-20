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

# Finding the original GitHub issue among five candidates

After a folder rename, search results still point to the old path. One earlier report mentions outdated search results after a rename. Another describes renaming a directory whose name contains spaces. Both mention renaming. Only the first explains the new report.

This recipe uses [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) to select a candidate for a maintainer to inspect. The first experiment compares next-token scores for A through E and N. The second scores each candidate independently and applies a rejection threshold. The third combines BM25 and model scores and trains abstention separately. The inference CLI renders N as `NONE` when none of the candidates matches. The scripts leave GitHub unchanged.

### Replay the published decisions

Run these commands from the recipe directory with Python 3.10+ and a network connection. The downloader verifies the SHA-256 of the text-free score archive from the [GitHub release](https://github.com/neilmorse/ling-cookbook/releases/tag/ling-issue-duplicates-v1). This path runs without a GPU or the base model.

```bash
export RUN="$HOME/ling-duplicates"
python3 -B fetch_assets.py --output "$RUN/snapshot"
python3 -B replay_scores.py --input "$RUN/snapshot/scores.jsonl.gz"
```

Expect 11 validation fits, three previous thresholds and 20 comparisons on each of four test splits plus their aggregate. Fusion ranked 150 of 180 retrieved originals first. Gated fusion answered 180 of 323 queries correctly, including abstentions. The two denominators measure different tasks.

The archive covers 1,112 queries across eight splits. It contains aligned BM25 features, margins from three models, labels and 604 removal controls. Surrogate numbers preserve within-repository order and cluster fold membership. Issue text, user information and GitHub IDs are omitted. Replay starts from the scores. To redo retrieval, audit dates or labels, or train LoRA adapters from scratch, supply your own corpus in section 3.

## 1. Inspect two examples

Run the cell from this directory. The six handcrafted English reports in `demo.jsonl` exercise the interface, one per label. The first example has answer C. The second requires abstention. Keep these separate from benchmark results.

```{code-cell} python
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("demo.jsonl").read_text().splitlines()]
for row in rows[:2]:
    print(row["query"])
    for slot, text in zip("ABCDE", row["candidates"]):
        print(slot, text)
    print("Gold", "NONE" if row["label"] == "N" else row["label"])
```

## 2. Set up a single GPU

From this directory in the repository run `python -B -m unittest` to check the dataset and metrics. The example below uses Linux, Python 3.12 and one BF16-capable NVIDIA GPU. Select an available GPU on your machine and keep artifacts outside the repository.

```bash
python3.12 -m venv "$HOME/.venvs/ling-duplicates"
source "$HOME/.venvs/ling-duplicates/bin/activate"
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
export RUN="$HOME/ling-duplicates"
mkdir -p "$RUN"
python download.py --model "$RUN/models"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models"
python evaluate.py --model "$RUN/models" --data demo.jsonl --output "$RUN/demo.json"
```

The downloader checks each file from [ModelScope](https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny) against the [cookbook SHA-256 manifest](../traceable-dialogue-memory/model-files.json). The loader executes the checkpoint's custom Python implementation. Use a verified local directory. Triton compiles kernels on first use.

### Use the published adapters

After installing the dependencies and preparing the base model, [fetch both LoRA adapters and configurations](https://github.com/neilmorse/ling-cookbook/releases/tag/ling-issue-duplicates-v1). The first demo checks both adapters. The last command only requires PyTorch and the score archive. It refits the matched fusion comparisons in section 7 on CPU by default.

```bash
python fetch_assets.py --output "$RUN/snapshot" --adapters
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" --adapter "$RUN/snapshot/round1"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" \
  --adapter "$RUN/snapshot/round2" --decision "$RUN/snapshot/round2/decision.json"
python compare_fusion.py --input "$RUN/snapshot/scores.jsonl.gz" --output "$RUN/matched.json"
```

## 3. Build comparable candidate lists

Prepare one de-identified issue per line of `$RUN/inputs.jsonl` using data you have permission to use. These two lines illustrate the schema. Retrieval needs a larger historical pool.

```json
{"repo":"example/editor","number":1,"created_at":"2026-01-02T00:00:00Z","title":"Old search paths after rename","body":"","duplicate_of":null}
{"repo":"example/editor","number":8,"created_at":"2026-02-02T00:00:00Z","title":"Search hits point to stale file names","body":"After renaming a directory","duplicate_of":1}
```

1. Use `duplicate_of` for a confirmed link to an earlier issue in the same repository. Unlinked reports can enter the candidate pool. In the first two experiments, only confirmed duplicates become queries. Discard broken chains, ambiguous exact copies across clusters, and excluded clusters.
2. Within each repository, split by query time at the 70th and 85th percentiles. Keep a cluster in its latest split and drop its earlier queries in other splits. Reserve entire repositories for a separate check. Candidate pools are disjoint.
3. Run BM25 over strictly earlier root issues in the same repository and split. Count titles twice. Shuffle the top five positive-scoring results, skipping queries with fewer than five. Assign N when the known original is absent. Keep a sixth candidate, when available, for the removal test.
4. Keep the first 110 cleaned title characters and 85 body characters, then limit each report to 44 tokens. Never show the model IDs, retrieval rank, duplicate links or labels.

## 4. Train and evaluate

```bash
python prepare.py --input "$RUN/inputs.jsonl" --output "$RUN/data" \
  --holdout-repo QwenLM/qwen-code --holdout-repo langchain-ai/langchain --seed 42
python train.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
  --validation "$RUN/data/validation.jsonl" --output "$RUN/adapter"
python evaluate.py --model "$RUN/models" --adapter "$RUN/adapter" \
  --data "$RUN/data/test.jsonl" "$RUN/data/holdout.jsonl" \
  --train "$RUN/data/train.jsonl" --validation "$RUN/data/validation.jsonl" --pairs --latency 98 --output "$RUN/comparison.json"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" --adapter "$RUN/adapter"
```

If you do not reserve a repository, remove the `--holdout-repo` flags and the `holdout.jsonl` argument. Prepare nonempty training and validation files with both covered and missing originals in validation. Use a fresh adapter directory for each run.

The [configuration](config.json) uses seed 42, batches of eight and two epochs. Train rank-8 LoRA with alpha 16 on attention projections in the last eight layers. Leave the backbone, experts and router frozen. Disable thinking and KV caching, right-pad inputs, and compute six-way cross-entropy at the last real token. Select the checkpoint with the highest mean of validation selection accuracy and rejection accuracy, keeping the earlier one on a tie.

## 5. Reading the results

Queries have recorded GitHub duplicate links. The VS Code training, validation and test splits contain 440, 92 and 98 queries. An additional 16 LangChain and 2 Qwen Code queries span just 12 original reports. Treat this cross-repository sample as exploratory.

- The original is present in 78 of 98 test lists. Selection accuracy uses those 78 queries. False selection rate uses the other 20. Overall accuracy counts correct selections and correct abstentions.
- The BM25 top result always selects a candidate. Pairwise scoring chooses the unique highest Y minus N score above zero. The adapted pairwise result tests transfer since the adapter was trained only on entire lists.
- Rotate candidates left by one position and compare identities after reversing the mapping. For covered queries, replace the original with the sixth result when available and separately count false selections.
- For the first dataset, use a seeded shuffle and time all 98 queries individually after warm-up. P95 includes tokenization and transfer of predictions to the host. It excludes model loading, retrieval and network time. Memory is peak allocated PyTorch memory.

These queries test abstention when the known original is missing. They cannot establish performance on genuinely novel issues. An unlinked candidate may still match. Historical text may have been edited after creation. The split-specific root pools also differ from a live repository. Third-party issue text and trained weights are separate from the code.

### Results on one RTX A6000

Epoch 2 scored higher on validation. Peak allocated training memory was 18.17 GiB. The LoRA adapter contains 934,912 trainable parameters. This table uses batches of eight queries, including the final partial batch.

| Method | Overall correct | Correct when covered | False picks when absent ↓ | False picks after removal ↓ | Rotation agreement |
|---|---:|---:|---:|---:|---:|
| BM25 first | 58/98 | 58/78 | 20/20 | — | — |
| Base, list | 33/98 | 14/78 | 1/20 | 4/78 | 77.6% |
| LoRA, list | 36/98 | 22/78 | 6/20 | 16/78 | 61.2% |
| Base, pairs | 52/98 | 51/78 | 19/20 | 78/78 | — |
| LoRA, pairs | 51/98 | 50/78 | 19/20 | 76/78 | — |

Listwise LoRA found eight more originals and made five more false selections. The equal-weight mean of selection and rejection accuracy fell from 56.5% to 49.1%. On the small cross-repository sample, correct list decisions rose from 10/18 to 12/18. These results do not justify automatically marking duplicates.

| Method | Correct, single | Same choice as batch | Single P95 | Peak, single |
|---|---:|---:|---:|---:|
| Base, list | 35/98 | 95/98 | 282 ms | 14.78 GiB |
| LoRA, list | 36/98 | 90/98 | 288 ms | 14.79 GiB |
| Base, pairs | 53/98 | 82/98 | 288 ms | 15.00 GiB |
| LoRA, pairs | 54/98 | 85/98 | 290 ms | 14.87 GiB |

Changing batch size can change the prediction. One early reload scored 37/92 on validation, compared with 38/92 during training. In the final seeded run the saved and loaded adapter tensors matched exactly. Two consecutive passes gave identical answers at 38/92. The cause of the earlier variation remains unresolved. See the [evaluation record](results/comparison.json) and [training record](results/history.json).

## 6. Second experiment · Pair ranking and abstention

The first adapter selected more originals but made more false matches. Start a fresh LoRA from the same base with the same 440 queries, target layers, learning rate and epoch count.

1. **Mine hard negatives.** Score only the five training candidates with the frozen base model. Exclude the linked original. Choose the highest-scoring rival and the top BM25 result. If that result is the original or already selected, take the second-highest rival instead. This produces 289 known positives and 880 weak negatives. Eight queries have the original in sixth place. Keep reserve candidates out of training.
2. **Rank independent pairs.** Each prompt contains one new report and one historical report without slot letters. Sort by candidate text, right-pad to 192 tokens, score Y minus N and restore the caller's order. Average the positive and negative binary losses separately and add a smooth ranking loss encouraging a one-logit gap. Missing-original queries only contribute negative loss.
3. **Abstain when uncertain.** Given candidate scores $s_i$ with a unique winner $k$, use $s_k - \log(1 + \sum_{j \ne k} e^{s_j})$ to account for alternative matches and abstention. Emit `NONE` on ties or if the score does not strictly exceed the threshold. This decision score has no probability calibration guarantee.
4. **Freeze the checkpoint and threshold.** On 92 validation queries, sweep thresholds from −12 to 12 by 0.5, allowing an all-abstain fallback. Cap false picks at 12.5% separately for natural absences (3 of 24) and removals (8 of 68). Weight selection accuracy at 50% and the two correct rejection rates at 25% each. Save the highest-scoring checkpoint and its threshold. Neither cap is guaranteed on test data.

5. **Check for excessive abstention.** Both epochs selected just 10 of 68 covered validation originals. Freeze the checkpoint and use the same validation data to refine the threshold separately for all three models. Compare the coarse rule with two finer grids at increments of 0.05, one using the relative score and one using the highest pair score alone. Use the same objective and constraints, preferring the coarse rule on ties. Test results do not enter this choice.

```bash
python mine.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
  --output "$RUN/mined.json"
python train_pairs.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
  --validation "$RUN/data/validation.jsonl" --mined "$RUN/mined.json" \
  --output "$RUN/pairs"

compare_ling_duplicates() {
  python compare_pairs.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
    --validation "$RUN/data/validation.jsonl" \
    --data "$RUN/data/test.jsonl" "$RUN/data/holdout.jsonl" "$@"
}
compare_ling_duplicates --latency --output "$RUN/base.json"
compare_ling_duplicates --latency --adapter "$RUN/adapter" --output "$RUN/round1.json"
compare_ling_duplicates --latency --adapter "$RUN/pairs" --output "$RUN/round2.json"
compare_ling_duplicates --refine --output "$RUN/base-refined.json"
compare_ling_duplicates --refine --adapter "$RUN/adapter" --output "$RUN/round1-refined.json"
compare_ling_duplicates --refine --adapter "$RUN/pairs" --output "$RUN/round2-refined.json"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" --adapter "$RUN/pairs" \
  --decision "$RUN/round2-refined.json"
```

Reuse the paths, splits and first adapter from section 4. Omit `holdout.jsonl` if unavailable. Append independent test files after `--data`. To reproduce a refined decision, pass the corresponding output via `--decision`. Inference only reads `method` and `threshold`. Without that option the pair adapter uses the coarse rule in its own `threshold.json`. The original and first adapter default to listwise inference.

### Replication results

Peak allocated training memory was 19.95 GiB. Validation selected the first epoch of the new LoRA and an absolute threshold. A unique candidate must score strictly above 1.0 on Y minus N.

Each batch has up to eight queries. All pair models use the same inference and calibration procedure. The original listwise variants retain their original inputs. Balanced accuracy averages selection accuracy on covered queries and correct abstention on naturally missing originals. The removal test is separate.

### VS Code test split

| Method | Overall correct | Correct if covered | False picks if missing ↓ | False picks after removal ↓ | Balanced accuracy | Rotation agreement |
|---|---:|---:|---:|---:|---:|---:|
| Base, list | 33/98 | 14/78 | 1/20 | 4/78 | 56.5% | 77.6% |
| Round 1, list | 36/98 | 22/78 | 6/20 | 16/78 | 49.1% | 61.2% |
| Base, pairs | 41/98 | 23/78 | 2/20 | 11/78 | 59.7% | 100.0% |
| Round 1, pairs | 37/98 | 19/78 | 2/20 | 9/78 | 57.2% | 100.0% |
| Round 2, pairs | 36/98 | 18/78 | 2/20 | 8/78 | 56.5% | 100.0% |

Before abstention, the pairwise ranker put the original first on 48/78 queries for the base, 49/78 for the first adapter and 55/78 for the second. BM25 put it first 58 times. The refined second adapter made four fewer false picks and four fewer correct selections than the first listwise adapter, leaving overall accuracy at 36/98. Canonical sorting and inverse slot mapping explain rotation agreement. Changing batch size can still change predictions.

For a fresh [Zed repository](https://github.com/zed-industries/zed/issues) holdout, take 3,800 consecutive public reports ordered by creation time. Keep queries from October 1 through December 18, 2026 with a confirmed duplicate chain leading to an earlier root within that window. These 51 queries cover 44 roots. Evaluation uses them only after calibration. The original was retrieved in 23 cases and absent in 28.

| Method | Overall correct | Correct if covered | False picks if missing ↓ | False picks after removal ↓ | Balanced accuracy | Rotation agreement |
|---|---:|---:|---:|---:|---:|---:|
| Base, list | 28/51 | 1/23 | 1/28 | 0/23 | 50.4% | 96.1% |
| Round 1, list | 27/51 | 2/23 | 3/28 | 2/23 | 49.0% | 84.3% |
| Base, pairs | 33/51 | 10/23 | 5/28 | 9/23 | 62.8% | 100.0% |
| Round 1, pairs | 30/51 | 7/23 | 5/28 | 8/23 | 56.3% | 100.0% |
| Round 2, pairs | 32/51 | 9/23 | 5/28 | 7/23 | 60.6% | 100.0% |

The second adapter made 5/28 false picks on Zed and 5/9 on the combined LangChain and Qwen Code sample. The validation cap does not generalize reliably across repositories. Keep a maintainer in the loop. See the [training log](results/pairs/history.json) and full calibration results for the [base](results/pairs/base-refined.json), [first adapter](results/pairs/round1-refined.json) and [second adapter](results/pairs/round2-refined.json).

## 7. Third experiment · Rank fusion and a separate abstention model

First rank the five candidates. Then decide whether to recommend the winner. Keep the second adapter frozen and fit two small models on the same GPU.

1. **Data.** Supplement the earlier 440 training and 92 validation queries with 6,600 historical issues from [PowerToys](https://github.com/microsoft/PowerToys/issues) and [Rust](https://github.com/rust-lang/rust/issues). Split at the 75th percentile of query time per repository and isolate original-issue clusters. This adds 189 training queries and 68 validation queries. Hold out all 5,000 issues in a separate [Flutter](https://github.com/flutter/flutter/issues) snapshot for the blind test.
2. **New issues.** Separate retrieval misses from independently fixed issues. Set `"reviewed_unique": true` with a null `duplicate_of` only after checking for a separate merged fix, no duplicate flag or parent, and no equivalent among the five earlier results. Review the issue and fix together. There are 123 such issues in training, 10 in validation and 50 in the blind test. Use closure evidence only for labeling. An unlabeled issue is insufficient evidence. A limited history can miss earlier reports, and retrospective selection may favor easy cases.
3. **Rank.** Fit a linear ranker with five-way cross entropy on the 327 training queries with a retrieved original. Each candidate contributes log-transformed BM25 using `log1p`, BM25 divided by the sum of query IDFs, score relative to the maximum, reciprocal rank and the independent Y−N margin.
4. **Abstain.** Generate out-of-fold winners with five folds grouped by original issue. This separates the new ranker's training examples from its predictions for the gate. The frozen adapter has already seen the earlier training split. Fit binary logistic regression to predict whether the winner is correct using scores, leads over alternatives and agreement between signals. Give half weight to controls that replace the original with the sixth result. Both fits use standardized features and L2 strength 0.025. Abstain on a tie.
5. **Choose a threshold.** Use only the 160 validation queries. Correct selection when covered has weight 1/2. Rejection on misses, reviewed new issues and removal controls each have weight 1/6. Cap false selections at 12.5% separately, allowing at most 6/51, 1/10 and 12/99. These caps need not transfer to test data. Fit and calibrate standalone gates for BM25, the base model and both adapters under the same rules.

For your own data, score the blind set in a fresh process per model. Optionally add the extra Zed split as `$R3/data/fresh.jsonl` before evaluation, with the same scoring fields and the query window from section 6. The released archive already includes this split.

Use the Bash environment and weights from section 6. Prepare two additional disjoint, de-identified inputs, `dev-inputs.jsonl` and `blind-inputs.jsonl`, in the format from section 3. Mark only reviewed new issues. Leave review notes, PRs and closure evidence out of the prompt. Substitute your blind repository name. Validation needs all four groups.

```bash
R3="$RUN/round3"
mkdir -p "$R3/data"
python prepare.py --with-scores --input "$RUN/inputs.jsonl" --output "$R3/data" \
  --holdout-repo QwenLM/qwen-code --holdout-repo langchain-ai/langchain
python prepare.py --with-scores --development --input "$RUN/dev-inputs.jsonl" --output "$R3/dev"
cp "$R3/dev/train.jsonl" "$R3/data/multi_train.jsonl"
cp "$R3/dev/validation.jsonl" "$R3/data/multi_validation.jsonl"
python prepare.py --with-scores --input "$RUN/blind-inputs.jsonl" --holdout-repo flutter/flutter \
  --output "$R3/unseen"
cp "$R3/unseen/holdout.jsonl" "$R3/data/blind.jsonl"

cache_ling_scores() {
  python score_fusion.py --model "$RUN/models" --output "$R3/$1" "${@:2}" \
    --data "$R3/data/"{train,multi_train,validation,multi_validation}.jsonl
}
cache_ling_scores base
cache_ling_scores round1 --adapter "$RUN/adapter"
cache_ling_scores round2 --adapter "$RUN/pairs"
python train_fusion.py --data "$R3/data" --cache "$R3" --first "$RUN/adapter" \
  --second "$RUN/pairs" --output "$R3/heads.json"

eval_splits=(test)
for name in fresh holdout; do
  if [[ -s "$R3/data/$name.jsonl" ]]; then eval_splits+=("$name"); fi
done
eval_splits+=(blind)
score_ling_test() {
  for split in "${eval_splits[@]}"; do
    python score_fusion.py --model "$RUN/models" --output "$R3/$1" "${@:2}" \
      --data "$R3/data/$split.jsonl"
  done
}
score_ling_test base
score_ling_test round1 --adapter "$RUN/adapter"
score_ling_test round2 --adapter "$RUN/pairs"
python evaluate_fusion.py --data "$R3/data" --cache "$R3" --heads "$R3/heads.json" \
  --previous "$RUN" --splits "${eval_splits[@]}" --output "$R3/results.json"
head -n 1 "$R3/data/blind.jsonl" | python infer.py --model "$RUN/models" \
  --adapter "$RUN/pairs" --fusion "$R3/heads.json"
```

`--fusion` expects five aligned `bm25_scores` and a positive `query_idf` from the same retrieval pool. Use a new run directory after changing data, model files, adapters, prompt, tokenizer or library versions. Cached scores are checked against the recorded environment and input digest. Tables use eight queries per batch. Single-query inference can differ.

On validation, thresholding the fusion score kept 34/99 correct matches. The separately fitted gate kept 12/99. Before inspecting test metrics we also fitted a compact gate with the winner's score and lead alone. It kept 12/99. Validation utility selected the original gate among the two trained gates. Direct thresholding remains a separate control.

### Matched comparison

Ranking counts use covered queries before abstention. The base and both adapters have separately fitted gates for the decision columns. BM25 first always returns a suggestion. Both fusion rows share one ranker. Total correct includes valid abstentions and excludes removal controls.

| Method | VS Code rank | VS Code total | Flutter rank | Flutter total | Flutter false on misses ↓ | Flutter false on new ↓ |
|---|---:|---:|---:|---:|---:|---:|
| BM25 first | 58/78 | 58/98 | 54/70 | 54/156 | 36/36 | 50/50 |
| Base | 48/78 | 37/98 | 41/70 | 87/156 | 8/36 | 8/50 |
| Round 1 | 49/78 | 31/98 | 44/70 | 90/156 | 5/36 | 3/50 |
| Round 2 | 55/78 | 39/98 | 45/70 | 87/156 | 8/36 | 9/50 |
| BM25 + cutoff | 58/78 | 23/98 | 54/70 | 103/156 | 5/36 | 4/50 |
| BM25 + gate | 58/78 | 40/98 | 54/70 | 95/156 | 5/36 | 6/50 |
| Fusion + cutoff | 67/78 | 49/98 | 59/70 | 97/156 | 19/36 | 24/50 |
| Fusion + gate | 67/78 | 39/98 | 59/70 | 96/156 | 4/36 | 4/50 |

On Flutter, fusion ranked five more retrieved originals first than BM25. The separate gate falsely selected a candidate on four of the 50 reviewed new issues, 20 fewer than directly thresholding fusion. It retained only 18 correct matches. A cutoff on BM25 divided by the sum of query IDFs scored 103/156 on Flutter, ahead of the gated fusion result of 96/156. Keep a maintainer in the loop for any issue closures.

Flutter pair scores in this table come from separate processes. PEFT warned about an existing configuration during the original sequential adapter run. In fresh processes, ten vectors changed for the first adapter and the last four query vectors changed for the second. Fusion ranked 59/70 originals first compared with 60/70 in the initial run. All 156 gated fusion decisions and 70 removal checks matched. The cause is unresolved.

The offline history pools reflect partitioning, retrospectively confirmed links and collection windows. False selection can shift across repositories. See [split sizes](results/fusion/splits.json), [validation and coefficients](results/fusion/heads.json) and [all comparisons](results/fusion/results.json).

### Isolating the effect of fine-tuning

As a post-hoc check, refit the same fusion pipeline for each frozen scorer. Keep the candidates, folds, features, regularization, validation rule and full gate fixed. This comparison did not change model selection or thresholds. Counts pool four test splits by query, with Flutter shown separately. Direct ranking uses only the corresponding Y−N margin.

| Frozen scorer | Direct ranking | Fused ranking | Gated fusion total | Flutter fused ranking | Flutter gated total |
|---|---:|---:|---:|---:|---:|
| Base | 110/180 | 149/180 | 184/323 | 60/70 | 97/156 |
| Round 1 | 113/180 | 148/180 | 179/323 | 60/70 | 94/156 |
| Round 2 | 121/180 | 150/180 | 180/323 | 59/70 | 96/156 |

Round 2 ranked 11 more originals first than the base model on direct scoring. The difference shrank to one after matching fusion, and the base pipeline answered four more queries correctly with abstention. BM25 alone ranked 132/180 originals first. LoRA accounts for only part of the improvement over that comparator. Generalization remains uncertain. See [matched refits](results/fusion/matched.json).

**Isolation and limits.** An offline audit of 3,672 distinct issues found no cross-split overlap in issue IDs, original clusters, normalized texts or normalized 44-token excerpts. Some separate candidates share titles or error templates. In the VS Code test split the partitioned pool had 475 root issues and retrieved 78/98 originals. Using all 3,141 eligible roots in the same snapshot with the same earlier-only rule lowered coverage to 70/98. This offline reranking exercise does not establish live retrieval performance. Duplicate links and closure evidence reflect the collection date and may postdate the query.

**Replay scope.** Earlier logs use separate forward passes. Recalibrating the three previous thresholds from the published scores yields the same cutoffs, although the first adapter makes 7/68 false selections on validation removals compared with 6/68 in its earlier log. Replay verifies the third experiment's decision tables from the archived margins.

## 8. AI assistance

Codex helped write the BM25 pipeline, LoRA training loop, evaluation scripts, tests and six illustrative reports. Duplicate labels come from recorded GitHub duplicate links. To check for shortcuts, the pipeline isolates original-issue clusters, keeps retrieval ranks out of LM prompts and tests both candidate rotation and original removal. Codex also reviewed the issue and fix evidence and earlier candidates for the third experiment's new-issue labels.
