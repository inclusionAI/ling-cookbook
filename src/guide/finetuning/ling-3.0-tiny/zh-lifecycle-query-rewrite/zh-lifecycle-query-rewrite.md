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

# Chinese conversational query rewriting with Ling-3.0-tiny

After asking when Python 3.9 was released, a user follows up with “When did it stop receiving maintenance?” A standalone search query needs the version and the new lifecycle event. The adapter in this recipe generated “Python 3.9 停止维护的时间” for the Chinese dialogue in `example.json`.

## Which reports warrant a version search?

One person suggests an upgrade. Another reports that it still crashes. We want a search for every version with a reported failure. With two reports, this can mean zero, one or two searches. If neither report gives evidence of failure, the assistant asks for reproduction details.

[Download the replay bundle](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-dialogue-20261214/ling-issue11-dialogue-20261214.zip), extract it and open **工单复核.html** to compare individual decisions offline. Or run the following commands with Python 3.10+ and its standard library in the extracted folder. The first verifies all 17 result groups. The next two replay [a correction](https://github.com/Moriafly/SaltPlayerSource/issues/1178) and [a mistake](https://github.com/lkyero/GitHubDesktop_zh/issues/43). Try `d131` for two failures or `d017` for a clarification. No requests are sent by the viewer unless you follow a link.

    python -B -S verify_recipe.py
    python -B -S dialogue_query.py --id d149
    python -B -S dialogue_query.py --id d011

### Correct only if the entire set matches

Each issue has two chronological public GitHub comments with different dotted versions, sometimes written by different authors about different components or environments. There are 221 new issues from 206 repositories excluded from all three development panels. Of these, 81 pairs are consecutive in their source threads. The final three columns reuse the same test set with different labels or restrictions.

| Standalone method | All 221 | Blind majority 221 | Adjacent 81 | Single failure 82 |
| --- | ---: | ---: | ---: | ---: |
| Failure and negation rules | 151 | 152 | 54 | 51 |
| Character SVM | 144 | 148 | 56 | 45 |
| Rules + SVM | 163 | 164 | 58 | 55 |
| Native Ling, comment only | 63 | 64 | 27 | 17 |
| Native Ling, quote in context | 92 | 95 | 40 | 32 |
| Native Ling, two prompts | 77 | 79 | 33 | 21 |
| Two scales and one intercept | 136 | 138 | 60 | 38 |
| **Tuned Ling output layer** | **174** | **174** | **66** | **58** |

Native Ling, two prompts vs tuned, counted as tuned wins and losses, gives 102 wins and 5 losses for tuned. The difference is +43.89 pp, 95% interval [+36.61, +50.92]. Rules + SVM vs tuned, counted as tuned wins and losses, gives 26 wins and 15 losses for tuned. The difference is +4.98 pp, 95% interval [−0.48, +10.8]. The paired intervals use 5,000 bootstrap samples of entire repositories. Intervals spanning zero do not establish a stable lead. See the `dialogue` entry of `replay/summary.json` for all comparisons, including the fixed review budget.

By gold set, tuned got 25/39 with a first-only report, 33/43 with a second-only report, 32/39 with two reports and 84/100 with no positive evidence. It proposed 132 annotated searches, included 30 extra versions and missed 28 versions.

**Forced choice is a separate diagnostic.** If told that exactly one report is positive, taking the larger tuned score yields 75/82 vs 62/82 for the native questions and 62/82 for the original native failure / recovery pair. On the earlier 63 cases, the re-run gave 62/63 for native Ling and 62/63 for a new forced-choice layer fitted on the original 195 examples. The previous LoRA system had 60/63. Those outcomes were already known during design.

The native margin on e027 moved from +0.058 to −0.180 when batching these 63 examples with the 221 new ones. We also replayed the original ordering of 195 and 63 with the same new forced-choice weights. Native got 61/63 and tuned got 62/63. A one-case change on this sample is fragile. To repeat, pass `dialogue/original-order.jsonl` to the forced-choice prediction command below with a separate output directory. Run `python -B -S order_check.py` to inspect the saved comparison.

There is a recall trade-off. Native Ling missed 12 reports vs 28 for tuned, but included 172 extra versions vs 30. The hybrid won on first-only failures (27 vs 25). Native won on dual failures (35 vs 32). A recall-critical use case needs its own threshold study.

### Labels and an actual search check

We sampled short public Chinese version discussions. We removed quoted blocks, handles, URLs and formatting. Direct reports, reproduction and agreement with an existing symptom count. Questions alone, suggestions, an environment without symptoms and recoveries do not. An authoring AI labeled each comment. Three isolated AI reviewers from the same family then judged all pairs from text alone. Their votes were unanimous on 213 pairs. Majority and initial labels agreed on 215/221 pairs and 436/442 comments. All disagreements are retained. Independent human validation is still missing. The sample is enriched for version discussions and may overlap pretraining data.

We sorted issue IDs by SHA-256 and queried both versions for the first 60 cases using GitHub issue search. For versions with reports, the source appeared in the first five results 39/47 times. The corresponding rate for other versions was 58/73. Either query can retrieve the source thread. This is a reachability check. It cannot establish correct attribution, resolution or which version was faulty. See `dialogue/search.jsonl` for the snapshot of public issue numbers.

We fetched all 442 public comments again before release, checked their cleaned text, positions and timestamps, and saved SHA-256 digests of the original bodies. Offline verification checks the packaged receipts. For an optional live comparison, run `python -B -S dialogue_source.py --id d149`. Edits, deletions and API limits can affect the live check.

### Refit from the native checkpoint

Mask dotted versions. For each comment, ask about it alone, then provide both comments in order and quote the target explicitly with the A/B labels reversed. The native score averages the oriented margins. Calibration only learns two scales and an intercept. The tuned layer additionally learns two 1,536-dimensional projections on final hidden states, equivalent to a rank-one A/B output correction per prompt. This totals 3,075 parameters. Both arms share frozen NF4 Ling with BF16 computation. The new model uses no earlier adapter, version ordering heuristic, rules or repository names. We compared two prompt designs by five-fold development accuracy grouped by repository. Referring to comment positions gave 176/230. Explicit quotations gave 188/230. We refit the second on 230 training issues from 183 repositories. Details and penalty selection are in `dialogue/protocol.txt`.

Use the GPU dependencies below. Select one BF16-capable CUDA device and place the original model in `models/Ling-3.0-tiny`. Test inference on one A40 took 285.83 seconds including loading and reserved up to 10834 MiB in PyTorch. Batching and hardware can change floating-point results. Compare the output files by ID with `dialogue/`. The live command uses the packaged head. The CPU verifier always uses the published snapshot.

    python fit_dialogue.py --model models/Ling-3.0-tiny --inputs dialogue/train-inputs.jsonl --labels dialogue/train-labels.jsonl --output fitted
    python fit_dialogue.py --model models/Ling-3.0-tiny --inputs dialogue/inputs.jsonl --weights fitted/dialogue-head.json --output predicted
    python dialogue_query.py --model models/Ling-3.0-tiny --repo example/app --turns "1.2.0 打不开" "升级到 1.2.1 正常了"

To rerun the historical two-choice experiment with a separately fitted native head, use the same checkpoint.

    python contrast_transfer.py --model models/Ling-3.0-tiny --inputs focus/inputs.jsonl --labels focus/labels.jsonl --output historical
    python contrast_transfer.py --model models/Ling-3.0-tiny --inputs dialogue/both.jsonl --weights historical/contrast-head.json --output historical

## Historical experiment with a known failure and recovery

A [kernel build report](https://github.com/hangc0276/Linux-Kernel-Learning/issues/1) describes an error in 2.6.24 and says it does not occur in 2.6.26. A nearby keyword points to 2.6.26. The model proposes `repo:hangc0276/Linux-Kernel-Learning is:issue "2.6.24"`. Replay this correction, a Kotlin upgrade that the model gets wrong, and a case where both fail.

    python -B ticket_query.py --id e044
    python -B ticket_query.py --id e039
    python -B ticket_query.py --id e033
    python -B ticket_check.py

Run these with Python 3.10+ and the standard library. The first three print the candidate, competing choices, evidence URLs and annotation. The last prints the external panel. Use only when two numeric versions refer to the same component and the report contrasts one failing version with one working or fixed version. Ask for clarification otherwise. The metric checks the affected version string. The program never runs the suggested search. Retrieval success, causality, release dates and resolution are untested here.

| Exact version matches | Five-fold development | New repositories |
| --- | ---: | ---: |
| Higher version | 161/195 | 46/63 |
| Nearby failure and recovery cues | 178/195 | 57/63 |
| Character logistic model, same training data | 152/195 | 48/63 |
| Raw Ling, two prompts | 182/195 | 61/63 |
| Step-120 LoRA, two prompts | 182/195 | 60/63 |
| New residuals without the version-order term | 183/195 | 61/63 |
| **Prespecified LoRA plus residuals and order term** | **184/195** | **60/63** |

**Raw Ling with the same prompts got one more external case right.** Always picking the first mention, the cue rule, raw Ling and the adapted system all matched all 11 two-part examples. The net gain over cues came from openings (47 vs 44). These results do not establish an advantage from fine-tuning itself or on multi-turn requests.

The new panel spans 60 repositories, with 50 opening excerpts, 2 comments, 8 title/reply pairs and 3 pairs of comments. Only the last 11 have two turns. The primary system identified 16/17 older and 44/46 newer failures. It gained five and lost two against the cue heuristic, with 56 ties. Resampling repositories 3,000 times gave a 95% interval of −2 to +8 net cases. The standalone gain remains uncertain. The adapted and unmodified two-prompt LoRA each won once against the other. Removing the order term got 61. This is an ablation and did not change the primary choice.

A separate logistic combination of version order, cues and character scores trained on out-of-fold predictions got 57/63. Adding either two-prompt LoRA score gave 62/63. The adapted combination gained five cases and lost none against the local combination. Keep this separate from the standalone result and the 19 release questions below.

### How to repeat both experiments

First, a rank-one update of the A/B output rows trained on 130 synthetic contrasts fell from 174 to 172 matches on the 195 public issues. The cue rule got 178. We then treated all 195 as development, with exploratory five-fold splits by repository across 168 repositories. A final head trained on all development data was frozen before evaluation on separate repositories and disjoint version-masked texts. A duplicate id keyword crashed the first CPU replay. The original lock is `focus/before-replay.json`. Only the replay script digest changed in `focus/freeze.json`.

Ask separately about failure and recovery with version numbers replaced by A and B, then exchange the aliases. For each prompt subtract final non-padding representations across the two orders, reversing the recovery contrast. Fit two rank-one residuals on the A/B output rows and one order coefficient by binary cross-entropy, 3,073 parameters in total. Keep the trunk and step-120 LoRA frozen. The primary score does not consume any cue scores. Adding only the learned order coefficient to the unmodified LoRA matched 60/63. No external labels entered training.

[Development sources](focus/labels.jsonl) · [External inputs](tickets/inputs.jsonl) · [Labels and links](tickets/labels.jsonl) · [Protocol](tickets/protocol.txt) · [Head](tickets/ticket-head.json) · [Scores](tickets/external.jsonl) · [Untuned control](tickets/untuned.jsonl). Codex helped search, select, label and verify excerpts. One AI annotated this sample. There was no second human annotation. Markup and links were removed. Two comments may come from different users, with intervening posts omitted. Targeted search limits generalization and does not rule out pretraining overlap.

Use the GPU environment below, select one BF16-capable CUDA device by UUID in CUDA_VISIBLE_DEVICES and put the [step-120 weights](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1) in `adapter/`. In order, these commands train the folds and final head, predict without labels, score raw Ling on matching prompts and run a new request. With NF4 and BF16 on one A40, extracting the development and external features took about 196 and 77 seconds excluding loading. Compare outputs by id against the corresponding files in `tickets/`. Floating-point scores may vary by device and batch. The packaged replay continues to read the original records.

    python fit_tickets.py --inputs focus/inputs.jsonl --labels focus/labels.jsonl --model models/Ling-3.0-tiny --adapter adapter --output refit
    python fit_tickets.py --inputs tickets/inputs.jsonl --weights refit/ticket-head.json --model models/Ling-3.0-tiny --adapter adapter --output retest
    python untuned_tickets.py --inputs focus/inputs.jsonl tickets/inputs.jsonl --model models/Ling-3.0-tiny --output raw-control
    python ticket_query.py --model models/Ling-3.0-tiny --adapter adapter --repo demo/editor --text "之前 3.6.2 打不开共享目录，刚才装了 3.7.1 可以正常进了"

Repeat the initial synthetic experiment in a working copy. To refit the combination on CPU, run `python ticket_check.py --fit-fusion` in a copy containing the desired `tickets/cross.jsonl`. This replaces the combination coefficients and character scores.

    python focus_data.py
    python tune_focus.py --fit --inputs focus/train.jsonl --model models/Ling-3.0-tiny --adapter adapter --output synthetic
    python tune_focus.py --inputs focus/inputs.jsonl --weights synthetic --model models/Ling-3.0-tiny --adapter adapter --output synthetic-test

## Start with a wrong version

A user mentions NumPy 1.23, then finds 1.25 in the lockfile. Asked when the lockfile version first shipped, the adapter still selects 1.23. Replay the failure and then confirm what to look up. The second command returns the snapshot date and provenance. A user correction earns no model credit.

    python lifecycle_answer.py --id j1-6
    python lifecycle_answer.py --id j1-6 --confirm "NumPy 1.25" --event release

If a version appears only in assistant messages, it is offered separately as unverified. For `j3-6`, check the merchant dashboard version before looking up its support date. Of the 23 cases requiring confirmation, 20 include the target in user-derived options and three need assistant context. This post-hoc check uses labels to verify availability. It does not measure whether users select correctly.

    python lifecycle_answer.py --id j3-6
    python lifecycle_answer.py --id j3-6 --confirm "Next.js 13" --event eol

**Recheck the main tables in one command.** Run in this directory with Python 3.10+. The command checks the v1 evaluation ZIP by SHA-256 and reads four data files. It executes the scripts here. Omit `--fetch` in the integrated offline bundle, or use `--archive path/to/ling-issue11-evaluation.zip` with a local v1 archive. No model, GPU or third-party packages required.

    python verify_recipe.py --fetch

[Download the integrated replay bundle](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-dialogue-20261214/ling-issue11-dialogue-20261214.zip) and run `python -B verify_recipe.py` after extraction. The verifier checks 140 files and 17 result groups covering history baselines, diagnostics, transfer and automatic answer coverage. A mismatch returns a nonzero exit code. See `replay/` for per-case results and summaries. Interpret overlapping panels separately. CPU reranking uses saved generations. GPU regeneration is described below.

## When can we skip a clarification?

**New issues.** Try the [StarRocks 2.2 question](https://github.com/StarRocks/starrocks/issues/4095#issuecomment-1090098894). There was no record at question time. A later lookup retrieves the [2.2.0 GitHub publication date](https://github.com/StarRocks/starrocks/releases/tag/2.2.0). The third command withholds a date for a missing final tag.

    python release_window.py --id field-03 --as-of asked
    python release_window.py --id field-03
    python release_window.py --id field-09

We selected one public Chinese follow-up, the current title and an earlier excerpt for each of 19 additional repositories. Thirteen targets are supported by a question or an explicit reply. Six lack the requested final tag in the index. Up to six releases before the question and 16 after it yielded 331 records. Inputs, labels, lookup and inference code were frozen locally before A40 generation with the base and the step-120 adapter. This is a convenience sample. The six missing records are excluded from ranking.

| Release search | Correct automatic / 13 | Wrong / 19 | Confirmation needed on positives / 13 | Dates returned for missing records / 6 |
| --- | ---: | ---: | ---: | ---: |
| Previous exact-version check | 1 | 0 | 12 | 0 |
| New policy without a model | 6 | 0 | 7 | 0 |
| New policy with all history, base or adapter, each | 6 | 0 | 7 | 0 |

Require a version named by the user in the question and a unique visible final release. The line 2.2 can match 2.2.0 but cannot substitute 2.2.1. Rewrites can suggest tags only. At each question's timestamp no date was returned in any of the 19 cases. Credit this improvement to the lookup rule. On the 13 positives, raw BM25 nDCG@10 was 0.3550 for user history, 0.0485 for base and 0.2410 for v1. Generating the full batch took 102.60 and 81.25 seconds respectively, excluding load. Skip generation for named release lines.

**Multiple versions.** Keep strict confirmation by default. Opt in with `--policy agree` to independently identify the version, scope or upgrade direction and event in user text. Return a sourced date only if the top hit matches that evidence. Use `--method rule` for the evidence alone.

    python lifecycle_answer.py --id case-001 --policy agree
    python lifecycle_answer.py --id j1-6 --policy agree
    python lifecycle_answer.py --id case-171 --method rule
    python lifecycle_answer.py --id case-171 --policy agree

| Automatic correct / incorrect | 24 AI-authored cases | 192 swapped inputs |
| --- | ---: | ---: |
| Strict with v1 | 1 / 0 | 0 / 0 |
| Evidence alone | 5 / 0 | 58 / 2 |
| User-history agreement | 2 / 0 | 28 / 1 |
| Base agreement | 1 / 0 | 27 / 0 |
| Adapter agreement | 4 / 0 | 55 / 0 |

The remaining cases require confirmation. Rules alone got one additional case right on the 24 prompts. On swapped inputs, agreement blocked both Terraform errors and also withheld three correct replies. These two panels informed rule design. This post-hoc result cannot guarantee zero errors in production.

[Protocol](field/protocol.txt) · [Dialogue sources](field/cases.jsonl) · [Targets](field/labels.jsonl) · [Run](field/run.json). Inspect `replay/field.jsonl`, `replay/reviewer-cases-coverage.jsonl` and `replay/paired-coverage.jsonl`. Use `predict_pairs.py` with `field/inputs.jsonl` and a new output directory to regenerate. Codex helped source public excerpts and implement the rules. Each excerpt links back to its source.

## Try it first: keep the question, swap the versions

The insurance form uses Angular 19 and the claims dashboard uses Angular 17. When was the form's framework first released? Exchange just the two versions and ask the identical Chinese question. The adapter produces “Angular 19 首次发布的时间” and “Angular 17 在投保页面首次发布的时间”. Both rank the right document first. Concatenating the user's turns retrieves both documents but puts version 19 first both times: this BM25 implementation uses a set of query terms and loses their order.

Run from the recipe directory with Python 3.10+ and no dependencies, network or GPU. Open `pairs.html` to compare methods or filter for regressions. Inspect every top ten in `rankings.jsonl`.

    python verify_pairs.py --output replay/pairs
    python pair_report.py --output pairs.html
    python evidence_search.py --output replay/public

In the original test, 104 of 120 final turns occur verbatim in training. This separate challenge keeps the published step-120 adapter fixed. Each of 96 new questions has two synthetic six-message histories. We take the first and third most recently released numeric cycles launched before 2025 and out of support by December 7, 2026 for each of 24 projects outside training. We ask about release and end of support for each location. The index includes 518 ended cycles, two documents per cycle. Generation sees dialogues, not labels or documents. No checkpoints were selected on these pairs.

| Method | Mean nDCG@10 (192) | Top 1 | Both top 1 / 96 | Both top 10 / 96 |
| --- | ---: | ---: | ---: | ---: |
| Follow-up only | 0.0063 | 0 | 0 | 2 |
| User turns | 0.7965 | 94 | 0 | 96 |
| Base rewrite | 0.3826 | 66 | 24 | 34 |
| Adapter v1 | **0.9253** | **170** | **80** | 92 |
| User turns + version rule | 0.8761 | 132 | 39 | 96 |
| Base + version rule | 0.5867 | 103 | 44 | 54 |
| Adapter v1 + version rule | 0.9292 | 171 | 82 | 93 |

With 10,000 paired bootstrap draws over projects, v1 gains 0.1288 over user turns (95% interval [0.0928, 0.1603]) and 0.5427 over the base ([0.4595, 0.6254]). It beats concatenation on 21 projects but loses on MariaDB, MySQL and nginx. Both sides rank first for 45/48 pairs with exact location names and 35/48 with indirect descriptions. The dialogues share a structure; these are not 192 independent user sessions.

The optional `context_rank.py` prioritizes an explicitly named version or a unique version supported by a user clause sharing a three-character cue with the question. It fires on 82 queries. It helps v1 on three and hurts on two: the cue “环境用” in `case-171` and `case-175` picks disaster recovery instead of load testing. Both correct hits drop from rank one to three. The mean difference is +0.0038 [−0.0118, 0.0206]. This is not a training gain or the default ranking.

[Source and hash manifest](paired/manifest.json) · [Inference record](paired/run.json) · [Labels](paired/labels.jsonl). Chinese records adapt `releaseDate` and `eol` from a [fixed endoflife.date snapshot](https://github.com/endoflife-date/endoflife.date/tree/594edcc7185ddea78b1ac4c46a9836eaa2cb2996/products) with project policy links. Dates are not individually verified against upstream or current support guarantees. [Source license](https://github.com/endoflife-date/endoflife.date/blob/594edcc7185ddea78b1ac4c46a9836eaa2cb2996/LICENSE)

To regenerate, first prepare the model, release files and one visible GPU as described below. Use a fresh output directory. To check overlap alone, append `--train data/train.jsonl` to the first CPU command.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python predict_pairs.py --inputs paired/inputs.jsonl --model models/Ling-3.0-tiny \
      --selection results/selection.json --adapter adapter --output generated-pairs
    python verify_pairs.py --predictions generated-pairs --train data/train.jsonl

## Does a rewrite retrieve the right date?

**Independent prompts.** Three AI reviewers who had seen the public recipe each authored eight dialogues without seeing each other's questions or these new predictions. Each has four or six history turns and a final question with no exact training match. These simulations reuse the 24 projects and index from the swap test. Twenty-three target records differ. We retained the repeated Grafana 11.4 target. Inputs, answers and rules were frozen locally before A40 generation with the same base and step-120 adapter. A first hit requires the correct project, version, event and date.

| Method | Exact first hit / 24 | Wrong version within project | nDCG@10 |
| --- | ---: | ---: | ---: |
| User history | 10 | 11 | 0.7279 |
| All history | 11 | 11 | **0.7808** |
| Last explicit version and event cue | 7 | 8 | 0.3382 |
| Base | 8 | 4 | 0.3980 |
| Adapter v1 | **17** | 7 | 0.7734 |

Using 10,000 paired project resamples, the first-hit improvement in percentage points was 37.5 over base (95% interval [12.5, 58.3]), 29.2 over user history [8.3, 50.0] and 25.0 over all history [0, 50.0]. The nDCG@10 difference against all history was −0.0074 with an interval crossing zero. Superiority over all cheap alternatives remains unproven. Generation time divided by input count was 5.25 seconds for base and 3.16 for v1. This includes equal-length batching and first-generation overhead, excludes loading and does not measure serving latency.

The planned check required a single project/version in the rewrite, explicit support in user text and an event match. It returned nine records for v1, three with the wrong version. The subsequent multi-version confirmation step automatically returned only one correct record, asking for clarification on the other 23. This sacrifices coverage. Supply a JSON dialogue with `--dialogue` and a rewrite with `--query`, or use `--method history`. Check the suggested combinations of names and numbers before confirming. Consult the project policy for contract-specific support.

**Public excerpts.** We separately selected Chinese questions from 20 GitHub repositories, keeping the repository name, shortened current title, an earlier reply excerpt and the question stripped of quotes, handles and excess whitespace. Roles are mapped and titles may have changed. Seventeen targets have a named version or a linked reply. Three more require inference. Search 1,254 historical GitHub release records for the UTC publication date of the referenced tag. Later replies are absent from generation. A tag alone cannot establish whether a bug was fixed or predict a future release.

| 17 documented targets | Exact first hit | Wrong version within project | nDCG@10 |
| --- | ---: | ---: | ---: |
| User history | 2 | 13 | 0.1823 |
| Base | 1 | 1 | 0.0588 |
| Adapter v1 | 2 | 13 | 0.1823 |

V1 tied user history on each project's nDCG. Against base it had five wins, eleven ties and one loss, mean difference 0.1235, 95% interval [−0.0757, 0.3263]. Base also had 14 wrong projects and one empty ranking. Mean generation cost was 4.42 seconds for base and 3.92 for v1. The first non-preview release after the question in that repository got 10/17. Prioritizing a version in the question produced 14/17 candidates with no rewrite, all history, base or v1. Six could be confirmed automatically, all correct. Only one could be confirmed at question time. Including inferred cases, all history and v1 both got 17/20 with lookup. Prefer simple version lookup for this task.

    python release_lookup.py --id t06 --as-of asked
    python release_lookup.py --id t06

PaddleOCR 3.0.2 was unpublished at question time. The first command returns no record. Retrospective lookup retrieves 2025-06-18. The CLI only searches recorded releases.

[Reviewer protocol](reviewer-cases/protocol.txt) · [Reviewer run](reviewer-cases/run.json) · [Issue protocol](release-lookup/protocol.txt) · [Sources](release-lookup/cases.jsonl) · [Target evidence](release-lookup/labels.jsonl) · [Issue run](release-lookup/run.json). Local input hashes have no third-party timestamp. To regenerate, use the preceding GPU command with `reviewer-cases/inputs.jsonl` or `release-lookup/inputs.jsonl` and separate new output directories.

## Data and splits

The corpus contains 215 Chinese lifecycle facts derived from official version tables. Each passage records its project, version, event, date precision, schedule status and source. The end-of-support and latest-patch dates for .NET 7 are separate evidence. The snapshot is dated December 3, 2026. [Python version table](https://devguide.python.org/versions/) · [Node.js release schedule](https://github.com/nodejs/Release/blob/main/schedule.json) · [PostgreSQL versioning policy](https://www.postgresql.org/support/versioning/) · [.NET support policy](https://dotnet.microsoft.com/en-us/platform/support/policy/dotnet-core)

| Split | Projects | Queries |
|---|---|---:|
| Train | Python and Node.js | 480 |
| Development | Python and Node.js, with versions held out from train | 60 |
| Final test | Entire PostgreSQL and .NET projects held out | 120 |

Templates create dialogues for entity references, time constraints, and their combination. The input is the dialogue followed by the final user turn. The training loss covers the standalone target query and its end marker. The lookup corpus contains facts from all four projects.

## Download the reproducibility assets

[Dataset](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-lifecycle-data.zip) · [LoRA adapter](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-lifecycle-adapter.zip) · [CPU evaluation bundle](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-issue11-evaluation.zip)

The original evaluation ZIP has the first version of the scripts. Use the verifier above for current replay. For individual commands, extract only `data/` and `results/` from that bundle beside this notebook. Keep the current scripts. GPU inference also requires `adapter/` from the adapter archive.

## CPU replay

The reproducibility bundle includes the fixed corpus and samples in `data/`, and the original predictions, top 10 document IDs and per-query scores in `results/`. Run from this recipe directory with Python 3.10 or later.

```bash
python evaluate.py score --split test --data-dir data \
  --predictions results/test/predictions.jsonl --output replay/cpu

python prepare_data.py --from-corpus data/corpus.jsonl \
  --manifest data/manifest.json --output replay/data
```

The data builder reproduced all five JSONL files and the manifest byte for byte.

## Offline retrieval demo

On CPU, generate a standalone browser demo from the 16 public scenarios and saved LoRA rewrites. Extract `data/` from the evaluation bundle beside this notebook, then open the generated HTML in a browser.

```bash
python demo_lifecycle.py --data-dir data --html lifecycle-demo.html
```

The first case retrieves the official PostgreSQL 10 end-of-support record dated `2022-11-10`. The second preserves the rewrite for an ambiguous `.NET 8` / `.NET 9` reference and asks for an explicit version. Each candidate shows the event, date precision, planned or recorded status, and official source.

Use `--case-id source-pg-hubs10` for single-case JSON, or supply a dialogue and the raw output of live inference via `--dialogue` and `--query`.

## GPU inference and training

The measured run used one NVIDIA A40, Python 3.10.20 and CUDA 11.8. Training took about 80 minutes and PyTorch reported 7.13 GiB peak allocated GPU memory. These commands pin the tested stack. FLA 0.5.0 emits its Triton recommendation warning with this 3.2.0 runtime, which was used for training and evaluation. The BF16 base is ModelScope revision `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`. [Official base model](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?set to one GPU you are allowed to use}"
```

The selected adapter is in `adapter/`. Its weights have SHA-256 `4cf3b8460162bdd54cd824d740ec93303f16fa5414d9d3834fad1dac235681f6`.

```bash
python evaluate.py rewrite --model models/Ling-3.0-tiny \
  --adapter adapter --dialogue example.json

python evaluate.py predict --split test --model models/Ling-3.0-tiny \
  --data-dir data --selection results/selection.json --adapter adapter \
  --output replay/gpu-test
```

The training configuration uses NF4 double quantization and rank-8, alpha-16 LoRA on attention projections. Run the following to train and select on development data.

```bash
python train_qlora.py --config train.json --model models/Ling-3.0-tiny \
  --data-dir data --run-dir runs/train

python evaluate.py predict --split dev --model models/Ling-3.0-tiny \
  --data-dir data --train-run runs/train --output replay/dev
```

## Fixed BM25 comparison

Every method uses the same BM25 index (`k1=1.2`, `b=0.75`), version tokens and Chinese characters and bigrams. Base and adapted models share the same snapshot, NF4 quantization, prompt and greedy decoding. Batches contain equal token lengths and require no padding. The development comparison selects among steps 40, 120 and 240 by nDCG@10, with ties going to the earlier checkpoint. The adapter hash and protocol are locked before final test.

Development base scores 0.6613. The candidates score step-0040 0.8192, step-0120 0.8359, final 0.8359, selecting step-0120.

| Split | Follow-up | Base rewrite | Full history | User turns | QLoRA rewrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall (120) | 0.0661 | 0.4680 | 0.7578 | 0.8165 | 0.8825 |
| PostgreSQL (60) | 0.0000 | 0.4906 | 0.7932 | 0.8715 | 0.8786 |
| .NET (60) | 0.1321 | 0.4454 | 0.7225 | 0.7615 | 0.8863 |
| Entity (40) | 0.0740 | 0.4113 | 0.6302 | 0.7447 | 0.8192 |
| Time (40) | 0.0809 | 0.4546 | 0.7631 | 0.7891 | 0.8282 |
| Entity + time (40) | 0.0433 | 0.5381 | 0.8802 | 0.9158 | 1.0000 |

The user-turn baseline concatenates earlier user messages and the follow-up. QLoRA gains 0.0660 overall, 0.0071 on PostgreSQL and 0.1248 on .NET over this baseline. The final follow-up is a verbatim match to a training follow-up in 104 of 120 test cases. The full histories are distinct. Add `--history-baselines` to the CPU replay command in the repository to reproduce both concatenation baselines.

The mean QLoRA change relative to base is +0.4145. Per query, 72 improve, 45 tie, and 3 drop.

- **Largest gain** (test-postgresql-time-019, 0.0000 → 1.0000). The first turn is “我在整理 PostgreSQL 2030 年 的版本年表。” and the follow-up is “这个范围内哪些版本有预计停止维护的记录？”. Base generates “请提供具体的软件名称、版本号、时间范围和所问的生命周期事件，以便我为你生成可检索的查询。” and QLoRA generates “PostgreSQL 2030 年 预计停止维护的版本”. One relevant passage is “PostgreSQL 18 预计停止维护，计划时间 2030-11-14（2030 年 11 月）。 官方支持结束，停止接收常规维护更新。”, and the adapted query's top result is 「PostgreSQL 18 预计停止维护，计划时间 2030-11-14（2030 年 11 月）。 官方支持结束，停止接收常规维护更新。」.
- **Largest drop** (test-postgresql-entity-007, 1.0000 → 0.0000). The first turn is “我正在核对 PostgreSQL 11 的版本公告。旁边还有 PostgreSQL 15，但它是另一张表。” and the follow-up is “这个版本官方什么时候停止支持？”. Base generates “PostgreSQL 11 的官方支持在 2023 年 1 月 31 日结束。” and QLoRA generates “PostgreSQL 11 停止维护的时间”. One relevant passage is “PostgreSQL 11 停止维护，日期 2023-11-09（2023 年 11 月）。 官方支持结束，停止接收常规维护更新。”, and the adapted query's top result is 「PostgreSQL 15 预计停止维护，计划时间 2027-11-11（2027 年 11 月）。 官方支持结束，停止接收常规维护更新。」.

The evaluation measures transfer to two held-out projects. Template-derived queries can share version facts, and the scores characterize this corpus and task.

## Dialogue-history baselines and additional diagnostics

Full history concatenates earlier user and assistant messages with the follow-up. User history concatenates earlier user messages with the follow-up. Both use BM25 directly. The 24 diagnostic dialogues were authored individually after the primary evaluation, with 12 per held-out project. They use the same frozen corpus and the step-120 adapter and decoding settings selected on development data.

| Set | Follow-up | Full history | User history | Base rewrite | QLoRA rewrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out test (120) | 0.0661 | 0.7578 | 0.8165 | 0.4680 | 0.8825 |
| Additional diagnostics (24) | 0.1383 | 0.3792 | 0.4830 | 0.3244 | 0.4925 |
| Entity changes and references (8) | 0.2500 | 0.2755 | 0.4618 | 0.5237 | 0.2500 |
| Event disambiguation (8) | 0.1272 | 0.5327 | 0.6577 | 0.2827 | 0.6250 |
| Time changes (8) | 0.0376 | 0.3293 | 0.3293 | 0.1666 | 0.6024 |

On the 120-case test, QLoRA gains 0.0660 over user-history concatenation, with 20 improved, 92 tied and 8 degraded cases. On the diagnostics it reaches 0.6024 on time changes and 0.2500 on entity changes and references. Corrected versions and references to earlier entities can still cause entity errors.

For example, the last turn in pg01 is “工单填错版本，是 PostgreSQL 14。帮我查它官方支持结束的那天。”. QLoRA generates “PostgreSQL 14 停止维护的时间”.

The diagnostic cases have SHA-256 `63eb4a93bf36f19147c8a7f6693cb86d031b59a78f77e7ea19527360d8641324`. Put the release's `data/` and `results/` directories in the current recipe folder, and use its `evaluate.py` to replay both comparisons on a CPU.

```bash
python evaluate.py score --split test --data-dir data \
  --predictions results/test/predictions.jsonl --history-baselines

python evaluate.py score --split test --data-dir data \
  --diagnostic-cases diagnostic-cases.jsonl \
  --predictions diagnostic-predictions.jsonl --history-baselines
```

For GPU replay, add `--diagnostic-cases diagnostic-cases.jsonl` to the earlier `predict --split test` command and use a fresh output directory.

## Ordered version references

The challenge contains 16 dialogue pairs. Both follow-ups in each pair share the same history and lifecycle event and point to different positions. Another 16 cases include explicit corrections, cross-project references, and terms that could be mistaken for an ordinal. The 48 cases were frozen before generation. Labels point to official version entries in the fixed corpus. The base and step-120 adapter used the original decoding setup on the same A40.

The optional `--version-order` flag uses the order of versions in the latest user list to interpret an explicit ordinal reference. It replaces the version text only when QLoRA emits one other version from that same list. It applies to clearly ordered lists of two or three versions from a single project and preserves the generated event and time constraints.

| nDCG@10 | Base rewrite | User history | QLoRA rewrite | QLoRA with ordinal correction |
| --- | ---: | ---: | ---: | ---: |
| Paired references (32) | 0.5340 | 0.4956 | 0.5617 | 0.6871 |
| False-trigger controls (16) | 0.5730 | 0.4700 | 0.6332 | 0.6332 |
| Held-out test (120) | 0.4680 | 0.8165 | 0.8825 | 0.8825 |

The target version was correct in 25/32 cases originally and 32/32 after correction. Both references were correct in 9/16 pairs originally and 16/16 after correction. The nDCG@10 gain was 0.1254, with a 95% bootstrap interval of [0.0317, 0.2277] across dialogue pairs. All 16 controls and 120 formal test queries were identical when rerun with the correction. The challenge is small and purpose-built. Longer conversations and real user traffic need dedicated evaluation. Two of the seven corrected queries still missed the relevant document in the top ten.

In `ord-pg-c-1`, the user lists PostgreSQL 9.6 and PostgreSQL 13, discusses 13, and then asks for the initial release date of the first entry. Correcting the version from 13 to 9.6 moves the relevant document from outside the top ten to rank one.

```bash
python evaluate_version_order.py --output version-order-results

python evaluate.py rewrite --model models/Ling-3.0-tiny \
  --adapter adapter --dialogue version-order-example.json --version-order
```

The first command replays the published predictions on a CPU with the release's `data/` and `results/` folders. The second runs the selected adapter and correction on a GPU.

## Public issue scenarios and version-aware ranking

The supplement covers 16 linked public issue and Q&A scenarios, with eight cases per project and nine cases containing at least four history messages. Each Chinese dialogue is reconstructed from the linked scenario. Its label refers to an official version record in the fixed corpus. The cases and ranking rule were frozen before inference. Scenarios include release dates, support dates, and the distinction between upstream support and a cloud vendor's extended support.

`retrieve_version.py` prioritizes documents for the exact project and version when the corrected query has a single version grounded in the user's messages. It uses the same full-corpus BM25 scores and keeps BM25 ordering within the prioritized results. Ambiguous, comparative, and ungrounded queries use the original order. The formal three-way comparison uses global BM25.

| nDCG@10 | Base rewrite | User history | QLoRA with ordinal correction | Plus version-aware ranking |
| --- | ---: | ---: | ---: | ---: |
| Held-out test (120) | 0.4680 | 0.8165 | 0.8825 | 0.9069 |
| Ordinal challenge (48) | 0.5470 | 0.4871 | 0.6691 | 0.7185 |
| Public issue scenarios (16) | 0.3021 | 0.3969 | 0.3258 | 0.7098 |

Four formal cases and three ordinal challenge cases improve with zero declines in both groups. The PostgreSQL 10 and .NET 6 end-of-support documents move from outside the top ten to rank one. In the public scenarios, 7 improve and 0 decline. Each case provides links to the original source and official record. The sample is a small reconstruction of publicly documented scenarios.

```bash
python evaluate_grounded_retrieval.py --cases public-scenarios.jsonl \
  --protocol public-scenarios-protocol.json --predictions public-scenarios-predictions.jsonl

python evaluate_grounded_retrieval.py --predictions results/test/predictions.jsonl

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python predict_public_scenarios.py --model models/Ling-3.0-tiny --adapter adapter \
  --selection results/selection.json --output public-scenarios-rerun
```

Run the first two commands on a CPU with the release's `data/` and `results/` folders. The third command reruns generation with one request per batch on the configured CUDA device. An NF4 A40 probe with a 461-token input measured an 11,160 MiB process peak (10.9 GiB) in nvidia-smi samples. PyTorch peaked at 7,298 MiB allocated and 10,836 MiB reserved with an 11 GiB allocator limit and expandable segments.

## Long context from public discussions

The 10 cases come from distinct public discussions, with 5 each for PostgreSQL and .NET. Each has 6–12 real preceding messages, paraphrased in Chinese in their source order, with individual links. One follow-up is paraphrased from its source. Its relevance label covers the supporting release-date record. The other 9 questions are editorial retrieval probes on real prefixes. The cases were frozen before decoding and their sources are distinct from the earlier 16 issue scenarios.

Each question is decoded with the full prefix and again with the last two history messages, using the released LoRA, the same 215 records, and fixed BM25. Full prompts take 235–405 tokens. All 20 windows fit within 512 tokens. The table reports nDCG@10.

| Input | Raw follow-up | User history | All history | Base rewrite | QLoRA rewrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full context | 0.0764 | 0.2276 | 0.2746 | 0.4951 | 0.2649 |
| Last two messages | – | – | – | 0.1262 | 0.1500 |

With full history, the paired QLoRA-minus-base mean is -0.2303, with 2 positive, 3 tied and 5 negative differences. The QLoRA full-minus-last-two mean is +0.1149. The scores for the single source follow-up are 1.0000 and 0.3155 for base and QLoRA. For the 9 editorial probes, the means are 0.4390 and 0.2593.

For `net-8-release`, the full-history rewrite ranks the record 1 and the last-two-message rewrite ranks it –. A dash denotes a miss at rank 10. [Source discussion](https://github.com/dotnet/core/issues/8904#issuecomment-1863357040)

For `postgresql-17-eol`, the full-history rewrite ranks the record – and the last-two-message rewrite ranks it 3. A dash denotes a miss at rank 10. [Source discussion](https://github.com/lareferencia/lareferencia-platform/issues/101#issuecomment-6523580747)

Extract `data/` from the CPU evaluation bundle beside this notebook. The second command scores the saved model outputs and writes per-case rankings.

    python evaluate_long_threads.py prepare --data-dir data --output long-input
    python evaluate_long_threads.py score --data-dir data \
      --predictions long-threads-predictions.jsonl --output long-replay

To regenerate the predictions, use the inputs produced by the first command. The measured GPU run processed two conversations at a time with the same base, LoRA and an 11 GiB PyTorch allocator cap. For a sharded rerun, combine predictions by case ID before scoring.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python predict_public_scenarios.py --model models/Ling-3.0-tiny --adapter adapter \
      --selection results/selection.json --data-dir data \
      --cases long-input/gpu-cases.jsonl --protocol long-input/gpu-protocol.json \
      --allocator-gib 11 --output long-gpu

### Optional long-context ranking

Keep the existing version rules. For a long dialogue, when both rewrites identify the same version and that version appears in the conversation, promote official records for that version in the BM25 list. Otherwise the application can rank the base rewrite. Dates shown by the retrieval command come from the candidate records. For the Netdisco example, both rewrites refer to PostgreSQL 10. The application ranks its official end-of-support record first. [Discussion](https://github.com/netdisco/netdisco/issues/1728#issuecomment-6515181835) · [Version policy](https://www.postgresql.org/support/versioning/)

The optional application nDCG@10 on these 10 diagnostic cases is 0.7631. The rule was written after inspecting this set, so the score measures the repair on those cases. The previous 16 shorter scenarios return their original ranked lists. To inspect a single dialogue, call `retrieve_long_context.py` with its base and LoRA rewrites.

The source follow-up count is one, and the overall mean is sensitive to the editorial probe selection.

## Paired phrasings from independent source discussions

Freeze six new public discussions, with three for PostgreSQL and three for .NET. Each has 8–12 real preceding messages. For each topic, two editorial Chinese phrasings express the same target version, event, and scope. The six topic-level pairs use sources disjoint from both earlier public diagnostics. Each message is linked to its original post.

Use the published long-context ranker, the released adapter, the same corpus, and fixed BM25. The ranker and its dependencies were hashed before decoding. The primary statistic averages the lower nDCG@10 of the two phrasings per topic. The 12 prompts use 332–446 tokens.

| Method | Mean pair minimum nDCG@10 | Mean per-question nDCG@10 | Both hit Top 10 |
| --- | ---: | ---: | ---: |
| Original follow-up | 0.0718 | 0.0718 | 1/6 |
| All history concatenation | 0.0000 | 0.0526 | 0/6 |
| Base rewrite | 0.0000 | 0.3048 | 0/6 |
| QLoRA rewrite | 0.0718 | 0.1455 | 1/6 |
| Published long-context ranking | 0.3927 | 0.6130 | 3/6 |

On the pair minimum, the application ranker yields 3 higher scores, 3 ties, and 0 lower scores compared with the full-history base rewrite. The mean paired difference is +0.3927.

For `postgresql-14-eol`, the two ranks are – and 9 with the base rewrite, and 1 and 1 with the application ranker. A dash indicates a miss at 10. [Discussion](https://github.com/docker-library/postgres/issues/1100)

Replay the supplied base and QLoRA predictions on CPU. The preparation command produces inputs and protocol for `predict_public_scenarios.py`. Scoring writes document IDs and per-phrasing scores.

    python evaluate_paraphrase_pairs.py prepare --data-dir data --output pair-input
    python evaluate_paraphrase_pairs.py score --data-dir data \
      --predictions paraphrase-pairs-predictions.jsonl --output pair-replay

The questions are editorial phrasings on real discussion prefixes. The six pairs probe transfer to independent sources with limited coverage of spontaneous follow-ups.

## AI use

Three AI reviewers independently wrote the 24 additional challenge cases. Codex helped find public issues, select excerpts, organize labels and implement time cutoffs.

Codex helped design the experiments, implement training and evaluation, debug logging and batched decoding, and build the offline demos and recipe. It helped construct the template dialogues, ordinal references, version swaps and editorial probes, and summarized public threads in order. These are not unedited user conversations. Model rewrites came from actual runs. Rankings and tables use recorded predictions and fixed relevance labels. Application ranking is reported separately from fine-tuning.

## Cross-project long-dialogue validation

The transfer benchmark uses six public discussions each from Go and Kubernetes. Both projects are outside the training data and the original test. Each thread has two version targets for the same lifecycle event and two edited Chinese follow-ups per target. Codex summarized the original messages and edited the follow-ups. Go end-of-life dates follow its published release policy, and Kubernetes dates come from its upstream release tables. All 48 questions use the locked decoding and the same supplementary 265-document BM25 index. The 32-step continuation uses Python and Node.js training data only.

| Method | Mean nDCG@10 | Mean of the lowest score per thread |
| --- | ---: | ---: |
| User-turn concatenation | 0.3270 | 0.1592 |
| Base rewrite | 0.3940 | 0.0526 |
| Submitted LoRA | 0.1747 | 0.0000 |
| 32-step continuation | 0.3389 | 0.0833 |

The candidate missed the adoption gate. The official comparison uses the development-selected v1 adapter.

The preregistered application baseline uses equally weighted reciprocal rank fusion of the top ten hits for the base rewrite and user turns. It scores 0.4847 per question and 0.1784 on the mean of the thread minima. Both phrasings hit the top ten for 13/24 version intents, compared with 8/24 for the base rewrite.

[Cases and sources](review-transfer/transfer-cases.jsonl) · [Outputs](review-transfer/predictions.jsonl) · [Decision](review-transfer/decision.json)

    PYTHONPATH=. python review-transfer/score_transfer.py --study review-transfer --predictions review-transfer/predictions.jsonl --output replay/transfer

### Repairing a retrieval error

In `go-x-tools-compile:1.25:1`, v1 names Go 1.25, but BM25 ranks `nodejs-10-lts` first. `evidence_search.py` lists documented versions mentioned by either speaker. It prioritizes event and single calendar-period cues in the question, then agreement with the rewritten version. Reciprocal ranks from user turns and the rewrite break ties. The first result becomes `go-1.25-release`. Dates come from records, not generated answers. Mentions are evidence for retrieval, not verified facts.

| Same 48 questions, retrospective | Mean nDCG@10 | Mean thread minimum | Threads with all four in top 10 |
| --- | ---: | ---: | ---: |
| Existing base and history fusion | 0.4847 | 0.1784 | 5/12 |
| Version, event and calendar cues alone | 0.6274 | **0.4129** | **9/12** |
| Same cues + base | 0.6736 | 0.4020 | 8/12 |
| Same cues + v1 | **0.6827** | 0.3693 | 8/12 |

This repair follows inspection of the failures. It does not replace the original comparison. The mean gain over cues alone has a 12-thread bootstrap interval of [−0.0242, 0.1392]. The model-free option has better worst-question coverage. Incorrect assistant mentions and ambiguous date ranges still require review.

    python evidence_search.py --output replay/public
    python evidence_search.py --dialogue example.json --corpus data/corpus.jsonl \
      --query "Python 3.9 停止维护的时间"
