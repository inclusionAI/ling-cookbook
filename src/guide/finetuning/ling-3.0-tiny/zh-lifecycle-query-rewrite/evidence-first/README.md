# Independent long-dialogue evaluation

We froze ten new public threads from PostgreSQL and .NET with seven to eleven relevant messages each. The Chinese histories summarize the public messages in order and the two Chinese follow-ups per thread are written for evaluation. Each row records links to its original messages and the official relevance document. In 18 of 20 questions, the target version appears only before the last three history messages.

The evidence ranker lists documented versions mentioned in the input and the turns where they appear. Ling scores the options in two orders. The ranker prioritizes the official document when it resolves one version and the follow-up specifies a supported event. Any explicit year or month must agree with the official document. Otherwise it uses the existing application ranking. This experiment reuses the published base and LoRA weights.

| nDCG@10 on the new threads | Raw + BM25 | Base, last three + BM25 | Base, full + BM25 | LoRA, last three + BM25 | LoRA, full + BM25 | Existing application | Evidence ranker |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean of 20 questions | 0.4542 | 0.4648 | 0.6547 | 0.4275 | 0.5018 | 0.7025 | 0.7724 |
| Mean of the lower score in each pair | 0.3436 | 0.3848 | 0.6062 | 0.3289 | 0.3605 | 0.6062 | 0.7062 |
| Threads with both results in the top 10 | 6/10 | 6/10 | 7/10 | 4/10 | 5/10 | 7/10 | 8/10 |

The main comparison gains on both readings of the .NET 2.2 IIS thread and regresses on one reading of the PostgreSQL 9.3 thread. The paired-minimum gain on the new set comes from the .NET thread. On two earlier independent cohorts the mean paired minimum moves from 0.3927 to 0.8333 on 12 questions and from 0.4802 to 0.7302 on 24 questions. On the official 120-question cohort, all application rankings match. The official fixed-BM25 LoRA result is 0.8825. [Decision and resource log](validation/decision.json)

A secondary analysis registered before reading the new predictions retained the first two existing results when it inserted alternative evidence documents. Its paired minimum was 0.7518 and both paraphrases hit the top ten for 9/10 threads. There were four question-level improvements and one regression against the existing application. The primary comparison follows the original adoption protocol. [Alternative metrics](alternatives/alternatives-metrics.json) · [Earlier cohort replays](validation/secondary-checks.json)

## Replay

Download and extract the evaluation or review bundle from [v1 assets](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1). Run from the parent recipe directory with Python 3.10 or later. Use the extracted bundle for the data path.

    PYTHONPATH=. python evidence-first/score_evidence.py --study evidence-first --data-dir /path/to/v1/data --predictions evidence-first/validation/predictions.jsonl --output /tmp/ling-evidence-replay

The two secondary CPU scorers accept the same arguments and write their own result files. The input hash, full and truncated rewrites, raw base-model choice probabilities and labeled document IDs are included.

To regenerate predictions on one CUDA GPU, use the training environment from the recipe and the pinned base-model snapshot. Extract the v1 review bundle for the release path. For the earlier groups, pass the parent recipe directory as the pairs path. Copy the parent recipe's event-contrast-cases.jsonl to event-external.jsonl in a separate directory, and copy event-contrast-predictions.jsonl into the same directory.

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=GPU-YOUR-UUID python evidence-first/run_evidence.py --study evidence-first --model /path/to/pinned-model --release /path/to/v1-review --prior-pairs . --prior-events /path/to/event-fixtures --output /tmp/ling-evidence-gpu

The CUDA allocator was capped at 11 GiB. The evaluation was run on one A40. Codex summarized the source comments, drafted the follow-ups, implemented the experiment and checked the replay. Source and label links are provided for review.
