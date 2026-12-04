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

Extract the evaluation bundle for CPU replay. For GPU inference or training, work in the directory containing this notebook and extract the data/, adapter/, and results/ directories here from their respective archives.

## CPU replay

The reproducibility bundle includes the fixed corpus and samples in `data/`, and the original predictions, top 10 document IDs and per-query scores in `results/`. Run from the extracted bundle with Python 3.10 or later.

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

Codex assisted with the experiment design, the data, training and evaluation scripts, the recipe, and debugging the logging and batched decoding. The dataset builder uses facts from official lifecycle tables. The metrics are computed from the frozen splits and relevance labels, and the results table is generated from the completed runs. Codex also helped author the ordinal reference challenge and implement the correction. Model runs and the fixed scoring script produced the reported metrics. Codex also helped reconstruct the linked issue scenarios in Chinese and implement the ranking and replay code. Codex also helped implement the offline evidence demo and verify its positive and ambiguous cases. Codex helped paraphrase the public messages, draft the editorial probes, and implement the scoring script. The published data include the links, label sources, and follow-up origin. Codex helped prepare equivalent phrasings and summaries of the independent threads. The data include their sources, relevance labels, and frozen protocol.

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
