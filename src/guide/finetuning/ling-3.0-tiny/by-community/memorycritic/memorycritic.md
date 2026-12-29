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

- Thanks to [@huoyiit](https://github.com/huoyiit) for providing this fine-tuning recipe.

Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# Long-Term Dialogue Memory Gain Critic (MemoryCritic): 4-bit QLoRA Fine-Tuning for Ling-3.0-tiny

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI"><img src="https://img.shields.io/badge/Hugging_Face-inclusionAI-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  </td>
  <td>
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" alt="ModelScope" /></a>
  </td>
</table>

<br><br>

+++

## 1. What This Task Does

On the read path of long-term agent memory systems (complementing the write-path updater in [`traceable-dialogue-memory`](../traceable-dialogue-memory/traceable-dialogue-memory.ipynb)), vector search and cross-encoder rerankers score each retrieved memory independently against the user query. As a result, Top-K candidates routinely include repeated paraphrases of the exact same fact alongside distractors mentioning the same person in an unrelated event.

With thinking disabled (`enable_thinking=False`), this recipe fine-tunes [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) via 4-bit NF4 QLoRA into a set-conditioned post-retrieval memory filter (`MemoryCritic`):

- Given `query`, the currently accepted `selected_memories` list (0–2 items), and one `candidate_memory`, the model decides whether the candidate contributes at least one uncovered answer-relevant fact and emits strictly `{"decision":"ADD"}` or `{"decision":"SKIP"}` (~7 generated tokens).
- For an identical `(query, candidate_memory)` pair, the model predicts `ADD` when `selected_memories` lacks that fact and flips to `SKIP` once `selected_memories` already covers it.
- On 391 conversation-disjoint LoCoMo test decisions, accuracy and Macro-F1 improve from 41.94% / 31.28% on the base model (and 67.01% / 60.57% for a MiniLM cross-encoder reranker) to 85.42% / 84.57%, lifting paired context-flip consistency (`flip`) from 0.00% to 50.00%. On an independent 60-case cloud verification (30 held-out LoCoMo items + 30 bilingual Chinese/English synthetic items), Macro-F1 rises from 33.5% to 84.3%, and the English-trained adapter reaches 86.7% zero-shot accuracy on bilingual CN/EN synthetic cases (vs 46.7% base).

![Ling-3.0-tiny MemoryCritic Set-Conditioned Memory Filtering Evaluation](../../../../../resources/assets/memorycritic/evaluation-before-after.png)

+++

## 2. Important Notes

- `MemoryCritic` filters only the working context assembled for the current turn. Predicting `SKIP` omits a redundant or off-target item from the current prompt without deleting or mutating any record in the underlying memory store.
- When a single multi-clause candidate mixes an already-covered fact with a small new detail (`partial_overlap`), the fine-tuned filter errs on the side of deduplication: recall on that rare slice is 20.0% (1/5) on the LoCoMo test split and ~50.0% on our held-out cloud slice (87.5% on clean bilingual complementary items). Splitting compound summaries into atomic single-fact entries at write time mitigates this tradeoff.
- The benchmark splits derive from [LoCoMo](https://github.com/snap-research/locomo) (CC BY-NC 4.0 research-only upstream license). Only MIT-licensed code and aggregate metrics reside in this repository; `fetch_data.py` downloads the dataset on demand for research reproduction. Commercial deployments should train on proprietary or permissively licensed dialogue logs.

+++

## 3. Model and Fine-Tuning Framework

`Ling-3.0-tiny` (7.9B total parameters, 1.3B active per token) combines 18 KDA linear-attention layers, 6 MLA latent-attention layers, and 23 MoE layers. Using `Transformers + PEFT + bitsandbytes` (hyperparameters in [`config/train.json`](config/train.json)):

- Attaches `r=8, lora_alpha=16, lora_dropout=0.05` LoRA adapters strictly to `q_proj`, `k_proj`, `v_proj`, and `o_proj` across the 18 KDA layers (72 modules, 2,064,384 trainable parameters, 7.89 MiB safetensors), leaving all 6 MLA layers and 128 routed MoE experts frozen.
- Enforces `attn_implementation="eager"` on load, supervises only the assistant JSON completion tokens with `chunk_kda` during training, and switches all 18 KDA modules to `fused_recurrent` mode at inference (`max_new_tokens=24`, ~0.5 s/item on T4).
- Splits 1,612 decisions strictly by conversation ID (train conversations 26/30/41: 982; validation conversation 44: 239; test conversations 48/50: 391) with zero overlap in questions, speakers, or memory passages.

Public release assets:

| Asset | Link and Notes |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| QLoRA Adapter & Eval Bundle (7.89 MiB) | [Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA (Hugging Face)](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA) |
| Conversation-Disjoint Dataset Splits | [Huoyiit/MemoryCritic-LoCoMo-v1 (Hugging Face Datasets)](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1) |
| Training Config & Offline Auditor | [`config/train.json`](config/train.json), [`audit_results.py`](audit_results.py) |

+++

## 4. Hardware and Software Requirements

| Item | Author Reference Configuration |
| :--- | :--- |
| Training GPUs | Free Kaggle 2x NVIDIA Tesla T4 (15 GB x 2, PyTorch DDP, micro-batch 8/GPU, effective batch 16, FP16 compute) |
| Single-GPU Option | Single 15 GB Colab T4 via `train_qlora.py` (micro-batch 4, grad accumulation 4, ~8.2 GB peak VRAM); >= 8 GB VRAM for inference |
| Runtime | ~51.5 min for 3 epochs (186 steps) on 2x T4; ~30 s for 60 inference decisions on a single T4 (~0.5 s/decision) |
| Software Stack | Python 3.10+, PyTorch 2.4+, `transformers==4.57.6`, `peft==0.18.1`, `bitsandbytes>=0.45.0`, `flash-linear-attention==0.4.2` (see [`requirements.txt`](requirements.txt)) |

+++

## 5. Task Analysis

### Set-Conditioned Context-Flip Walkthrough

Suppose the user asks *"What kinds of cars does Dave like most?"* and the candidate memory states *"Dave attended a weekend auto show and talked about his passion for classic cars and automotive engineering."*

When `selected_memories` covers only modified street cars (test line 179):

```json
{
  "query": "What kinds of cars does Dave like most?",
  "selected_memories": [
    {"time": "2023-05-12", "text": "Dave enjoys working on modified street cars in his garage."}
  ],
  "candidate_memory": {
    "time": "2023-06-04",
    "text": "Dave attended a weekend auto show and talked about his passion for classic cars and automotive engineering."
  }
}
```

Because `classic cars` adds a missing answer facet, the fine-tuned model outputs:

```json
{"decision":"ADD"}
```

When `selected_memories` already mentions Dave's interest in classic cars (test line 227, with the exact same `query` and `candidate_memory`), the unadapted base model still predicts `{"decision":"ADD"}` (mis-adding 226 of 231 `SKIP` cases across the test split), whereas `MemoryCritic` detects zero marginal fact gain and flips to:

```json
{"decision":"SKIP"}
```

### Directory Structure

```text
memorycritic/
├── memorycritic.ipynb             # English compiled notebook
├── memorycritic-zh.ipynb          # Chinese compiled notebook
├── requirements.txt               # Python package dependencies
├── fetch_data.py                  # SHA-256-verified dataset & published adapter downloader
├── train_qlora.py                 # Single-GPU 4-bit NF4 QLoRA trainer & paired flip demo CLI
├── audit_results.py               # Zero-GPU stdlib verifier for all training & benchmark tables
├── retrieve.py                    # Top-10 MiniLM memory retrieval over LoCoMo conversations
├── build_critic.py                # Fact-coverage marginal-gain label & flip-pair builder
├── verify_critic.py               # Conversation-disjoint & pair consistency integrity checker
├── build_evaluation.py            # Standalone evaluation bundle packager
├── config/
│   ├── train.json                 # Exact 3-epoch QLoRA & DDP training configuration
│   └── adapter_config.json        # Published PEFT r=8 KDA attention adapter specification
├── critic/
│   └── facts.tsv                  # Question-level atomic answer fact index map
└── results/
    ├── metrics.json               # Full 391-case test metrics across 5 baseline & ablation methods
    ├── validation_metrics.json    # Per-epoch validation Macro-F1 and pair accuracy
    ├── training_log.json          # 186-step token-weighted training loss log
    ├── predictions.csv            # Per-example predictions for Cosine, Reranker, Base, No-Mem & Critic
    └── pairs.csv                  # 139 controlled flip and stable evaluation pairs
```

+++

## 6. Step-by-Step Guide

Run all commands below from `guide/finetuning/ling-3.0-tiny/by-community/memorycritic/`.

### Step 1: Recompute and Audit All Benchmark Tables on CPU

With zero external packages or GPU needed, run `audit_results.py` to recompute the 186-step training curve, all 5 baseline/ablation scores across 391 test items, and all 139 controlled `flip` and `stable` pairs:

```{code-cell} ipython3
%%bash
# Deterministically recompute and cross-check all 391-case metrics and 139 controlled pairs on CPU
python3 audit_results.py
```

### Step 2: Fetch SHA-256-Verified Splits and Published QLoRA Adapter

On an internet-connected machine, run `fetch_data.py` to download and verify `train.jsonl` (982), `validation.jsonl` (239), `test.jsonl` (391), and the published 7.89 MiB adapter:

```{code-cell} ipython3
%%bash
# Fetch SHA-256-verified dataset splits and the published 7.89 MiB QLoRA adapter
# python3 fetch_data.py
```

### Step 3: Run Live Context-Flip Demo or Single-GPU 4-bit QLoRA Training

Use `train_qlora.py --mode demo` to test the paired context-flip examples (lines 179 and 227) on GPU, or `--mode train` to train a fresh 3-epoch adapter:

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU machine: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Run live GPU inference on the paired Dave classic-car flip examples (lines 179 & 227)
# python3 train_qlora.py --mode demo --adapter ./published_adapter --test-file data/critic/test.jsonl

# Or launch 3-epoch 4-bit NF4 QLoRA training on a single 15GB+ GPU
# python3 train_qlora.py --mode train --batch-size 4 --epochs 3
```

+++

## 7. Typical Results

### Independent 60-Case Cloud Verification (30 Held-Out LoCoMo + 30 Bilingual CN/EN Synthetic)

| Metric | Base `Ling-3.0-tiny` (4-bit NF4) | Fine-Tuned (`MemoryCritic QLoRA`) | Delta |
| :--- | :---: | :---: | :---: |
| Overall 60-Case `ADD` / `SKIP` Macro-F1 | 33.5% | 84.3% | +50.8 pp |
| Redundant & Distractor Filtering `SKIP` F1 (60 cases) | 8.0% | 84.8% | +76.8 pp |
| Held-Out LoCoMo Conversation-Disjoint Macro-F1 (30 cases) | 31.8% | 81.9% | +50.1 pp |
| Bilingual CN/EN Synthetic Accuracy (30 cases, zero-shot Chinese) | 46.7% | 86.7% | +40.0 pp |
| Bilingual Synthetic Complementary Fact Recall (`partial_overlap`) | 100.0% (indiscriminate `ADD`) | 87.5% | Selective filtering learned |

### Author 391-Case LoCoMo Test Benchmark and Context-Masking Ablation

`Without-Memory Ablation` runs the exact same fine-tuned QLoRA adapter with `selected_memories` masked to `[]`, isolating the contribution of set-conditioned conditioning:

| Method (391 decisions: 160 `ADD` / 231 `SKIP`) | Accuracy | Macro-F1 | `ADD` F1 | `SKIP` F1 | 36 Context-Flip Pairs (`flip`) | 103 Noise-Stable Pairs (`stable`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cosine Similarity Threshold (`all-MiniLM-L6-v2`) | 56.52% | 51.21% | 35.11% | 67.31% | 0.00% (0/36) | 49.51% (51/103) |
| Cross-Encoder Threshold (`ms-marco-MiniLM`) | 67.01% | 60.57% | 44.64% | 76.50% | 0.00% (0/36) | 61.17% (63/103) |
| Base `Ling-3.0-tiny` (4-bit NF4) | 41.94% | 31.28% | 58.35% | 4.22% | 0.00% (0/36) | 50.49% (52/103) |
| Fine-Tuned Without-Memory Ablation (`selected=[]`) | 81.59% | 80.92% | 77.36% | 84.48% | 0.00% (0/36) | 85.44% (88/103) |
| Fine-Tuned `MemoryCritic` (Full Set-Conditioned QLoRA) | 85.42% | 84.57% | 80.94% | 88.20% | 50.00% (18/36) | 82.52% (85/103) |

+++

## 8. Troubleshooting and Further Exploration

### Single-GPU Training and Low-Latency Production Serving

1. Reproducing Training on a Single 15 GB Colab T4 or 12 GB Consumer GPU
   - Run `python3 train_qlora.py --mode train --batch-size 4 --epochs 3` (using 4-step gradient accumulation to match effective batch size 16 at ~8.2 GB peak VRAM).
2. Single-Forward Logit Scoring for High-Throughput Retrieval Pipelines
   - Because the decision space is strictly binary (`ADD` vs `SKIP`), production servers can eliminate autoregressive token decoding altogether by reading single-step token logits (see [`mulms-measurement-linking`](../mulms-measurement-linking/mulms-measurement-linking.ipynb)) while caching the shared `(system, query)` KV prefix across Top-K candidates.

### Common Troubleshooting

- Slow per-item generation (>3 s/item): Switch all 18 `BailingMoeV3KimiDeltaAttention` modules to `layer.mode = "fused_recurrent"` before inference and keep `use_cache=True`.
- Corrupted outputs or degenerate training loss: Confirm `attn_implementation="eager"` on model load and `enable_thinking=False` in `apply_chat_template`.
