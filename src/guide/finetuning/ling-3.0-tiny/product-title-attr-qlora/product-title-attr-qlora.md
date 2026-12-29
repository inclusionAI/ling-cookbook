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

- Thanks to [@startover666](https://github.com/startover666) for contributing this fine-tuning recipe.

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

# Chinese Product Title → Attribute JSON Extraction: QLoRA Fine-Tuning Ling-3.0-tiny on Kaggle T4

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
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square" alt="ModelScope" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/AReno"><img src="https://img.shields.io/badge/GitHub-AReno-181717?style=flat-square&logo=github" alt="AReno" /></a>
  </td>
</table>

<br><br>

+++

## 1. What This Recipe Does

E-commerce product titles pack brand, model, color, and specification attributes together with marketing words and inconsistent separators, such as `16+512G`, `250mlx12盒`, or `1.5P`. This recipe fine-tunes `Ling-3.0-tiny` into a compact product-title attribute extractor: given a Chinese product title, it outputs a strict JSON object with a fixed schema that programs can parse directly.

- Fixed top-level fields: `category`, `brand`, `model`, `color`, and `specs`;
- Covers 10 common categories: 手机, 笔记本电脑, 耳机, 运动鞋, 羽绒服, 口红, 面霜, 牛奶, 坚果, 空调;
- Each category has a fixed set of 4–5 `specs` keys. Fields not mentioned in the title must be `null` — no guessing and no hallucination;
- Supervision emphasizes normalized extraction: capacities are normalized to `GB`, screen sizes to `英寸`, shoe sizes to numeric strings, colors to canonical Chinese color names, model names to consistent spacing/casing, milk and nut specifications to a canonical format, air-conditioner power to `匹`, and so on.

| Category | Fixed `specs` keys |
| :--- | :--- |
| 手机 | 存储容量, 运行内存, 网络, 屏幕尺寸 |
| 笔记本电脑 | 处理器, 内存, 存储, 屏幕尺寸, 显卡 |
| 耳机 | 佩戴方式, 蓝牙版本, 续航, 降噪, 防水等级 |
| 运动鞋 | 鞋码, 鞋面材质, 中底科技, 适用场景 |
| 羽绒服 | 尺码, 填充物, 含绒量, 充绒量, 适用季节 |
| 口红 | 色号, 质地, 净含量, 妆效 |
| 面霜 | 净含量, 适用肤质, 功效, 质地, 核心成分 |
| 牛奶 | 规格, 类型, 保质期, 产地 |
| 坚果 | 规格, 类型, 口味, 保质期 |
| 空调 | 匹数, 能效等级, 类型, 适用面积 |

The recipe applies 4-bit NF4 QLoRA to [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.9B total parameters, 1.3B activated per token) and compares the base model with the adapted model on a 400-sample test set whose product entities are disjoint from training and validation.

+++

## 2. Important Notes

- This recipe uses synthetically generated Chinese product titles. It is well suited for learning the end-to-end workflow of data construction → QLoRA fine-tuning → automated evaluation. Because the synthetic titles have limited templates, brands, and specification combinations, you should add real annotated e-commerce titles before evaluating transfer to production data.
- The fine-tuned model can still occasionally produce wrong fields or extra text. In production, validate outputs on the host side with JSON Schema checks, field whitelists, and business rules instead of trusting the model output blindly.
- Attributes absent from the title must be `null`. If your business needs to fill attributes from images or product detail pages, design a separate multimodal or retrieval pipeline; this recipe does not cover that.

+++

## 3. Model and Framework Overview

| Item | Details |
| :--- | :--- |
| Base model | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) |
| Fine-tuning and quantization stack | `transformers` (`>=4.46.0,<5.0.0`) + `peft` + `bitsandbytes` (4-bit NF4) + `flash-linear-attention` |
| LoRA configuration | `r=8, lora_alpha=16, lora_dropout=0.05` on `q_proj, k_proj, v_proj, o_proj` |
| Compute precision | T4 (SM75) automatically uses `float16`; SM80+ GPUs (L4 / A100 / RTX 40 series) automatically use `bfloat16` |
| Dataset and measured report | [`data/`](data/) (2000 train / 250 val / 400 test, balanced across 10 categories, entity-disjoint) and [`results/eval_results.json`](results/eval_results.json) |

+++

## 4. Hardware Requirements

This recipe is designed for readers without a local high-VRAM GPU and recommends the free Kaggle GPU (T4 x2). The training script defaults to `CUDA_VISIBLE_DEVICES=0`, using only one T4 (about 16GB VRAM), which avoids the extra complexity of sharding one process across two GPUs. Because the full sequence (prompt + JSON target) measures up to about 830 tokens in this task, the T4 default is `--batch-size 2 --grad-accum 8` to stay within its memory budget. On a single 24GB card such as an L4 or RTX 4090, use `--batch-size 4 --grad-accum 4`.

| Item | Configuration and notes |
| :--- | :--- |
| Cloud GPU | Kaggle Notebook: Settings → Accelerator → `GPU T4 x2`, with Internet enabled |
| Peak VRAM and training time | See the measured Kaggle T4 record in Section 7 |
| Local / other GPU | Single NVIDIA GPU with ≥ 16GB VRAM; run `python train/train_qlora.py` |
| Dependency install | `pip install -r requirements.txt`; if `transformers` is upgraded, restart the kernel before loading the model |

Before running the steps, enter the recipe directory from a terminal:

```bash
cd guide/finetuning/ling-3.0-tiny/product-title-attr-qlora
```

+++

## 5. Task Analysis

### 5.1 Input and Output Format

Training, evaluation, and inference share the same system prompt (defined as `SYSTEM_PROMPT` in [`data/build_dataset.py`](data/build_dataset.py)). Given the title `【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机`, after rendering the native `<role>` chat template with thinking disabled, the model should produce compact JSON followed by the native end token `<|role_end|>`, for example:

```text
{"category":"手机","brand":"小米","model":"Redmi K80","color":"白色","specs":{"存储容量":"512GB","运行内存":"16GB","网络":"5G","屏幕尺寸":null}}<|role_end|>
```

Each JSONL sample in `data/` has four fields:

```json
{"id":"train_00000","category":"手机","title":"...","output":{"category":"手机","brand":"小米","model":"Redmi K80","color":"白色","specs":{"存储容量":"512GB","运行内存":"16GB","网络":"5G","屏幕尺寸":null}}}
```

- `title`: the product title fed to the model;
- `output`: the gold label object; the training script serializes it to a compact JSON string as the supervised target;
- `id` / `category`: sample identifier and category label for per-category metrics.

### 5.2 Normalization Rules

| Raw title form | Normalized output |
| :--- | :--- |
| `16+512G` / `16G+512G` / `16GB+512GB` | 运行内存 `16GB`, 存储容量 `512GB` |
| `1T` / `1TB` / `2T` | storage `1TB` / `2TB` |
| `6.67寸` / `6.7寸` | 屏幕尺寸 `6.67英寸` / `6.7英寸` |
| `42码` / `EU42` | 鞋码 `"42"` |
| `白` / `象牙白` / `米白` | color `白色` / `米色` |
| `rtx4060` / `RedmiK80` | model `RTX 4060` / `Redmi K80` |
| `250mlx12盒` / `12盒*250ml` / `250ml*12` | 规格 `250ml*12盒` |
| `1.5P` / `1.5p` | 匹数 `1.5匹` |
| `新一级能效` / `一级能效` | 能效等级 `新一级` / `一级` |
| `30h` | 续航 `30小时` |
| `BT5.3` | 蓝牙版本 `蓝牙5.3` |
| `ipx4` | 防水等级 `IPX4` |
| `500克` / `1千克` | 规格 `500g` / `1kg` |

### 5.3 Dataset Construction and Leakage Prevention

[`data/build_dataset.py`](data/build_dataset.py) uses only the Python standard library and a fixed random seed, so it is fully reproducible:

1. For each of the 10 categories, sample product entities (category + brand + model + color + specs). Sort entities by the SHA1 hash of their canonical JSON and split them into train / validation / test groups; the three entity sets are strictly disjoint.
2. The training set has 200 samples per category (from 140 entities; some entities appear twice under different title templates/noise), validation has 25 per category (20 entities), and test has 40 per category (40 entities).
3. Titles randomly mix in marketing words, separators (space / `/` / `|`), `【】` prefixes, and synonym variants, and drop some attributes with some probability so that `null` outputs are well supervised.
4. After generation, the script validates sample counts, per-category balance, and zero entity overlap across splits, and writes statistics to `data/dataset_stats.json`.

Current dataset sizes:

| Split | Samples | Entities | Samples per category |
| :--- | ---: | ---: | ---: |
| Train `train.jsonl` | 2000 | 1400 | 200 |
| Validation `val.jsonl` | 250 | 200 | 25 |
| Test `test.jsonl` | 400 | 400 | 40 |

### 5.4 Directory Layout

```text
product-title-attr-qlora/
├── requirements.txt                 # Python dependencies
├── product-title-attr-qlora-zh.md   # Chinese recipe source (compiled by scripts/compile_notebooks.py)
├── product-title-attr-qlora.md      # English recipe source
├── data/
│   ├── build_dataset.py             # Synthetic data generator (10 categories, normalization, entity-disjoint split)
│   ├── train.jsonl                  # 2000 training samples
│   ├── val.jsonl                    # 250 validation samples
│   ├── test.jsonl                   # 400 held-out test samples
│   └── dataset_stats.json           # Dataset statistics and leakage checks
├── train/
│   └── train_qlora.py               # 4-bit NF4 QLoRA training (prompt loss mask, adapter saving)
├── eval/
│   └── evaluate_attr.py             # Unified base-vs-adapter evaluation (metrics, predictions, error samples)
├── infer.py                         # Single-title / demo inference script
└── results/
    └── eval_results.json            # Evaluation report from the real Kaggle T4 run
```

+++

## 6. Step-by-Step Guide

All commands below assume the current directory is `guide/finetuning/ling-3.0-tiny/product-title-attr-qlora`. In a Kaggle Notebook, copy or clone this directory into `/kaggle/working` as described in Section 6.6 and then run the same commands.

### Step 1: Install Dependencies

```{code-cell} ipython3
%%bash
pip install -r requirements.txt
```

The hybrid linear-attention layers of `Ling-3.0-tiny` require `flash-linear-attention` and `transformers<5.0.0`. If `transformers` changes version during installation on Kaggle, choose `Run → Restart & clear cell outputs` and rerun the subsequent cells.

+++

### Step 2: Build the Datasets

```{code-cell} ipython3
%%bash
python data/build_dataset.py
```

This writes `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl`, and `data/dataset_stats.json` and prints the split sizes and entity-overlap check:

```text
{"train": 2000, "val": 250, "test": 400} total= 2650 overlap= {'train_val': 0, 'train_test': 0, 'val_test': 0}
```

The same generated files are already committed to the repository, so you can also use `data/*.jsonl` directly without rebuilding.

+++

### Step 3: QLoRA Fine-Tuning

Supervised fine-tuning (SFT) shows the model pairs of "input prompt → gold JSON response" so it learns the field schema, normalization rules, and `null` semantics. QLoRA (Quantized Low-Rank Adaptation) extends SFT by quantizing the 7.9B base model's weights to a frozen 4-bit representation and training only a tiny set of low-rank matrices attached to attention projections, making fine-tuning feasible on a single 16GB T4.

Training applies a prompt loss mask: label ids for the system prompt, user title, and the assistant-generation marker before `<|role_end|>` are set to `-100`, so only the gold JSON and `<|role_end|>` contribute to cross-entropy loss. This prevents the model from spending capacity on copying the prompt.

```{code-cell} ipython3
%%bash
python train/train_qlora.py
```

Default hyperparameters are listed below. The LoRA adapter and `train_summary.json` are saved to `runs/ling/adapter`:

| Hyperparameter | Default |
| :--- | :--- |
| Quantization | 4-bit NF4 with `bnb_4bit_use_double_quant=True`; `float16` compute on T4, `bfloat16` on SM80+ |
| LoRA rank / alpha | `r=8`, `lora_alpha=16`, `lora_dropout=0.05` (`q_proj, k_proj, v_proj, o_proj`) |
| Batch size | `per_device_train_batch_size=2`, `gradient_accumulation_steps=8` (effective batch 16) |
| Epochs and steps | 3 epochs; 2000 training samples with effective batch 16 → 375 optimizer steps |
| Learning rate and schedule | `2e-4`, cosine, 10 warmup steps |
| Max sequence length | `896` (measured full sequences are 750–830 tokens, so gold JSON targets are never truncated) |
| Optimizer | `paged_adamw_8bit` |

The trainer logs `loss`, `grad_norm`, `learning_rate`, and `epoch` every 10 steps:

- `loss` — cross-entropy between predicted tokens and gold JSON tokens; it should trend downward during training;
- `grad_norm` — gradient norm at the current step, useful for checking training stability;
- `learning_rate` — warms up to the peak `2e-4` and then decays to 0 on a cosine schedule;
- `epoch` — fraction of passes over the training set; `3.0` means all 3 epochs are finished.

> On a 24GB single card (L4 / RTX 4090), run `python train/train_qlora.py --batch-size 4 --grad-accum 4` to keep the effective batch size unchanged while training faster.

+++

### Step 4: Base vs. Fine-Tuned Evaluation

[`eval/evaluate_attr.py`](eval/evaluate_attr.py) loads the LoRA adapter on top of the same 4-bit quantized base model, evaluates the fine-tuned model first, and then evaluates the base model inside `with model.disable_adapter():` so prompts, quantization, batching, and greedy decoding are identical.

```{code-cell} ipython3
%%bash
python eval/evaluate_attr.py --out results/eval_results.json
```

On the 400 held-out test samples, the script computes the following metrics and writes aggregate metrics, per-sample predictions, per-category metrics, and a small set of error samples:

| Metric | Meaning |
| :--- | :--- |
| `json_valid_rate` | Fraction of outputs that parse with `json.loads` after stripping optional Markdown fences |
| `schema_valid_rate` | Fraction whose top-level keys, category value, and fixed `specs` key set all match the schema |
| `record_exact_match` | Fraction of samples that are schema-valid and match gold on every flattened field |
| `field_micro_f1` | Micro P/R/F1 over flattened top-level + `specs` fields: non-null gold values count toward TP/FN (plus FP if prediction is non-null and wrong), and non-null predictions where gold is null count as FP |
| `field_macro_f1` | Per-sample F1 computed with the same rule and averaged over all samples |
| `per_category` | Per-category `record_exact_match`, `field_micro_f1`, etc. for the 10 categories |

> Running 400 samples × 2 models takes a while on a T4. For a quick smoke test, run with `--limit 20`, then rerun without `--limit` for the full evaluation.

+++

### Step 5: Inference Demo (Download the Pretrained Adapter Directly)

The trained LoRA adapter, tokenizer, training summary, and data copies are hosted in the public GitHub repository [startover666/ling-3.0-tiny-product-title-attr-qlora-adapter](https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter). To skip the ~8-hour training run, clone it into `adapter/` (every file is < 13 MB, so plain `git clone` works without Git LFS) and run inference:

```{code-cell} ipython3
%%bash
git clone --depth 1 https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git adapter
python infer.py --adapter adapter --title "【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机"
```

If you trained locally with Step 3 into the default `runs/ling/adapter`, running `python infer.py` directly uses that directory (`--adapter` defaults to `runs/ling/adapter`). Omitting `--title` runs 5 demo titles across categories. Add `--base` to run only the unmodified base model for comparison:

```{code-cell} ipython3
%%bash
python infer.py --adapter adapter --base --title "伊利 全脂纯牛奶 250mlx12盒 整箱装 早餐奶 日期新鲜 新西兰奶源"
```

Actual outputs from running `infer.py` on Kaggle T4:

```text
Mode: QLoRA | compute_dtype=torch.float16
Title: 【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机
JSON: {"category": "手机", "brand": "小米", "model": "Redmi K80", "color": "白色", "specs": {"存储容量": "512GB", "运行内存": "16GB", "网络": "5G", "屏幕尺寸": null}}

Title: 索尼 WH-1000XM5 头戴式 蓝牙5.3 ANC主动降噪 续航30h IPX4 黑色
JSON: {"category": "耳机", "brand": "索尼", "model": "WH-1000XM5", "color": "黑色", "specs": {"佩戴方式": "头戴式", "蓝牙版本": "蓝牙5.3", "续航": "30小时", "降噪": "主动降噪", "防水等级": "IPX4"}}
```

+++

### Step 6: Full Reproduction on Kaggle T4 x2

1. Open Kaggle and create a Notebook. In `Settings`, set Accelerator to `GPU T4 x2` and enable `Internet`.
2. Put the recipe code into a writable working directory. If the recipe is already on `main`, clone it directly; otherwise upload a zip of the local directory via `Add Input → Upload` as a Kaggle Dataset and copy it into `/kaggle/working`.
3. Run the full pipeline in one cell (for a mounted Kaggle Dataset, adjust `RECIPE_DIR` to the path shown in the Input panel and copy it to a writable directory first):

```{code-cell} ipython3
%%bash
# Option A: once the recipe is in the repository, clone into a writable directory
git clone --depth 1 https://github.com/inclusionAI/ling-cookbook.git /kaggle/working/ling-cookbook
cd /kaggle/working/ling-cookbook/guide/finetuning/ling-3.0-tiny/product-title-attr-qlora
# Option B (before merge): upload this directory as a Kaggle Dataset and mount it
# Depending on Kaggle setup, datasets mount at /kaggle/input/datasets/<user>/<dataset-slug> or /kaggle/input/<dataset-slug>; check the Input panel
# mkdir -p /kaggle/working/recipe && cp -r /kaggle/input/datasets/<user>/<dataset-slug>/. /kaggle/working/recipe/ && cd /kaggle/working/recipe
pip install -q -r requirements.txt
python data/build_dataset.py
python train/train_qlora.py --output-dir runs/ling/adapter
python eval/evaluate_attr.py --out results/eval_results.json
python infer.py
```

On Kaggle, prefer separate cells for "install dependencies", "train", "evaluate", and "infer" so that training and evaluation can be rerun independently. After training, `adapter_model.safetensors`, `adapter_config.json`, and tokenizer files under `runs/ling/adapter` form the shareable LoRA adapter; `results/eval_results.json` is the evaluation report; `runs/ling/adapter/train_summary.json` records steps, peak VRAM, and elapsed time.

+++

## 7. Results

### Real Kaggle T4 results (2026-12-26)

- Public repository with adapter weights, data, and training summary: <https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter>
- Training summary `train_summary.json`: <https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter/blob/main/train_summary.json>
- Full 400-sample evaluation report: [`results/eval_results.json`](results/eval_results.json) in this repository (also mirrored at <https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter/blob/main/results/eval_results.json>)
- Training and evaluation environment: Kaggle Notebook `NvidiaTeslaT4` (`float16`); both training and full 400-sample test runs completed for real

| Model | JSON valid | Schema valid | Record exact | Field micro F1 | Field macro F1 |
|---|---:|---:|---:|---:|---:|
| Ling-3.0-tiny base (no adapter) | 100.00% | 82.75% | 4.75% | 0.6570 | 0.6533 |
| Ling-3.0-tiny + QLoRA adapter | 100.00% | 100.00% | 91.25% | 0.9885 | 0.9882 |

**Reproduce the evaluation without retraining** (after downloading the public adapter, on a GPU machine with dependencies installed):

```bash
git clone --depth 1 https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git adapter
python eval/evaluate_attr.py --adapter adapter --out results/eval_results.json
python infer.py --adapter adapter
```

**Training config (actual run)**: `inclusionAI/Ling-3.0-tiny`, NF4 4-bit QLoRA (`r=8, alpha=16, dropout=0.05`, `q_proj/k_proj/v_proj/o_proj`), 2000 train / 250 val, 3 epochs, `batch_size=2`, `grad_accum=8` (effective batch 16), `lr=2e-4`, `max_length=896`, `fp16` (Tesla T4).

**Training summary** (`train_summary.json`): `train_loss=0.03340`, `eval_loss=0.002596` (epoch 3), `train_runtime=29967.6s` (~8.32h), `global_step=375`, `trainable_params=2,064,384 / 4,192,735,776`, `peak_vram_allocated_gb=12.54`, `peak_vram_reserved_gb=13.22`.

**Evaluation summary** (`results/eval_results.json`, 400 samples, base + LoRA, one run each): the base model is `100%` JSON-valid but only `82.75%` schema-valid and `4.75%` record-exact; after QLoRA it reaches `100%` schema-valid, `91.25%` record-exact, and `0.9885` field micro F1. The gains mainly come from enforcing JSON output, fixed `specs` keys, brand/model/unit normalization, and filling missing fields with `null`.

+++

## 8. AI Usage Policy

- **Where AI helped**: This recipe was developed with an AI coding assistant for surveying repository conventions (`src/` Markdown sources compiled one-way by `scripts/compile_notebooks.py`), designing the 10-category attribute schema and normalization rules, writing the synthetic data builder, implementing the QLoRA training/evaluation scripts, adding a pure-Python metric self-test, and organizing the Kaggle T4 workflow. The AI also helped review technical details from the reference recipe such as 4-bit quantization, prompt loss masking, and the `disable_adapter()` before/after comparison.
- **Human decisions and oversight**: The scenario, QLoRA plan, data scale (2000/250/400), cloud platform choice, and final decision to submit a PR were made by the human. Real training and evaluation must run on the cloud GPU and the resulting metrics must be written back to the repository; no fabricated metrics are allowed. The main practical obstacles were insufficient local VRAM (an RTX 4060 Laptop with 8GB cannot load the 7.9B base model) and unstable network access to model files, which led to the split of "local data generation and self-testing" plus "real cloud GPU training".
- **Lessons learned**: AI can quickly produce runnable scripts but can introduce inconsistencies in data schema, normalization details, and metric definitions. These must be cross-checked with a fixed seed, unit tests (`python eval/evaluate_attr.py --self-test`), dataset statistics checks (zero entity overlap), and actual evaluation results. Template bias in synthetic data should also be stated honestly in the documentation.

+++

## 9. Further Reading and Tasks

### Key Concepts

| Term | Meaning in this recipe |
| :--- | :--- |
| JSONL | A text file with one JSON object per line, used to store fine-tuning samples; each line of `train.jsonl` etc. is one sample. |
| SFT (supervised fine-tuning) | Training a model on input → gold output pairs so a base model learns the task format and rules. |
| LoRA | Freezes base weights and trains small low-rank matrices attached to selected linear layers, greatly reducing trainable parameters and VRAM. |
| QLoRA / 4-bit NF4 | Quantizes and freezes base weights to 4-bit NF4, then fine-tunes with LoRA; this recipe uses double quantization to save more VRAM. |
| Prompt loss mask | Sets label ids to `-100` for prompt tokens so loss is computed only on the assistant's gold JSON and end token. |
| Epoch | One full pass over the training set; this recipe trains for 3 epochs. |
| Exact Match | Fraction of records that fully match gold; here it requires a valid schema and every field to match. |
| Micro F1 / Macro F1 | Micro F1 pools TP/FP/FN across all samples and fields; Macro F1 computes per-sample field F1 first and averages over samples. |
| Data leakage | The same product entity appearing in both train and test inflates metrics; this recipe hashes entities into disjoint groups and verifies zero overlap at generation time. |

### Extension Tasks

- **Add more categories**: add a generator, `SPEC_KEYS`, and prompt rules in [`data/build_dataset.py`](data/build_dataset.py), regenerate the data, retrain, and compare generalization on the new categories.
- **Out-of-distribution comparison**: annotate a small set of real e-commerce titles or build a cross-distribution test set with different brand/spec wording to measure how well the synthetic-trained model transfers to real phrasing.
- **Efficient-training comparisons**: on a 24GB card, try `--batch-size 8 --grad-accum 2`, or compare LoRA rank choices (`r=4` vs. `r=16`) in terms of exact match and training time.
- **Deployment and acceleration**: after training, merge the LoRA adapter or serve the 4-bit base + adapter with vLLM / llama.cpp, and add JSON Schema validation and field whitelists on the server side.
