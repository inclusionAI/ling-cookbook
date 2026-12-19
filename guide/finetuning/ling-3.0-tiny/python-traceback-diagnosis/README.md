# Python Traceback2Fix: Fine-Tuning Ling-3.0-tiny with 4-bit QLoRA on Kaggle T4

> Author: [@Zeyu66666](https://github.com/Zeyu66666) · Scenario: **Python 报错堆栈诊断与最小修复生成 (Traceback2Fix)** · Base Model: [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (7.9B total / 1.3B active MoE)

## 1. Overview & Motivation

Debugging runtime Python tracebacks inside local IDE plugins, CI bots, or lightweight coding agents requires **fast, deterministic, schema-constrained structured output** rather than lengthy free-form prose. Out of the box, small MoE models often wrap answers in markdown fences, hallucinate root-cause labels outside an application's taxonomy, point to the crash line instead of the true upstream faulty line, or propose multi-line rewrites that fail regression tests.

This recipe fine-tunes **[inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)** using **4-bit NF4 QLoRA** (with thinking mode disabled via `enable_thinking=False`) so that given numbered Python source code and an authentic runtime traceback, the model emits a single compact JSON object containing:

```json
{
  "exception_type": "KeyError",
  "root_cause": "missing_dict_key",
  "faulty_line": 4,
  "fixed_line": "    selected = overrides.get(service, base)",
  "explanation": "Direct lookup overrides[service] raises KeyError for unconfigured services; use overrides.get(service, base)."
}
```

### Coverage: 10 Exception Types × 20 Fine-Grained Root Causes

Every exception class is subdivided into **2 mutually exclusive root causes** (declared explicitly in the shared `SYSTEM_PROMPT`), ensuring that Macro-F1 measures genuine code + stack-frame reasoning rather than copying the exception name from the last line of the traceback:

| Exception Type | Root Cause A | Root Cause B |
| :--- | :--- | :--- |
| `KeyError` | `missing_dict_key` | `wrong_key_name` |
| `IndexError` | `off_by_one_index` | `empty_sequence_access` |
| `TypeError` | `none_type_operation` | `incompatible_operand_types` |
| `ValueError` | `invalid_type_conversion` | `invalid_unpack_or_domain` |
| `AttributeError` | `none_attribute_access` | `wrong_attribute_name` |
| `ZeroDivisionError` | `empty_denominator_length` | `zero_divisor_unchecked` |
| `UnboundLocalError` | `missing_branch_initialization` | `local_shadowing_before_assignment` |
| `NameError` | `typo_identifier` | `undefined_variable_in_scope` |
| `RecursionError` | `missing_base_case` | `non_converging_recursive_step` |
| `AssertionError` | `inverted_invariant_condition` | `incorrect_boundary_assertion` |

---

## 2. Directory Structure

```text
python-traceback-diagnosis/
├── README.md                         # This recipe guide
├── requirements.txt                  # Pinned compatible dependencies (transformers==4.57.6)
├── configs/
│   └── qlora_t4.yaml                 # 4-bit NF4 QLoRA config tuned for Kaggle T4 (16GB, <=12GB VRAM)
├── data/
│   ├── train.jsonl                   # 700 Chat JSONL samples (100 disjoint families)
│   ├── val.jsonl                     # 100 Chat JSONL samples (20 disjoint families)
│   ├── test.jsonl                    # 150 Chat JSONL samples (40 disjoint families)
│   └── dataset_stats.json            # Stratification, token budget & leakage summary
├── notebooks/
│   └── kaggle_train_eval.ipynb       # One-click Kaggle T4 notebook (Base eval -> Train -> Compare -> Export)
├── results/
│   └── .gitkeep                      # Place eval_results.json & comparison_table.md here after Kaggle run
├── scripts/
│   ├── common.py                     # Schema, prompts, JSON parser, subprocess sandbox, FastLMHead patch
│   ├── family_schema.py              # Declarative FamilySpec dataclass
│   ├── families_key_index.py         # 32 program families (KeyError, IndexError)
│   ├── families_type_val_attr.py     # 48 program families (TypeError, ValueError, AttributeError)
│   ├── families_zero_unbound_name.py # 48 program families (ZeroDivisionError, UnboundLocalError, NameError)
│   ├── families_rec_assert.py        # 32 program families (RecursionError, AssertionError)
│   ├── build_dataset.py              # Programmatic mutation + real sandbox traceback capture
│   ├── validate_dataset.py           # Zero-leakage, 100% sandbox patch pass & tokenizer alignment checker
│   ├── train_qlora.py                # 4-bit NF4 QLoRA training script (T4 SM75 FP16 / SM80+ BF16 auto)
│   ├── evaluate.py                   # Automated Base vs. QLoRA 4-metric evaluator + Markdown table generator
│   └── infer_demo.py                 # Local 8GB GPU (RTX 4060 Ti) 4-bit NF4 inference demo
└── tests/
    └── test_pipeline.py              # Automated pytest unit test suite
```

---

## 3. External Assets (Weights & Dataset Hosting)

> **Git Hygiene**: Model checkpoints and LoRA adapter binary weights (`*.safetensors`, `*.bin`, `*.tar.gz`) are strictly excluded from Git (see `.gitignore`) and hosted externally.

| Asset | Hosting Location (Replace After Kaggle Run) |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) |
| Trained LoRA Adapter (`r=8, alpha=16`) | `[TODO: https://huggingface.co/Zeyu66666/ling-3.0-tiny-traceback2fix-qlora]` / `[TODO: GitHub Release URL]` |
| Dataset & Held-Out Benchmark (950 samples) | Included reproducibly in [`data/`](data/) + `[TODO: https://huggingface.co/datasets/Zeyu66666/python-traceback2fix-950]` |
| Raw Evaluation Report & Traces | `[TODO: results/eval_results.json after Kaggle T4 run]` |

---

## 4. Hardware Split & Key Ling-3.0-tiny Engineering Notes

- **Training & Full Evaluation (Cloud)**: Free **Kaggle NVIDIA T4 (16GB)** via [`notebooks/kaggle_train_eval.ipynb`](notebooks/kaggle_train_eval.ipynb).
- **Data Engineering, Verification & Local Demo**: Local **Windows + NVIDIA RTX 4060 Ti (8GB)** (`uv` + Python 3.12).

Five `Ling-3.0-tiny` (`BailingMoeV3ForCausalLM`) specifics handled automatically by this recipe:

1. **Dependency Pinning**: `modeling_bailing_moe_v3.py` requires `transformers==4.57.6` (`<5.0.0`) plus `fla-core`/`flash-linear-attention`. Install `fla-core` with `--no-deps` so pip does not auto-upgrade `transformers` to `5.x`.
2. **T4 SM75 Precision**: Kaggle T4 (Turing SM75) does not support native `bf16` Tensor Cores. `train_qlora.py` auto-detects compute capability (`fp16` + FP32 LoRA parameters via `prepare_model_for_kbit_training` on SM < 8.0; `bf16` on SM ≥ 8.0) and pins `CUDA_VISIBLE_DEVICES=0` on Kaggle `T4 x2`.
3. **157K-Vocab Logits VRAM Patch (`patch_ling3_fast_lm_head`)**: Projects `lm_head` only on supervised completion tokens (`shift_labels != -100`) during training and slices the last hidden token during inference, reducing logits VRAM from ~3–5 GB to <0.15 GB and keeping T4 peak VRAM ≤ 10–12 GB.
4. **Surgical Attention-Only LoRA**: Injects `r=8, lora_alpha=16` into all 24 layers' KDA + MLA attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `dense`) with runtime assertions confirming **0 routed experts** and **0 router gates** are modified.
5. **KDA Chunk-Mode Length Guard**: `BailingMoeV3KimiDeltaAttention` asserts `q_len > 64` during training (`mode == 'chunk'`). `KdaSafePadCollator` enforces minimum padded length 72 (rounded to multiples of 8).

---

## 5. Reproduction Steps

### Step 1: Local Data Generation, Leakage Verification & Unit Tests (CPU / Python 3.12)

```bash
cd guide/finetuning/ling-3.0-tiny/python-traceback-diagnosis

# Create Python 3.12 virtual environment with uv
uv venv --python 3.12 .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

uv pip install pyyaml pytest nbformat "transformers==4.57.6" "huggingface_hub>=0.30,<1.0" jinja2

# 1) Generate 950 real-sandbox samples (700 train / 100 val / 150 test)
python scripts/build_dataset.py --workers 8

# 2) Verify 0 family leakage, 0 anonymized-AST overlap, 950/950 real tracebacks & 950/950 patch pass
python scripts/validate_dataset.py --workers 8

# 3) Run automated unit tests (schema, leakage guard, sandbox patching, Macro-F1, evaluator dry-run)
pytest -v tests/test_pipeline.py
```

### Step 2: One-Click Training & Base vs. QLoRA Evaluation on Kaggle T4 (16GB)

1. Open [Kaggle](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook** and upload [`notebooks/kaggle_train_eval.ipynb`](notebooks/kaggle_train_eval.ipynb).
2. In the right-hand **Session options** panel:
   - Set **Accelerator** to **GPU T4 x2** (the notebook automatically pins `CUDA_VISIBLE_DEVICES=0` to keep 4-bit QLoRA cleanly on a single 16GB T4).
   - Enable **Internet** (`On`) so Hugging Face Hub & PyPI dependencies can be downloaded.
3. Click **Run All**. The notebook executes:
   - Pinned dependency installation (`transformers==4.57.6` + `--no-deps flash-linear-attention==0.4.2 fla-core==0.4.2`)
   - Dataset verification (`validate_dataset.py`)
   - Base `Ling-3.0-tiny` (4-bit) evaluation on `data/test.jsonl` (150 samples)
   - 4-bit NF4 QLoRA training (`configs/qlora_t4.yaml`, 3 epochs, ~132 steps)
   - QLoRA vs. Base side-by-side evaluation across all 4 metrics
   - Packaging `best_adapter/` + evaluation logs into `/kaggle/working/ling3-traceback2fix-artifacts.tar.gz`
4. Download `ling3-traceback2fix-artifacts.tar.gz` from Kaggle's **Output** tab, upload `best_adapter/` to Hugging Face Hub or GitHub Release, and copy `eval_results.json` / `comparison_table.md` into `results/`.

Or run the equivalent CLI commands on any Linux CUDA GPU (≥ 16GB):

```bash
pip install -r requirements.txt
pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --mode base --out results/base_eval.json
CUDA_VISIBLE_DEVICES=0 python scripts/train_qlora.py --config configs/qlora_t4.yaml
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --mode compare \
  --adapter runs/ling3-traceback2fix-qlora/best_adapter \
  --base-cache results/base_eval.json \
  --out results/eval_results.json \
  --table-out results/comparison_table.md
```

### Step 3: Local 8GB GPU 4-bit Inference Demo (RTX 4060 Ti 8GB)

After downloading the trained LoRA adapter (e.g. to `./adapters/best_adapter`):

```bash
# Note: flash-linear-attention requires Triton (Linux/WSL2 recommended; on native Windows use triton-windows)
python scripts/infer_demo.py \
  --adapter ./adapters/best_adapter \
  --max-gpu-mib 7200 \
  --verify-fix
```

To diagnose a custom Python file:

```bash
python scripts/infer_demo.py \
  --adapter ./adapters/best_adapter \
  --code-file path/to/buggy.py \
  --traceback-file path/to/error.txt
```

---

## 6. Evaluation Results (Placeholder — To Be Filled After Kaggle T4 Run)

Evaluated on the held-out `data/test.jsonl` split (`N = 150`, 40 completely unseen function families across all 10 exception types and 20 root causes, greedy decoding `do_sample=False`, thinking disabled):

| Metric | Ling-3.0-tiny Base (4-bit) | Ling-3.0-tiny QLoRA (4-bit) | Improvement |
| :--- | ---: | ---: | ---: |
| JSON Schema Compliance Rate ↑ | `[TODO]` | `[TODO]` | `[TODO]` |
| Root-Cause Macro-F1 (20 classes) ↑ | `[TODO]` | `[TODO]` | `[TODO]` |
| Faulty Line Accuracy ↑ | `[TODO]` | `[TODO]` | `[TODO]` |
| Sandbox Exec Pass@1 ↑ | `[TODO]` | `[TODO]` | `[TODO]` |
| Exception Type Accuracy (10 classes) ↑ | `[TODO]` | `[TODO]` | `[TODO]` |

| Training Resource Metric | Value (Kaggle NVIDIA T4 16GB) |
| :--- | :--- |
| Peak VRAM Allocated / Reserved | `[TODO] GB / [TODO] GB` (Budget ≤ 12 GB) |
| Trainable LoRA Parameters | `[TODO]` (~0.05% of 7.9B, 0 routed experts) |
| Total Training Wall Time (3 epochs) | `[TODO] min` |
| Best Validation Loss | `[TODO]` |

---

## 7. AI 使用策略报告（Draft）

在本任务中，我将 AI 编程助手（Antigravity / Gemini）定位为“架构评审 + 工程执行搭档”，而不是盲目生成不可验证代码的黑盒。具体协作方式分为三层：第一，在动手写代码前先用 AI 对照 `ling-cookbook` 已合入的高质量 Recipe 及 `inclusionAI/Ling-3.0-tiny` 的远端 `modeling_bailing_moe_v3.py` 和 `chat_template.jinja` 做只读源码体检，提前识别出 5 个极易踩坑的底层细节——包括 `transformers==4.57.6` 与 `fla-core --no-deps` 版本锁定、Kaggle T4（SM75）不支持原生 `bf16` 需自动切 `fp16`、157K 词表 logits 显存峰值需用 `FastLMHead` 补丁压缩、KDA 线性注意力训练态要求 `q_len > 64`，以及仅微调 24 层 KDA+MLA 注意力投影以保护 128 个 MoE 路由专家的稳定性；第二，在数据工程阶段，让 AI 协助编写覆盖 10 类异常、20 类细粒度根因的 160 个独立程序家族与 AST 标识符/行号偏移扰动框架，但强制所有样本必须经过本地 Python 3.12 隔离沙箱真实执行以捕获真实 Traceback 并 100% 通过补丁单测；第三，用 AI 编写包含离线 `score-only` 模式的评测框架、Kaggle 一键 Notebook 与 `pytest` 自动化测试。

在协作过程中也遇到了几处 AI 容易“看似合理实则有坑”的典型情况，均通过强制自动化验证及时暴露并修正：例如在初版 `TypeError` 家族中，AI 构造的嵌套配置访问在 `None` 上调用 `.get()` 实际触发的是 `AttributeError` 而非 `TypeError`；又如在 `UnboundLocalError` 的三元表达式 `return result if found else -1` 中，由于条件短路导致 `result` 未被求值，真实运行并不会报错。通过将这些规则固化进 `validate_dataset.py`（家族零重叠、匿名化 AST 骨架零重叠、真实异常类型复现、补丁单测 100% 通过）和 `tests/test_pipeline.py`，我们将 AI 的高产优势转化为可复现、零泄漏、经沙箱实测背书的工程交付。
