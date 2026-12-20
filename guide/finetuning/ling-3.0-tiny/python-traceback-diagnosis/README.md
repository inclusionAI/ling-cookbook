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
│   ├── eval_results.json             # Measured Base vs. QLoRA metrics & all 300 test traces (Kaggle T4)
│   ├── comparison_table.md           # Rendered comparison summary table
│   ├── train_summary.json            # Measured T4 VRAM, wall time, LoRA params & best eval_loss
│   └── train_log_history.json        # Step-by-step loss, grad_norm, LR & per-epoch eval_loss log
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

| Asset | Hosting Location |
| :--- | :--- |
| Base Model | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) |
| Trained LoRA Adapter (`r=8, alpha=16`, `adapter_model.safetensors` 11.2 MB) | [GitHub Release (`ling3-traceback2fix-v1.0`)](https://github.com/Zeyu66666/ling-cookbook/releases/tag/ling3-traceback2fix-v1.0) (`ling3-traceback2fix-qlora-adapter.tar.gz`, SHA-256: `a679d85a...72e43`) |
| Dataset & Held-Out Benchmark (950 samples) | Included reproducibly in [`data/`](data/) (100% rebuildable via `scripts/build_dataset.py`) |
| Measured Evaluation Report & Training Logs | [`results/eval_results.json`](results/eval_results.json), [`results/comparison_table.md`](results/comparison_table.md), [`results/train_summary.json`](results/train_summary.json) |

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

Download the pre-trained LoRA adapter from the [GitHub Release (`ling3-traceback2fix-v1.0`)](https://github.com/Zeyu66666/ling-cookbook/releases/tag/ling3-traceback2fix-v1.0) and unpack into `./adapters/`:

```bash
mkdir -p adapters
curl -L -o adapters/ling3-traceback2fix-qlora-adapter.tar.gz \
  https://github.com/Zeyu66666/ling-cookbook/releases/download/ling3-traceback2fix-v1.0/ling3-traceback2fix-qlora-adapter.tar.gz
tar -xzf adapters/ling3-traceback2fix-qlora-adapter.tar.gz -C adapters

# Note: flash-linear-attention requires Triton (Linux/WSL2 recommended; on native Windows use triton-windows)
python scripts/infer_demo.py \
  --adapter ./adapters/ling3-traceback2fix-qlora-adapter \
  --max-gpu-mib 7200 \
  --verify-fix
```

To diagnose a custom Python file:

```bash
python scripts/infer_demo.py \
  --adapter ./adapters/ling3-traceback2fix-qlora-adapter \
  --code-file path/to/buggy.py \
  --traceback-file path/to/error.txt
```

---

## 6. Measured Evaluation Results (Kaggle NVIDIA T4 16GB)

Evaluated on the held-out [`data/test.jsonl`](data/test.jsonl) split (`N = 150`, 40 completely unseen function families across all 10 exception types and 20 root causes; greedy decoding `do_sample=False`, `enable_thinking=False`, 4-bit NF4). Raw per-sample traces are saved in [`results/eval_results.json`](results/eval_results.json).

### Overall Base vs. QLoRA Comparison

| Metric | Ling-3.0-tiny Base (4-bit) | Ling-3.0-tiny QLoRA (4-bit) | Improvement |
| :--- | ---: | ---: | ---: |
| **JSON Schema Compliance Rate** ↑ | 14.67% (22/150) | **96.67% (145/150)** | **+82.00 pp** |
| **Root-Cause Macro-F1 (20 classes)** ↑ | 0.1452 | **0.9219** | **+0.7767** |
| **Faulty Line Accuracy** ↑ | 52.00% (78/150) | **85.33% (128/150)** | **+33.33 pp** |
| **Sandbox Exec Pass@1** ↑ | 32.00% (48/150) | **76.67% (115/150)** | **+44.67 pp** |
| Exception Type Accuracy (10 classes) ↑ | 100.00% (150/150) | 97.33% (146/150)* | -2.67 pp |
| Eval Generation Wall Time (150 samples) ↓ | 1408.5s (9.39s/sample) | **977.2s (6.51s/sample)** | **-30.6% latency** |

> \*All 4 `exception_type` misses in the recorded Kaggle run occurred on a single family (`test_type_none_08`, see Error Analysis below) where the early-stop helper matched an inner `{}` literal inside `"fixed_line": "    sec = cfg.get(section) or {}"` before the JSON object closed. The reported table preserves the exact unedited Kaggle measurements; `CompleteJsonStop` in [`scripts/evaluate.py`](scripts/evaluate.py) has since been hardened via `is_complete_top_level_json()` so future runs avoid premature truncation.

### Per-Exception Sandbox Exec Pass@1 Breakdown

Every single one of the 10 Python exception classes improved substantially on unseen test families (`+26.7 pp` to `+80.0 pp`), with zero category regressions:

| Exception Type | N | Base Exec Pass@1 | QLoRA Exec Pass@1 | Improvement |
| :--- | ---: | ---: | ---: | ---: |
| `ZeroDivisionError` | 15 | 40.00% | **100.00%** | **+60.00 pp** |
| `KeyError` | 15 | 20.00% | **93.33%** | **+73.33 pp** |
| `AttributeError` | 15 | 46.67% | **93.33%** | **+46.66 pp** |
| `NameError` | 15 | 66.67% | **93.33%** | **+26.66 pp** |
| `AssertionError` | 15 | 33.33% | **86.67%** | **+53.34 pp** |
| `RecursionError` | 15 | 0.00% | **80.00%** | **+80.00 pp** |
| `TypeError` | 15 | 40.00% | **66.67%** | **+26.67 pp** |
| `ValueError` | 15 | 40.00% | **66.67%** | **+26.67 pp** |
| `IndexError` | 15 | 33.33% | **60.00%** | **+26.67 pp** |
| `UnboundLocalError` | 15 | 0.00% | **26.67%** | **+26.67 pp** |

### Training Resource & Convergence Summary (Kaggle Tesla T4)

| Training Metric | Measured Value ([`results/train_summary.json`](results/train_summary.json)) |
| :--- | :--- |
| GPU & Precision | Single NVIDIA Tesla T4 (14.6 GB usable, SM75), `torch.float16` |
| Peak VRAM Allocated / Reserved | **6.43 GB / 10.07 GB** (comfortably within ≤ 12 GB budget) |
| Surgical LoRA Modules | **102** attention projections (`0` routed experts, `0` router gates) |
| Trainable Parameters | **2,804,736** (~0.035% of 7.9B total; `adapter_model.safetensors` = 11.2 MB) |
| Training Schedule & Steps | 3 epochs, effective batch size 16, **132** global steps, cosine LR `2e-4` |
| Loss Trajectory | Train loss `0.8352` (step 5) → `0.1033` (step 125); Val loss Epoch 1 = `0.3632`, **Epoch 2 = `0.3583` (auto-selected best)**, Epoch 3 = `0.3884` |
| Total Training Wall Time | 18,381.6s (~5.1 h including `fla` Triton JIT compilation & per-epoch validation on single T4) |

### Representative Before / After Examples (Unseen Test Families)

1. **Upstream Faulty-Line Localization + Novel Equivalent Fix (`test_zero_len_08_v02`, `ZeroDivisionError`)**
   - Crash occurs at Line 6 (`sum(open_bals) / len(open_bals)`), while the root bug is upstream at Line 4 (`if len(wallets) == 0:`).
   - **Base**: Omitted `faulty_line`, placed prose in `root_cause`, emitted unindented `"return 0.0"` → **Exec Fail**.
   - **QLoRA**: Localized `faulty_line: 4` and synthesized a semantically equivalent patch distinct from the ground-truth string (`"    if len(wallets) == 0 or len(open_bals) == 0:"`) → **Sandbox Exec Pass**.
2. **Minimal Single-Line Recursive Base Case (`test_rec_base_08_v04`, `RecursionError`)**
   - **Base**: Blamed Line 7 (the recursive call) and emitted a multi-line `\n` replacement → **Schema Fail & Exec Fail**.
   - **QLoRA**: Traced upstream to Line 5 (`if n == 1:`), classified `missing_base_case`, and replaced with `"    if n <= 1:"` → **Sandbox Exec Pass**.
3. **Exact Key & Indentation Preservation (`test_key_wrong_07_v01`, `KeyError`)**
   - **Base**: Omitted `faulty_line`, emitted prose `root_cause`, stripped 4-space indentation → **Schema Fail & Exec Fail**.
   - **QLoRA**: Emitted exact `wrong_key_name`, `faulty_line: 7`, and properly indented `"    return f\"[{level}] #{t['ticket_id']}: {t['title']}\""` → **Sandbox Exec Pass**.

### Error Analysis & Lessons Learned

- **Why Base failed so often on Schema & Exec (14.67% Schema, 32.00% Exec)**: Despite explicit instructions in `SYSTEM_PROMPT`, the un-tuned base model omitted `faulty_line` on 40/150 samples, wrote free-form English sentences into `root_cause` instead of the 20 canonical taxonomy IDs (yielding only 0.1452 Macro-F1), stripped leading Python indentation, or emitted multi-line `\n` fixes on 16/150 samples.
- **Why `UnboundLocalError` remained the hardest category for QLoRA (0% → 26.67%)**: Inspecting `eval_results.json` shows QLoRA actually localized the faulty line and root cause accurately on unseen `UnboundLocalError` families (e.g., `test_unbound_branch_08`), but initialized the fallback variable to `None` (`default_promo, promo = 'NONE', None`) instead of the domain default `'NONE'`—eliminating the crash while failing the unit-test return assertion. On closure shadowing (`test_unbound_shadow_08`), adding a `nonlocal` statement on a comment placeholder line proved harder than rebinding a local variable.
- **Early-stop bug discovery on `test_type_none_08` (4 samples)**: In the Kaggle evaluation run, `CompleteJsonStop` called `extract_json_prediction()` which scanned forward for any `{...}` object and terminated decoding right after `"fixed_line": "    sec = cfg.get(section) or {}"`. All 4 `exception_type` misses and 4 of the 5 schema failures came strictly from this single stopping-criteria artifact; `scripts/evaluate.py` now uses `is_complete_top_level_json()` (with a dedicated regression test in `tests/test_pipeline.py`).

---

## 7. AI 使用策略报告

在本任务中，我将 AI 编程助手（Antigravity / Gemini）定位为“架构审计 + 工程实现 + 误差复盘”全流程搭档，所有关键结论均通过源码查证或沙箱实测闭环验证，而非盲信生成结果。动手前，先借助 AI 对照 `ling-cookbook` 已合入案例及 `inclusionAI/Ling-3.0-tiny` 的远端 `modeling_bailing_moe_v3.py` 与 `chat_template.jinja` 做只读排查，提前锁定了 5 个底层约束：`transformers==4.57.6` 与 `fla-core==0.4.2 --no-deps` 版本绑定、Kaggle T4（SM75）自动切 `fp16`、157K 词表 logits 显存压缩补丁（`FastLMHead` 实测将 T4 峰值显存压至 6.43 GB allocated / 10.07 GB reserved）、KDA 训练态 `q_len > 64` 长度下界，以及仅向 102 个 KDA+MLA 注意力投影注入 LoRA（0 routed experts / 0 router gates）。随后在数据工程阶段，让 AI 协助编写覆盖 10 类异常、20 类细粒度根因的 160 个独立程序家族与 AST 扰动流水线，但用自动化沙箱与单元测试把关所有产出。

实战中也遇到多处 AI 生成代码“静态看似合理、实跑暴露缺陷”的典型案例，全部通过测试门禁及时修复：例如在构建数据时，初版 `TypeError` 家族在 `None` 上调用 `.get()` 实测触发了 `AttributeError`，初版 `UnboundLocalError` 的三元表达式因条件短路未复现异常，且初版 `AssertionError` 缺少负向回归断言导致删断言补丁 `pass` 可混过评测；又如 Kaggle 实测后通过 AI 逐条解析 `eval_results.json`，定位出评测器早停钩子误把补丁字符串内的空字典字面量 `{}` 当成顶层 JSON 闭合，导致 4 条 `TypeError` 样本被提前截断。通过将上述排查全部沉淀为 `validate_dataset.py`（双重零泄漏 + 950/950 真实沙箱校验 + 真实分词对齐）和 `tests/test_pipeline.py` 回归测试，最终在未见测试集上把 Schema 合规率从 `14.67%` 提升至 `96.67%`、20 类根因 Macro-F1 从 `0.1452` 提升至 `0.9219`、沙箱 `Exec Pass@1` 从 `32.00%` 提升至 `76.67%`。
