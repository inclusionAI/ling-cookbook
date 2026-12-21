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

- `inclusionAI/Ling-3.0-tiny` 科研实验表格可追溯抽取微调实践（Paper2Data）。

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

# Paper2Data：基于 Ling-3.0-tiny 单卡 BF16 LoRA 微调的科研实验表格可追溯抽取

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

## 1. 这个任务会做什么

整理机器学习文献综述对比表时，哪怕只把一个指标数值抄错行或列，都会污染后续结论。`Paper2Data` 在关闭长思考（`enable_thinking=False`）的低延迟模式下，基于单张 RTX 3090 对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（7.89B 总参数 / 1.3B 激活参数）进行 BF16 Surgical MoE LoRA 微调，实现带字符级原文坐标的英文 LaTeX 实验表格结构化抽取：

1. **自动扫描与坐标索引（`paper2data/scanner.py`）**：直接在未修改的 `table_code` 上扫描数字候选（`N001, N002, ...`）并记录从 0 开始左闭右开的 `[start, end)` 字符区间，屏蔽 `\multicolumn`、`\multirow`、`\textcolor[RGB]{...}`、`\caption`、注释、下标及模型/数据集名中的数字（如 `ResNet-50`、`CIFAR-100`、`ViT-B/16`、`GPT-3`）。
2. **语义筛选与结构化抽取（`Ling-3.0-tiny` + LoRA）**：每次最多输入 4 个候选位置，配合仅作用于提示词的空白压缩与表锚定上下文选择（`max_user_tokens=1500`、`max_len=2048`），只对真实实验结果输出严格 JSON `{"results": [{"model", "test_dataset", "metric", "evidence_id"}]}`，对超参数、模型规模与数据统计输出 `{"results": []}`。
3. **程序确定性原文回填（`paper2data/postprocess.py`）**：绝不采信模型生成的数字字符串，而是依据 `evidence_id` 对未改动的 `table_code[char_start:char_end]` 切片回填 `value_raw`，附表 SHA-256 哈希导出 JSONL 与 CSV，并把非法编号、重复编号及缺失字段自动隔离至人工复核队列（`*_review.jsonl`）。

在 MLTables（15 篇留出测试论文、68 张 LaTeX 表格、1,840 条金标实验结果）上，单卡微调（Epoch 1 仅训练 **8.6 分钟**、峰值分配显存 **16.19 GB**）取得以下收益：

- **固定候选对照**：严格完整记录 micro-F1 从零样本基线的 **8.05%**、两示例基线的 **10.21%** 提升至 **14.46%**（`C−A = +6.41 pp`，10,000 次配对论文 bootstrap 95% 区间 `[+1.92, +14.37]`；`C−B = +4.25 pp`，95% 区间 `[+1.30, +9.75]`）；论文宏平均严格 F1 从 **11.51% / 13.03%** 提升至 **23.64%**；证据定位 F1 达 **94.27%**（全选基线为 **90.58%**）。
- **端到端自动扫描＋正文片段**：独立扫描器在测试集实现 **1,840/1,840 (100.00%)** 金标召回（补回自带 `table_numeric_cells` 漏掉的全部 17 条）。同输入条件下，微调模型将严格完整记录 F1 从原生模型的 **6.70%** 提升至 **12.88%**（未四舍五入差值 `+6.17 pp`，95% 区间 `[+2.39, +12.31]`），证据定位 F1 从 **73.97%** 提升至 **83.45%**（全选基线 **75.46%**），无结果表误报数从 **17/17** 降至 **4/17**。

+++

## 2. 注意事项与关键工程排坑

- **注意力实现**　为复现实验，使用 `attn_implementation="eager"`。在 `transformers==4.57.6` 的同前缀探针中，前缀末位的最大 logit 漂移从 `sdpa` 的 5.33 降至 0.203。两种模式均有非零漂移，残差来源尚未确定。
- **必须显式传入停止符与参数**：`generation_config.json` 未设置 `eos_token_id`，推理必须传入 `eos_token_id=[156895, 156892]`（`<|role_end|>`、`<|endoftext|>`）与 `pad_token_id=156892`；tokenizer 调用须传 `return_token_type_ids=False`。
- **参数量准确口径**：`FusedMoE` 会将 128 路冻结路由专家打包进非参数 `buffer`。必须在调用 `patch_ling3_fast_all(model)` **之前**统计完整底座参数：可训练 LoRA `10,825,728` 参数 / 完整底座 `7,893,389,856` 参数 = **0.137%**（严格 **0** 路由专家与门控）。
- **许可隔离**：上游 MLTables（`bflashcp3f/schema-to-json@66e610d9`）为 **GPL-3.0**。本配方分发配方代码（MIT）、CC-BY-4.0 外部演示表与脱敏聚合统计（`results/public_eval_summary.json`），不打包分发原始数据集。
- **范围与提示词重叠披露**：本任务字段口径与 Bai 等人（EMNLP 2024 Findings）不同，分数不直接可比。`paper2data/prompts.py` 中 `UNITER w/o Pretraining → UNITER` 的边界示例与测试论文 `2210.00044` 存在词汇重叠（该篇不在训练/验证集中，各组该篇均为 `0.00%`；扣除该篇后 `C−A = +6.38 pp`、`C−B = +4.07 pp`、`C_autoscan−A_autoscan = +6.13 pp`）。v2 在同一公开测试集上继 v1 之后迭代，应视为论文隔离的迭代开发基准而非单次盲测。

+++

## 3. 模型与微调框架介绍

- **底座模型**：[`inclusionAI/Ling-3.0-tiny`](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（`BailingMoeV3ForCausalLM`，KDA 线性注意力 + 6 层 MLA 混合架构，128 路路由专家 + 共享专家，7.89B 总参数 / 1.3B 激活参数）。
- **D1 路线选型**：在同张 RTX 3090 上用相同短/长/负例样本（`r=8, alpha=16, max_len=2048`）对比 4-bit NF4 QLoRA 与原生 BF16 Surgical MoE LoRA（基于 `torch._grouped_mm` 的 `FusedMoE` + 仅投影监督 token 的 `FastLMHead`）。QLoRA 显存更低（`9.71 GB` vs. `16.01 GB`），但因未融合 4-bit 专家循环，训练慢 **~10×**（`7.20` vs. `0.73 s/step`）、`use_cache=False` 推理慢 **>18×**（`>120 s` vs. `6.59 s`）。最终选定 **BF16 Surgical MoE LoRA**。
- **v2 适配器配置**：`r=16`、`lora_alpha=32`、`lora_dropout=0.05`，仅适配 234 个注意力、共享专家与首层稠密 MLP 模块（`468` 个张量、`10,825,728` 可训练参数 = 全底座 **0.137%**，**0** 路由专家/门控）。仅对助手输出计算损失，余弦学习率 `1e-4` 训练 4 轮（`grad_accum=8`、`max_len=2048`、`seed=42`）。按验证集严格完整记录 F1 自动选定 **Epoch 1**（`81` 步，`514.36 s`，`val_loss=0.06806`，`val_strict_F1=11.63%`，`val_relaxed_F1=16.86%`）。
- **冻结 LoRA 适配器（约 43.4 MB，下载地址见同目录 README-zh.md）**：
  - `adapter_model.safetensors`：SHA-256 `b34843df6a05520300aea7731112857b3413874f9c36e315772303c9ac4eb477`
  - `adapter_config.json`：SHA-256 `1349475b22cad053b2d8f9ddd403b194a6cb559ec4e23b32df71def3907edae7`

+++

## 4. 设备与环境要求

| 项目 | 实测环境 |
| :--- | :--- |
| GPU | 单张 NVIDIA GeForce RTX 3090（24 GB 显存） |
| 系统与 Python | Ubuntu 22.04，Python 3.10 |
| PyTorch | `2.9.1+cu130`（`torch._grouped_mm=True`） |
| 核心依赖 | `transformers==4.57.6`, `peft==0.18.1`, `accelerate==1.10.1`, `bitsandbytes==0.49.2`, `scipy>=1.11.0`, `pytest>=7.4.0` |
| 线性注意力 | `flash-linear-attention==0.4.2`, `fla-core==0.4.2`（必须加 `--no-deps`，防止升级 `transformers`） |
| 训练峰值显存 | `16.19 GB` allocated / `19.78 GB` reserved（`max_len=2048`, `eager`；`>=2560` 在 24 GB 下会 OOM） |

+++

## 5. 任务分析

### 数据集划分与覆盖率

固定版本 MLTables（`66e610d937e4dfbd4c553410596c3ae8af556a90`）的原始 `train` 与 `dev` 存在论文重叠。我们合并二者、去除版本后缀并冻结严格论文隔离切分（`0` 篇论文重叠、`0` 张表 SHA-256 重叠）：

| 集合 | 论文数 | 表格数 | 固定候选（请求数） | 自动扫描候选（请求数） | 金标结果数 | 自动扫描金标召回 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练集 | 8 | 44 | 1,205 (315) | 1,178 (308) | 581 | **100.00%** (581/581) |
| 验证集（`2211.05739`, `2211.05770`） | 2 | 10 | 378 (98) | 423 (108) | 155 | **100.00%** (155/155) |
| 测试集（官方） | 15 | 68 | 2,185 (563) | 3,037 (776) | 1,840 | **100.00%** (1,840/1,840) |

v2 训练集（`641` 组，严格来自 8 篇训练论文）由 `315` 组固定候选、`154` 组去重自动扫描候选和 `172` 组仅在训练集进行的实体同步重命名样本构成。

### 目录结构

```text
paper2data/
├── LICENSE                         # MIT 许可与第三方声明
├── requirements.txt                # 锁定依赖版本
├── paper2data.md / paper2data-zh.md# Jupytext MyST 源码（编译为 .ipynb）
├── paper2data/                     # 核心库（scanner / data_prep / prompts / postprocess / evaluator / fused_moe_patch）
├── scripts/                        # D1 对比、数据构建、训练、选模、评测、诊断探针与单表 CLI
├── tests/                          # 9 项扫描器与评测器单元测试
├── examples/                       # 外部 CC-BY-4.0 演示表（arXiv:2305.14314 Table 2）
└── results/                        # 脱敏公开评测结果、诊断探针、数据清单与外部新表演示产物
```

+++

## 6. 操作步骤

### 步骤 1：环境检查与运行单元测试

```{code-cell} ipython3
import os
import subprocess
import sys
from pathlib import Path

RECIPE_DIR = Path.cwd()
if not (RECIPE_DIR / "paper2data").exists():
    for cand in (
        RECIPE_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "paper2data",
        RECIPE_DIR / "src" / "guide" / "finetuning" / "ling-3.0-tiny" / "paper2data",
    ):
        if (cand / "paper2data").exists():
            RECIPE_DIR = cand
            break

MODEL_DIR = os.environ.get("LING_MODEL_DIR", "/path/to/Ling-3.0-tiny")
WORK_DIR = RECIPE_DIR / "work_run"
WORK_DIR.mkdir(parents=True, exist_ok=True)
os.environ["PYTHONPATH"] = str(RECIPE_DIR)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# 全新 Linux + CUDA 环境取消注释安装依赖：
# subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(RECIPE_DIR / "requirements.txt")], check=True)
# subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], check=True)

# 运行 9 项扫描器与评测器单元测试
subprocess.run([sys.executable, "-m", "pytest", str(RECIPE_DIR / "tests"), "-v"], cwd=RECIPE_DIR, check=True)
```

### 步骤 2：下载固定版本 MLTables 并构建论文隔离切分

```{code-cell} ipython3
import urllib.request

raw_dir = WORK_DIR / "mltables_raw"
raw_dir.mkdir(parents=True, exist_ok=True)
base_url = "https://raw.githubusercontent.com/bflashcp3f/schema-to-json/66e610d937e4dfbd4c553410596c3ae8af556a90/data/mltables"

for fn in ("train.json", "dev.json", "test.json"):
    dst = raw_dir / fn
    if not dst.exists():
        urllib.request.urlretrieve(f"{base_url}/{fn}", dst)

prep_dir = WORK_DIR / "prepared_v2"
subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "prepare_data_v2.py"),
        "--raw-dir", str(raw_dir),
        "--out-dir", str(prep_dir),
        "--model-dir", MODEL_DIR,
        "--max-user-tokens", "1500",
        "--group-size", "4",
        "--seed", "42",
    ],
    check=True,
)
```

### 步骤 3：训练 BF16 Surgical MoE LoRA 并按验证集选模

```{code-cell} ipython3
train_out = WORK_DIR / "model_c_v2_bf16_r16"
val_out = WORK_DIR / "v2_val_eval"

subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "train.py"),
        "--model-dir", MODEL_DIR,
        "--train-file", str(prep_dir / "sft_train_v2.jsonl"),
        "--val-file", str(prep_dir / "sft_val_fixed.jsonl"),
        "--out-dir", str(train_out),
        "--route", "bf16_lora",
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--lr", "1e-4",
        "--epochs", "4",
        "--grad-accum", "8",
        "--max-len", "2048",
        "--seed", "42",
    ],
    check=True,
)

for ep in (1, 2, 3, 4):
    subprocess.run(
        [
            sys.executable,
            str(RECIPE_DIR / "scripts" / "infer_eval.py"),
            "--arm-name", f"C_v2_ep{ep}_val",
            "--model-dir", MODEL_DIR,
            "--adapter", str(train_out / f"checkpoint-epoch{ep}"),
            "--requests-file", str(prep_dir / "val_fixed_requests.jsonl"),
            "--tables-file", str(prep_dir / "val_tables.json"),
            "--gold-file", str(prep_dir / "val_gold.json"),
            "--out-dir", str(val_out),
            "--route", "bf16_lora",
            "--batch-size", "4",
            "--max-new-tokens", "384",
        ],
        check=True,
    )

best_ckpt = subprocess.check_output(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "select_best_val_ckpt.py"),
        "--val-eval-dir", str(val_out),
        "--ckpt-root", str(train_out),
        "--out-file", str(val_out / "best_checkpoint.json"),
    ],
    text=True,
).strip()
print("Selected checkpoint:", best_ckpt)
```

### 步骤 4：全量五组测试与诊断探针

```{code-cell} ipython3
test_out = WORK_DIR / "v2_test_eval"
diag_out = WORK_DIR / "diagnostics_causal_params_latency.json"

eval_jobs = [
    ("A_base_zs", None, "test_fixed_requests.jsonl", False),
    ("B_base_fs", None, "test_fixed_requests.jsonl", True),
    ("C_lora_fixed", best_ckpt, "test_fixed_requests.jsonl", False),
    ("A_base_autoscan", None, "test_auto_scan_requests.jsonl", False),
    ("C_lora_autoscan", best_ckpt, "test_auto_scan_requests.jsonl", False),
]

for arm_name, adapter, req_fn, use_fs in eval_jobs:
    cmd = [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "infer_eval.py"),
        "--arm-name", arm_name,
        "--model-dir", MODEL_DIR,
        "--requests-file", str(prep_dir / req_fn),
        "--tables-file", str(prep_dir / "test_tables.json"),
        "--gold-file", str(prep_dir / "test_gold.json"),
        "--out-dir", str(test_out),
        "--route", "bf16_lora",
        "--batch-size", "4",
        "--max-new-tokens", "384",
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if use_fs:
        cmd.extend(["--few-shot-file", str(prep_dir / "few_shot_examples.json")])
    subprocess.run(cmd, check=True)

subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "analyze_results.py"),
        "--eval-dir", str(test_out),
        "--manifest-file", str(prep_dir / "data_manifest.json"),
        "--gold-file", str(prep_dir / "test_gold.json"),
        "--public-out-file", str(test_out / "public_eval_summary.json"),
        "--out-file", str(test_out / "local_audit_report.json"),
    ],
    check=True,
)

subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "verify_causal_and_latency.py"),
        "--model-dir", MODEL_DIR,
        "--adapter-dir", best_ckpt,
        "--requests-file", str(prep_dir / "test_fixed_requests.jsonl"),
        "--few-shot-file", str(prep_dir / "few_shot_examples.json"),
        "--out-file", str(diag_out),
    ],
    check=True,
)
```

### 步骤 5：无正文外部新表零上下文抽取演示（CC-BY-4.0）

```{code-cell} ipython3
adapter_dir = os.environ.get("PAPER2DATA_ADAPTER_DIR") or globals().get("best_ckpt")
if not adapter_dir:
    raise RuntimeError("Run setup and set PAPER2DATA_ADAPTER_DIR to your downloaded adapter folder, or finish checkpoint selection.")
demo_out = WORK_DIR / "external_demo"
subprocess.run(
    [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "run_table.py"),
        "--tex-file", str(RECIPE_DIR / "examples" / "external_qlora_mmlu_ccby4.tex"),
        "--paper-id", "2305.14314",
        "--table-id", "2305.14314_table2_mmlu",
        "--model-dir", MODEL_DIR,
        "--adapter", str(adapter_dir),
        "--out-dir", str(demo_out),
    ],
    check=True,
)
print((demo_out / "2305.14314_table2_mmlu.csv").read_text(encoding="utf-8")[:1600])
```

+++

## 7. 典型结果

### 7.1 五组全量测试结果（15 篇未见论文 / 68 张表 / 1,840 金标）

| 组别 | 输入入口 | 严格完整 F1（P / R） | 宽松完整 F1 | 证据一致 F1 | 论文宏严格 F1 | 定位 F1（全选基线） | 无结果表误报 | 非零表定位 FP | 严格 JSON+ID 通过 | 384 截断 | 总耗时（目标 `bs=4`） | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A（原生零样本） | 固定（563 组） | 8.05% (7.49 / 8.70) | 8.45% | 8.00% | 11.51% | 88.45%（90.58%） | 17/17（286） | 91 | 97.69% | 9 | 1,460.9 s | 17.51 GB |
| B（原生两示例） | 固定（563 组） | 10.21% (10.04 / 10.38) | 10.42% | 10.15% | 13.03% | 84.71%（90.58%） | 17/17（234） | 83 | 87.57% | 4 | 3,086.2 s* | 18.85 GB |
| **C（微调 · 固定候选）** | 固定（563 组） | **14.46%** (14.74 / 14.18) | **16.01%** | **14.40%** | **23.64%** | **94.27%**（90.58%） | **4/17**（51） | **18** | **99.64%** | **0** | **1,154.3 s** | **17.51 GB** |
| A（自动扫描＋正文） | 自动扫描（776 组） | 6.70% (5.47 / 8.64) | 6.91% | 6.66% | 9.74% | 73.97%（75.46%） | 17/17（381） | 769 | 95.88% | 18 | 2,211.3 s | 17.51 GB |
| **C（自动扫描＋正文）** | 自动扫描（776 组） | **12.88%** (11.61 / 14.46) | **14.42%** | **12.83%** | **21.02%** | **83.45%**（75.46%） | **4/17**（47） | **521** | **99.36%** | **0** | **1,572.3 s** | **17.51 GB** |

*\*批量说明*：B 组中位输入长度达 `4,893` token，触发 `>2,600` token 的 `bs=1` 保护，而 A/C 中位约 `1,804` token（`bs=4`；`A_base_autoscan` 全部 `194` 个 batch 均在 `bs=4` 下零回退完成）。在独立 **严格同 `bs=1` 探针**（20 条测试请求 + 2 次预热，`results/diagnostics_causal_params_latency.json`）中，C 平均耗时 **4.34 s**（`15.41 GB`，输出 `110.8` token），对比 A 的 **6.15 s**（`15.41 GB`，快 **1.42×**）和 B 的 **5.96 s**（`18.85 GB`，快 **1.37×**、省 **3.44 GB** 显存）。

### 7.2 配对论文 Bootstrap（10,000 次，`Random(42)`）与敏感性分析

| 对比组 | 严格 F1 提升 (pp) | 95% 置信区间 | 宽松 F1 提升 (pp) | 95% 置信区间 | 剔除 `2210.00044` 后（14 篇） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C_fixed − A_fixed** | **+6.41** | [+1.92, +14.37] | **+7.55** | [+2.81, +14.97] | +6.38 [+1.79, +14.96] |
| **C_fixed − B_fixed** | **+4.25** | [+1.30, +9.75] | **+5.58** | [+2.41, +10.60] | +4.07 [+1.13, +9.60] |
| **C_autoscan − A_autoscan** | **+6.17** | [+2.39, +12.31] | **+7.51** | [+2.88, +13.66] | +6.13 [+2.27, +12.36] |

- **1-to-1 对齐字段准确率（条件 / 端到端召回，分母 1,840 金标）**：`C_lora_fixed` 为 `model 60.63% / 56.09%`、`test_dataset 49.47% / 45.76%`、`metric 64.81% / 59.95%`；`C_lora_autoscan` 为 `model 61.89% / 57.99%`、`test_dataset 45.94% / 43.04%`、`metric 69.20% / 64.84%`；`A_base_zs` 为 `model 60.07% / 57.39%`、`test_dataset 38.28% / 36.58%`、`metric 38.79% / 37.07%`。
- **逐篇表现与局限**：固定候选下，C 在 **10/15** 篇优于 A（4 篇持平，1 篇略负）、**9/15** 篇优于 B；高分论文包括 `2210.00627`（100.00%）、`2210.00705`（42.20%，自动扫描 45.26%）、`2210.00543`（40.27%）、`2210.00698`（39.29%）、`2210.00084`（36.72%）。另有 4 篇论文（`2210.00044`, `2210.00193`, `2210.00910`, `2210.00912`）在固定候选 C 组的严格 F1 为零。这可能涉及表外信息缺失和实体命名差异。所有论文均保留在主指标分母中。

### 7.3 外部新表零上下文实测（`arXiv:2305.14314` Table 2, CC-BY-4.0）

在**不提供论文正文**的情况下运行 `scripts/run_table.py`，扫描器识别出 28 个候选（`N001="5"` 来自 `"5-shot"` 及 27 个 MMLU 分数 `N002..N028`）。模型准确过滤掉 `N001` 并抽取全部 27 个实验分数，**100% 通过字符区间回填校验**（两个相同的 `61.8` 分别精准定位至 `[1178, 1182]` 与 `[1706, 1710]`，详见 `results/external_demo/2305.14314_table2_mmlu.csv`）。同时如实记录局限：本表的测试基准是 MMLU，Alpaca、FLAN v2 是微调数据集。模型把微调数据集写入了测试集字段，还省略了行首量化方式（`BFloat16 / Float4 / NFloat4 + DQ`）；多层嵌套 `\multicolumn` 表头下部分单元格退化为 `"LLaMA 7-65B"` 或出现数据集列偏移（如 `N005=50.6` 被标为 `Alpaca`）；另有 4 条重复 ID 输出（`N021–N024`）仍保留在 31 条输出中，并已标入 `*_review.jsonl` 待人工复核。

+++

## 8. 常见问题、进阶方向与 AI 使用策略

### 常见问题排查

1. **`ValueError: ['token_type_ids'] not used by model`**：所有 tokenizer 调用必须传 `return_token_type_ids=False`。
2. **训练 `val_loss` 迅速跌至 `0.0001` 且生成坍塌**：检查 `from_pretrained()` 是否传入 `attn_implementation="eager"`。
3. **JSON 闭合后继续生成无关内容**：`generate()` 必须传 `eos_token_id=[156895, 156892]` 和 `pad_token_id=156892`。
4. **24 GB 显存 OOM**：保持 `--max-len 2048` 与 `--max-user-tokens 1500`，`eager` 模式下 `seq_len>=2560` 在 24 GB 卡上会 OOM。
5. **`transformers` 被自动升级到 5.x**：务必用 `--no-deps` 安装 `flash-linear-attention==0.4.2` 与 `fla-core==0.4.2`。

### 进阶优化方向

- 在提示前展开多层 `\multicolumn` / `\multirow` 形成显式行/列路径标签，提升复杂嵌套表头准确率；
- 补做等预算 D 组消融（直接生成数值 vs. 原文坐标切片回填），量化数值幻觉差异；
- 引入更多宽松许可的 arXiv LaTeX 表格与多种子复验。

### AI 使用策略说明（Issue #11 要求）

本项目在三个阶段协同使用 AI（Antigravity / Gemini 与 Claude，及 Codex 进行独立对抗审稿）：① **脚手架与测试编写**：构建 LaTeX 扫描器、匈牙利算法 1-to-1 评测器与 BF16 Surgical MoE LoRA 训练脚本，全部核心逻辑通过 9 项自动化单元测试与 SHA-256 数据清单核验；② **异常根因定位**：排查首轮 `val_loss=0.0002` 异常时定位出 `Ling-3.0-tiny` 在 `sdpa` 默认配置下的 MLA 因果掩码泄漏与 `eos_token_id` 缺失，并补跑前缀不变性探针实证；③ **对抗性自审**：独立评审发现 `FusedMoE` buffer 排除导致的参数分母偏差（`1.13% → 0.137%`）、不同 batch size 混杂延迟对比、全选定位基线与 `UNITER` 提示词重叠披露等问题，全部已在打包前修正并在 GPU 上重新实测验证。

完整脱敏统计数据见 [`results/public_eval_summary.json`](results/public_eval_summary.json) 与 [`results/diagnostics_causal_params_latency.json`](results/diagnostics_causal_params_latency.json)。
