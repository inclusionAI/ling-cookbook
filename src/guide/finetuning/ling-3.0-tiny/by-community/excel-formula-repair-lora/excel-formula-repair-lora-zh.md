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

- 感谢 [@zhiguang127](https://github.com/zhiguang127) 提供此微调用例。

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

# 上下文感知 Excel 公式自动修复：原生 BF16 LoRA 微调 Ling-3.0-tiny 与沙盒反馈闭环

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

在电子表格办公与数据分析场景中，Excel 公式缺陷分为两类：一类是显式运行时报错（`#DIV/0!`、`#N/A`、`#NAME?`、`#VALUE!`、`#REF!`）；另一类是更隐蔽的**静默逻辑错误**——公式能够正常算出数值而不报错，甚至在当前原表上碰巧与正确公式算得同值，但在表内数据变动后会悄然算错。未经微调的小参数模型在直接修错时容易出现严重的**盲抄锚定**（例如在 `#N/A` 上原样照抄错公式）、对 `#VALUE!` 过度改写，以及在面对原本正确的复杂公式时频繁“画蛇添足”改坏。

本教程在关闭思考模式（`enable_thinking=False`）下，基于原生 BF16 LoRA 对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（7.9B 总参 / 1.3B 激活参）执行**仅面向常激活层的 Surgical MoE 微调**，并配合隔离 Node.js + HyperFormula 沙盒执行器构建可验证推理闭环，使模型接收「带精确 `A1` 坐标与类型标注的表格上下文 + 用户需求 + 目标格 + 当前公式」，单题约 `0.40s` 直出可直接填回单元格的修正公式（`=…`）：

- **显式运行时报错修复（FoRepBench 568，双引擎交叉清洗冻结集）**：严格执行准确率从基座 `50.7%` 提升至 **`69.9%`**（+19.2 pp），宽松执行准确率从 `59.9%` 提升至 **`76.1%`**（+16.2 pp），Exact Match 从 `25.2%` 提升至 **`47.9%`**；对仍报错的 ~7.6% 样本接入沙盒错误码单次反馈重试后，进一步提升至严格 **`72.4%`** / 宽松 **`78.5%`**、执行成功率 **`97.9%`**（论文全集 618 同分母达 `73.2%`）。
- **静默逻辑错误多测反例修复（Silent Blind 120，每题 3 张反事实变体表）**：多测执行准确率（Multi-Test Exec Acc）从基座 `40.0%`（原表虚高 `-21.7%`）跃升至 **`95.8%`**（+55.8 pp，虚高水分清零 `0.0%`）。
- **纯外部真实论坛泛化与防过改（SpreadsheetBench v1，3 表多测）**：188 题无错公式防过改准确率从基座 `51.6%` 跃升至 **`84.0%`**（固定分母 +32.4 pp）；188 题从未训练过的「从零写公式」能力未发生灾难性遗忘且反升（`16.0% → 18.1%`，执行成功率 `81.9% → 90.3%`）。

![Ling-3.0-tiny 上下文感知 Excel 公式修复微调前后评测对比](assets/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- **适用范围与能力边界**：本方案聚焦**单目标格、局部上下文可判定的公式修复**（中小表格与焦点行切片）。在纯外部真实论坛的复杂多 Sheet 长嵌套重构题（`SpreadsheetBench v1 Repair` 53 题，100–270 字符公式）上，1.3B 激活模型在 `no-think` 模式下受限于容量与保守复制偏置，多测准确率约为 `17.0%`（`verified_400` 子集 `21.4%`），这类长程推理任务仍建议路由至 `enable_thinking=True` 或更大模型处理。
- **沙盒安全与 Linux 优先运行**：[`sandbox.py`](sandbox.py) 与 [`hf_worker.cjs`](hf_worker.cjs) 推荐使用 **Linux + Node.js 22.13+**（也兼容 Node.js 20+，自动回退 `--experimental-permission`）。沙盒在隔离 Node 子进程中启用只读文件系统权限、禁用网络套接字与 `fetch`、设置 `192 MiB` JS 堆上限与 8 秒墙钟超时，并静态拦截外部工作簿引用、`WEBSERVICE`/`INDIRECT` 等危险函数及易变函数（`RAND`/`NOW`/`TODAY`）。
- **模型加载必须指定 `attn_implementation="eager"`**：`Ling-3.0-tiny` 采用 KDA 线性注意力 + MLA 混合架构，脚本中统一默认 `attn_implementation="eager"` 并禁传 `token_type_ids`，避免单条无填充或不同 CUDA 环境下的注意力输出偏移。
- **依赖与数据许可边界**：
  - 本目录内代码遵循 MIT 协议，**不包含任何第三方原始数据文件**；FoRepBench 评测集通过 [`evaluate.py`](evaluate.py) 按固定 commit 与 SHA-256 校验从上游拉取（[microsoft/prose-benchmarks](https://github.com/microsoft/prose-benchmarks)）；
  - 沙盒引擎 [`HyperFormula 3.5.0`](https://handsontable.com/docs/hyperformula/guide/licensing.html) 采用 **GPLv3** 协议，本仓库仅保留 `package.json` 声明而不打包 `node_modules`，商业分发或集成服务前请自行确认适用许可条款。

+++

## 3. 模型与微调框架介绍

- **基座模型**：[`inclusionAI/Ling-3.0-tiny`](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（`bailing_hybrid` 架构，总参数 7.90B，每 token 仅激活 1.3B，3:1 KDA 线性注意力 + MLA + 128 路由专家）。
- **Surgical MoE BF16 LoRA**：冻结全部 128 路稀疏路由专家与门控权重，通过精确正则仅挂载全部 24 层的 **198 个常激活线性层**（KDA/MLA 注意力投影 + 稠密/共享 MLP 投影，严格断言 `0` 个 `mlp.experts.*` 被挂入），`r=16, alpha=32, dropout=0.05`，可训练参数 **`9,346,560`（`0.1183%`）**，权重文件仅 **35.7 MiB**。
- **仅回复区间损失掩码（Completion-only Loss Masking）**：严格对齐 `enable_thinking=False` 对话模板，将全部 Prompt token 置为 `-100`，仅对助手输出的公式与 `<|role_end|>` 计算交叉熵损失。
- **零泄漏双语 SFT 数据构造（1,800 train / 180 valid）**：完整构造、双引擎交叉审计（HyperFormula + 桌面 Excel）与 v1→v4 消融记录托管于配套研究仓库 [`zhiguang127/ling-formula-repair`](https://github.com/zhiguang127/ling-formula-repair)。训练集严格保持 1 表 1 题，与所有测试集表哈希交集为 `0`，由 50% 三教师合成显式错/无错样本 + 50% 多表反例校验静默逻辑错/无错样本组成（含 ~17.5% 中文双语样本）。

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 定版 LoRA V3 权重（35.7 MiB） | [GitHub Release `v1.0-ling3-tiny-lora-v3`](https://github.com/zhiguang127/ling-formula-repair/releases/tag/v1.0-ling3-tiny-lora-v3)（含 `SHA256SUMS.txt`） |
| 完整研究与数据构造仓库 | [zhiguang127/ling-formula-repair](https://github.com/zhiguang127/ling-formula-repair)（含 4 引擎对照、静默盲测构建与 v1–v4 消融报告） |
| 本 Recipe 核心代码 | [`sandbox.py`](sandbox.py)、[`prompts.py`](prompts.py)、[`train_lora.py`](train_lora.py)、[`infer.py`](infer.py)、[`evaluate.py`](evaluate.py) |

+++

## 4. 设备要求

| 项目 | 推荐配置 |
| :--- | :--- |
| 训练显卡 | 双卡 NVIDIA A100 40GB DDP（1,800 条 × 3 epochs / 339 步耗时约 **53 分钟**）；单卡 ≥ 24 GB（如 RTX 4090 / A10 / A100，调大 `grad_accum` 保持有效 batch size = 16）即可 BF16 原生复现 |
| 推理显卡 | 任意 ≥ 24 GB 显存的 NVIDIA 显卡（BF16 权重约 16 GB，单题贪心解码约 `0.40s`） |
| 沙盒运行环境 | **Linux（推荐 Ubuntu 22.04+）**，Python 3.10+、**Node.js 22.13+**（兼容 Node.js 20+），仅需 CPU 即可运行全部单元测试、沙盒校验与评测 |
| 软件依赖 | 见 [`requirements.txt`](requirements.txt) 与 [`package.json`](package.json)（`hyperformula@3.5.0`） |

+++

## 5. 任务分析

### 带坐标与类型标注的防泄漏输入示例

直接把二维表格转成普通 Markdown 会丢失 Excel 的精确列标与存储类型（例如数字 `10` 与文本 `"10"` 无法区分）。[`prompts.py`](prompts.py) 将表格序列化为带 `A/B/C` 列标、`1/2/3` 行号和易混文本 `[text]` 标注的紧凑网格，并严格禁止将参考公式或静默错内部标签透入 Prompt：

```text
Table:
Sheet: Sheet1
| Row | A | B | C | D |
|---:|---|---|---|---|
| 1 | Player | Team | Events | Points |
| 2 | Alice | Red | 23 | 99000 |
| 3 | Bob | Blue | 19 | 85000 |
| 4 | Carol | Red | 21 | 72000 |
| 5 | Dan | Blue | 18 | 64000 |

User request: What is the highest points among players who played 23 events?

Target cell: Z100

Current formula: =MIN(FILTER(D2:D5, C2:C5=23))

Observed Excel error: None (runs without an Excel error, check logic against the user request)

Corrected Excel formula:
```

**为什么要做 3 表多测（Multi-Test）？** 上例中原表只有 Alice 满足 `Events=23`，因此错误公式 `=MIN(...)` 与正确公式 `=MAX(...)` 在原表上碰巧都返回 **`99000`**。只有在反事实变体表中把 Bob 的 `Events` 也改为 `23`（积分 `108000` / `91000`），错误公式才会暴露（返回 `99000 / 91000`，而正确公式返回 `108000 / 99000`）。

### 精简目录结构（便于快速审阅与复现）

```text
excel-formula-repair-lora/
├── excel-formula-repair-lora-zh.ipynb   # 编译产物（中文 Notebook）
├── excel-formula-repair-lora.ipynb      # 编译产物（英文 Notebook）
├── requirements.txt                     # Python 依赖清单
├── package.json                         # HyperFormula 3.5.0 沙盒依赖
├── configs/lora_bf16.json               # BF16 LoRA V3 训练与推理超参配置
├── data/verified_forep_ids.json         # 568 题双引擎冻结 ID 清单与固定 SHA-256（无上游原文）
├── sandbox.py                           # Linux 优先隔离 Node.js + HyperFormula 常驻进程池
├── hf_worker.cjs                        # 禁用网络与只读沙盒计算工作进程
├── excel_functions.json                 # Excel 工作表函数注册表快照
├── prompts.py                           # 坐标+类型序列化、防泄漏 Prompt、反馈重试与提取
├── train_lora.py                        # BF16 Surgical MoE LoRA 训练脚本（attn_implementation="eager"）
├── infer.py                             # 6 例内置自检 Demo、Base vs SFT 对比与沙盒反馈推理
├── evaluate.py                          # 固定 SHA-256 FoRepBench 拉取与严格/宽松/多测评分
├── tests/test_recipe.py                 # 零 GPU 快速单元测试（沙盒安全、防泄漏、多测陷阱）
├── results/eval_summary.json            # 定版 4 面板评测汇总 JSON
└── assets/                              # 中英文评测对比图
```

+++

## 6. 操作步骤

以下所有命令默认在当前 Recipe 目录下（Linux 终端）执行。

### 步骤 1：安装沙盒依赖并运行零 GPU 自检（~10 秒）

安装 HyperFormula 沙盒后即可在无 GPU 环境下跑通 6 项单元测试与 6 道内置例题的 `--dry-run` 校验（直观验证静默错原表偶合与变体表暴露）：

```{code-cell} ipython3
%%bash
# Install sandbox & CPU test dependencies (Linux with Node.js 22.13+ recommended)
# npm install --ignore-scripts --no-audit --no-fund
# pip install -q openpyxl==3.1.5 pytest

python3 -m pytest tests/test_recipe.py -v
python3 infer.py --dry-run
```

### 步骤 2：下载公开 LoRA V3 权重，在 GPU 上一键对比 Base vs SFT（含沙盒反馈与单条/批处理一致性校验）

从 GitHub Release 下载 `v1.0-ling3-tiny-lora-v3` 适配器包（仅 35.7 MiB）并校验 SHA-256 后，运行 `infer.py` 即可在 6 道内置典型题（含 3 表多测静默错与无错防过改）上实时对比原生基座与微调模型：

```{code-cell} ipython3
%%bash
# Optional on a fresh Linux GPU machine (e.g., A100 / RTX 4090 / A10):
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Download published LoRA V3 adapter from GitHub Release and verify SHA-256
# curl -fL -o ling3-tiny-formula-repair-lora-v3.tar.gz \
#   https://github.com/zhiguang127/ling-formula-repair/releases/download/v1.0-ling3-tiny-lora-v3/ling3-tiny-formula-repair-lora-v3.tar.gz
# echo "85c0d060e7e56ecfca055d76761430436a4dfc7a739cdf2171b8e5ff82a28c1e  ling3-tiny-formula-repair-lora-v3.tar.gz" | sha256sum -c -
# mkdir -p ./published_adapter
# tar -xzf ling3-tiny-formula-repair-lora-v3.tar.gz -C ./published_adapter

# Live side-by-side comparison (Base vs SFT V3 + sandbox feedback + batch_size=1 parity check)
# python3 infer.py --adapter ./published_adapter --compare-base --verified-feedback --check-batch-consistency
```

### 步骤 3：在公开 FoRepBench 568 冻结面板上端到端复现评测

`evaluate.py` 会按固定 commit 和 SHA-256 从 Microsoft 仓库拉取 FoRepBench，自动过滤到双引擎交叉核验的 568 题，再用 `infer.py` + `evaluate.py` 复现严格/宽松执行准确率与分错误类统计：

```{code-cell} ipython3
%%bash
# 1) Deterministically fetch and SHA-256 verify FoRepBench 568
# python3 evaluate.py --download-forep ./work/forep_568.jsonl

# 2) Run BF16 eager inference (Pass-1 or with --verified-feedback sandbox retry)
# python3 infer.py --adapter ./published_adapter --cases ./work/forep_568.jsonl \
#   --batch-size 8 --verified-feedback --out ./work/v3_feedback_568.jsonl

# 3) Score predictions inside the isolated HyperFormula sandbox
# python3 evaluate.py --cases ./work/forep_568.jsonl \
#   --predictions ./work/v3_feedback_568.jsonl --out ./work/v3_feedback_568.scores.json
```

### 步骤 4（可选）：从零复现 BF16 Surgical MoE LoRA 训练

按配套研究仓库 [`zhiguang127/ling-formula-repair`](https://github.com/zhiguang127/ling-formula-repair) 构造零泄漏双语训练集（`sft_train_messages_v3.jsonl` / `sft_valid_messages_v3.jsonl`）后，单卡或双卡启动训练：

```{code-cell} ipython3
%%bash
# Single GPU (adjust --grad-accum 4 to keep effective batch size = 16)
# python3 train_lora.py --config configs/lora_bf16.json \
#   --train-file ./work/sft_train_messages_v3.jsonl \
#   --valid-file ./work/sft_valid_messages_v3.jsonl \
#   --grad-accum 4 --output-dir ./work/lora_r16_v3

# 2x A100 DDP (exact original configuration: ~53 minutes)
# torchrun --nproc_per_node=2 train_lora.py --config configs/lora_bf16.json \
#   --train-file ./work/sft_train_messages_v3.jsonl \
#   --valid-file ./work/sft_valid_messages_v3.jsonl \
#   --output-dir ./work/lora_r16_v3
```

### 读取已冻结评测汇总（无需 GPU）

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_summary.json").exists():
    for rel in (
        "guide/finetuning/ling-3.0-tiny/by-community/excel-formula-repair-lora",
        "guide/finetuning/ling-3.0-tiny/excel-formula-repair-lora",
    ):
        if (root / rel / "results" / "eval_summary.json").exists():
            root = root / rel
            break

summary = json.loads((root / "results" / "eval_summary.json").read_text(encoding="utf-8"))
b = summary["benchmarks"]
print("FoRepBench 568  | Base strict/lenient:", f"{b['forep_568']['base_repair']['strict_acc']:.1%}/{b['forep_568']['base_repair']['lenient_acc']:.1%}",
      "-> SFT V3:", f"{b['forep_568']['sft_v3']['strict_acc']:.1%}/{b['forep_568']['sft_v3']['lenient_acc']:.1%}",
      "-> +Feedback:", f"{b['forep_568']['sft_v3_verified_feedback']['strict_acc']:.1%}/{b['forep_568']['sft_v3_verified_feedback']['lenient_acc']:.1%}")
print("Silent Blind 120| Base Multi-Test:", f"{b['silent_blind_120']['base_repair']['multi_test_acc']:.1%}",
      "-> SFT V3:", f"{b['silent_blind_120']['sft_v3']['multi_test_acc']:.1%}")
print("SSB v1 No-Error | Base Fixed Multi:", f"{b['spreadsheetbench_v1_ood']['no_error_188']['base_repair']['fixed_multi_acc']:.1%}",
      "-> SFT V3:", f"{b['spreadsheetbench_v1_ood']['no_error_188']['sft_v3']['fixed_multi_acc']:.1%}")
print("SSB v1 Regen    | Base Fixed Multi:", f"{b['spreadsheetbench_v1_ood']['regen_188']['base_regen']['fixed_multi_acc']:.1%}",
      "-> SFT V3:", f"{b['spreadsheetbench_v1_ood']['regen_188']['sft_v3_regen']['fixed_multi_acc']:.1%}")
```

+++

## 7. 典型结果

### 7.1 四大评测面板实测汇总（`enable_thinking=False`，贪心解码）

| 评测面板 | 考察目标 | Base (`no-think`) | **SFT V3 (`ckpt-200`)** | **SFT V3 + 沙盒反馈** |
| :--- | :--- | :---: | :---: | :---: |
| **FoRepBench 568**（双引擎冻结） | 显式运行时报错（严格 / 宽松） | 50.7% / 59.9% | **69.9% / 76.1%**（`0.40s/题`） | **72.4% / 78.5%**（ESR **97.9%**) |
| **FoRepBench 618**（论文同分母） | 公开论文全集参考 Exec Acc | — | **71.3%**（415/582） | **73.2%**（427/583，宽松 79.2%） |
| **Silent Blind 120**（3 表多测） | 静默逻辑错防偶合（Multi-Test） | 40.0%（虚高 -21.7%） | **95.8%**（虚高 **0.0%**) | — |
| **SpreadsheetBench v1 No-Error (188)** | 纯外部无错防过改（3 表固定分母） | 51.6%（原样保持 33.5%） | **84.0%**（原样保持 **75.0%**) | — |
| **SpreadsheetBench v1 Regen (188)** | 纯外部从零写公式（防遗忘） | 16.0%（ESR 81.9%） | **18.1%**（ESR **90.3%**) | — |
| **SpreadsheetBench v1 Repair (53)** | 纯外部复杂多 Sheet 修错（能力边界） | 17.0%（固定分母） | 15.1% | **17.0%**（`v400` 子集 **21.4%**) |

> **Linux A100 + `attn_implementation="eager"` 独立复现校验**：使用本目录精简脚本（`infer.py` + `evaluate.py`，Ubuntu 22.04 + NVIDIA A100 40GB + Node.js v22.22.0 `--permission`）复跑全量面板：`batch_size=1` 与 `batch_size=4` 贪心输出 **4/4 逐字一致**，6 例内置 Demo 达 **6/6**；FoRepBench 568 Pass-1 达严格 **`70.1% (398/568)`** / 宽松 **`76.1% (432/568)`**（Exact Match `50.4%`），开启 `--verified-feedback` 后达严格 **`72.0% (409/568)`** / 宽松 **`78.2% (444/568)`**（Exact Match `52.3%`、ESR `97.7%`）；Silent Blind 120 多测准确率进一步升至 **`97.5% (117/120)`**（Exact Match `88.3%`，执行成功率 `100%`）。同时已在 Linux Node.js v20.19.5（`--experimental-permission`）上通过全部 6 项沙盒单元测试。

### 7.2 关键工程发现与负面消融

1. **为什么单靠 `eval_loss` 选模会翻车（v1 → v2 → v3 迭代复盘）**：
   - v1 训练时同分布 `eval_loss` 下降 92%，但 FoRepBench `#DIV/0!` 反而从 `48.1%` 跌至 `11.3%`，逐题审计定位到 104 例**分母套 `IFERROR` 混接缺陷**（`=B2/IFERROR(B3,0)`，因 `B3=0` 不报错，整式仍除零）以及未指定兜底值的 `0` vs `""` 标签冲突；
   - v2 根治混接缺陷（硬错误 104 → 11），v3 进一步消除 `div0_unspec_zero` 标签噪声、补强直白 `#N/A` 缺失键并采用**两阶段执行准确率选模**，最终 `#DIV/0!` 分母套 guard 降至 **`0`**，`#N/A` 原样照抄从 64 次骤降至 **11 次**（准确率翻倍至 `70.1%`）。
2. **负面消融：V4「先解释再写公式（`Explanation → Formula`）」在 1.3B 小模型上反而变差**：
   - 严格控制变量（100% 复用 V3 零泄漏 1,800/180 数据与相同 LoRA 超参）训练两行解释+公式格式后，FoRepBench 568 严格准确率反降 `69.9% → 68.1%`、FoRepBench 618 降 `71.3% → 67.9%`、Silent 120 降 `95.8% → 90.8%`，且推理延迟暴涨 **~3×**（`0.40s → 1.17s/题`）。逐题抽查发现小模型先写散文解释时一旦出现轻微幻觉就会自回归锁死后续公式，且 75%–80% 的 LoRA 梯度被稀释在散文话术上。因此最终定版 **V3 纯公式直出 + 外部沙盒执行反馈**。
3. **沙盒反馈闭环为何能零回退提分**：Pass-1 仍报错的 43 题中，沙盒把 `#NAME?`/`#REF!` 等真实错误码回传给模型并拦截偷套 `IFERROR` 作弊，单次贪心重试即可救回 14 题（如 `AVG → AVERAGE`、`VLOOKUP` 扩列覆盖返回列），与 4 候选采样打平而成本更低。

+++

## 8. 常见问题、进阶方向与 AI 使用策略报告

### 常见问题与进阶方向

- **大表格（数千行 / 多 Sheet）如何扩展？** [`prompts.py`](prompts.py) 已内置基于坏公式引用的焦点行切片（保留表头、引用行 ±2 邻域与首尾行，跳过稀疏空列）。面向生产级超大工作簿，可进一步结合列级 Schema 摘要或按需查表工具调用。
- **如何突破复杂外部论坛题（`SpreadsheetBench v1 Repair`）？** 当前 V3 的静默训练集来自 4 类基础算子，面对陌生复杂业务公式时倾向保守照抄。后续可扩充 `VLOOKUP` 漏精确匹配参数、`SUMIFS` 参数错位、多分支 `IF` 顺序遮蔽等真实业务静默样本，并对首轮报错或长嵌套公式按需路由至 `enable_thinking=True`。

### AI 使用策略报告（Issue #11 要求）

本项目在工程基建、数据合成与实验归因三个环节系统性地结合了 AI 辅助，同时坚持**以确定性沙盒和实测数据作为唯一裁判**：

1. **编码与数据合成**：使用 AI 编程助手快速搭建并迭代了 Node.js 隔离 HyperFormula 进程池、无泄漏表格序列化、Completion-only LoRA 训练与 65 项单元测试；数据侧使用三家教师模型（`qwen4-max`、`qwen3.7-plus`、`deepseek-flash`）均衡生成 50% 显式报错样本与中文高保真翻译，但**每条合成样本均强制通过沙盒双端真算与静默多表反例校验**，未通过则自动拒收，杜绝凭感觉信任生成数据。
2. **有启发的建议与不靠谱的踩坑**：AI 在定位 `bailing_hybrid` 架构需屏蔽 `token_type_ids`、精确排除稀疏路由专家仅挂载 198 个常激活层，以及对 v1 `#DIV/0!` 掉分做程序化错因归因（揪出 `=B2/IFERROR(B3,0)` 混接 bug）方面极大加速了排障；但 AI 也曾建议模仿原论文直接训练「先输出解释再输出公式」（V4），实测在 1.3B 激活小模型上反而引发自条件幻觉掉分且延迟增加 3×；此外初期还曾提议仅凭 `eval_loss` 选模，实测发现同分布 loss 下降时 OOD 指标可能回退。最终这些决策全部通过严格控制变量的消融实验予以证伪和修正。
