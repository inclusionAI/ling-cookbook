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

- 感谢 [@Zeyu66666](https://github.com/Zeyu66666) 提供此微调用例。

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

# Python 运行报错根因诊断与单行修复：基于云端 T4 4-bit QLoRA 微调 Ling-3.0-tiny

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
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" /></a>
  </td>
</table>

<br><br>

+++

## 1. 这个任务会做什么

在自动化代码修复与单元测试排障场景中，Python 报错堆栈（Traceback）最后一行往往只是异常触发的位置，真正的缺陷常常位于上游的判空条件、字典取值方式或变量作用域声明。直接让未经微调的小参数模型输出修复方案，容易夹带大段解释文本破坏结构化契约，或者直接改写报错行去迎合触发用例而破坏正常分支逻辑。

本教程在关闭思考模式（`enable_thinking=False`）下，基于单张免费 Kaggle / Colab NVIDIA T4（16 GB 显存）对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行 4-bit NF4 QLoRA 微调，让模型接收「带行号的 Python 源码 + 真实运行报错堆栈」，稳定输出包含 5 个固定键的诊断与补丁 JSON：

- 输出规范化的异常类名（10 类常见运行时异常）与 20 类细粒度根因标签（例如区分过滤后空列表除零 `empty_denominator_length` 与局部遮蔽外层常量 `local_shadowing_before_assignment`）。
- 定位真正需要修改的 1 起始源码行号 `faulty_line`（可能位于崩溃行上游），并给出保留原始缩进的单行替换代码 `fixed_line`，交由外部隔离 Python 子进程沙箱替换后运行触发用例与回归断言测试。
- 在作者 40 个未见函数家族共 150 道测试题上，严格 JSON Schema 合规率从基座的 14.67% 升至 96.67%，20 类根因分类宏 F1 从 14.52% 升至 92.19%，隔离沙箱断言通过率（Exec Pass@1）从 32.00%（48/150）提升至 76.67%（115/150）。在 54 题独立云端沙箱复测（30 道未见模板题 + 24 道全新手写业务函数）中，沙箱断言通过率从 22.2% 提升至 81.5%（其中 24 道全新手写函数达 70.8%），根因准确率从 11.1% 升至 90.7%。

![Ling-3.0-tiny Python 运行报错根因诊断与单行修复微调前后评测对比](../../../../../resources/assets/python-traceback-diagnosis/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 本方案限定在「单文件、单行最小补丁」的异常修复范围（覆盖 `KeyError`、`IndexError`、`TypeError`、`ValueError`、`AttributeError`、`ZeroDivisionError`、`UnboundLocalError`、`NameError`、`RecursionError`、`AssertionError` 等 10 类异常下的 20 种典型根因），不适用于跨模块接口重构或多行状态机逻辑改写。
- 评测与在线演示在验证模型输出的 `fixed_line` 时会实际执行补丁代码。生产环境接入自动验证流程时，必须在无网络、受限文件系统与严格超时控制的容器或独立沙箱进程中执行补丁，切勿在宿主机业务进程内直接调用 `exec` 运行模型输出的代码。
- 在 SM75 架构（Tesla T4）上运行 `Ling-3.0-tiny` 时，需显式传入 `attn_implementation="eager"`，并配合 `KdaSafePadCollator` 将训练批次序列长度右侧补齐至不小于 72 且为 8 的整数倍，避免触发 KDA 分块算子在短序列上的形状断言。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 采用 18 层 KDA 线性注意力 + 6 层 MLA 潜注意力 + 23 层 128 专家 MoE 的混合架构（总参 7.9B，激活 1.3B）。为了在单张 16 GB T4 显卡上稳定完成训练并在 8 GB 消费级显卡上支持本地推理，[`scripts/common.py`](scripts/common.py) 与 [`scripts/train_qlora.py`](scripts/train_qlora.py) 做了三项针对性配置：

- 冻结全部 128 路路由专家与门控权重，仅在全部 24 层的注意力投影模块（KDA 层的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，以及 MLA 层的 `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`kv_b_proj`、`dense`，共 102 个模块）上挂载 `r=8, lora_alpha=16` 的 QLoRA，可训练参数共 2,804,736（约 2.80M，权重文件 10.73 MB）。
- 启用 `patch_ling3_fast_lm_head` 按需词表投影补丁，前向计算损失时只对 `labels != -100` 的助手回复位置计算 157,184 词表投影，将峰值已分配显存压低至 6.43 GB（预留显存峰值 10.07 GB）。
- 数据构造脚本 [`scripts/build_dataset.py`](scripts/build_dataset.py) 基于 160 个手写单函数模板家族（100 训练 / 20 验证 / 40 测试），在真实 Python 子进程中执行触发用例捕获原始 Traceback，并通过家族 ID 零交集与剥离标识符后的匿名 AST 语法树零重叠双重校验防止训练测试泄漏。

模型、适配器与数据配置汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 QLoRA 权重包（10.73 MB） | [GitHub Release `ling3-traceback2fix-v1.0`](https://github.com/Zeyu66666/ling-cookbook/releases/tag/ling3-traceback2fix-v1.0) |
| 数据生成与零泄漏校验脚本 | [`scripts/build_dataset.py`](scripts/build_dataset.py)、[`scripts/validate_dataset.py`](scripts/validate_dataset.py) |
| QLoRA 训练配置与评测集 | [`configs/qlora_t4.yaml`](configs/qlora_t4.yaml)、[`data/val.jsonl`](data/val.jsonl)（100 条）、[`data/test.jsonl`](data/test.jsonl)（150 条） |

+++

## 4. 设备要求

| 项目 | 作者原始训练与推理配置 |
| :--- | :--- |
| 训练显卡 | 单张免费 Kaggle / Colab NVIDIA Tesla T4（16 GB 显存，SM75，FP16 计算；峰值已分配显存 6.43 GB，峰值预留 10.07 GB） |
| 推理显卡 | 任意 ≥ 8 GB 显存的 NVIDIA 显卡（如 RTX 4060 / 4060 Ti 8 GB 或云端 T4 / L4），4-bit NF4 加载仅占约 4.6 GB 显存 |
| 训练耗时 | 单张 T4 训练 700 条样本 × 3 轮（共 132 个优化步）约 5.1 小时；单张 L4 / RTX 4090 约 25 至 40 分钟 |
| 软件环境 | Python 3.10+、PyTorch 2.4+、`transformers>=4.57.6`、`peft>=0.18.1`、`bitsandbytes>=0.45.0`、`flash-linear-attention==0.4.2`（见 [`requirements.txt`](requirements.txt)） |

+++

## 5. 任务分析

### 上游缺陷行回溯与单行补丁示例

以下面的延迟均值函数为例，报错堆栈停在第 5 行 `ZeroDivisionError`，但真正的缺陷在于第 3 行判空条件检查了未过滤的原列表 `samples` 而非过滤后的 `valid`：

```text
Numbered Buggy Python Code:
1 | def avg_latency_ms(samples):
2 |     valid = [ms for ms in samples if ms > 0]
3 |     if not samples:
4 |         return 0.0
5 |     return round(sum(valid) / len(valid), 2)

Runtime Traceback:
Traceback (most recent call last):
  File "snippet.py", line 6, in <module>
    assert avg_latency_ms([0, -5]) == 0.0
  File "snippet.py", line 5, in avg_latency_ms
    return round(sum(valid) / len(valid), 2)
ZeroDivisionError: division by zero
```

在未经微调时，基座模型在这个任务上常编造未定义的根因枚举值，并直接把第 5 行改成 `max(1, len(samples))`，导致正常输入 `[10, -5]` 计算出错误均值。微调后的模型回溯定位到第 3 行并保持 4 空格缩进：

```json
{
  "exception_type": "ZeroDivisionError",
  "root_cause": "empty_denominator_length",
  "faulty_line": 3,
  "fixed_line": "    if not valid:",
  "explanation": "Check the filtered list `valid` instead of raw `samples` before dividing by `len(valid)`."
}
```

### 配套源码目录结构

```text
python-traceback-diagnosis/
├── python-traceback-diagnosis-zh.ipynb  # Chinese compiled notebook
├── python-traceback-diagnosis.ipynb     # English compiled notebook
├── requirements.txt                     # Pinned Python dependencies
├── configs/
│   └── qlora_t4.yaml                    # Single-T4 4-bit NF4 QLoRA hyperparameters
├── data/
│   ├── dataset_stats.json               # Split counts and zero-AST-overlap audit summary
│   ├── val.jsonl                        # 100 validation cases (20 unseen function families)
│   └── test.jsonl                       # 150 held-out test cases (40 unseen function families)
├── scripts/
│   ├── common.py                        # Taxonomy, prompt template, FastLMHead & subprocess sandbox
│   ├── family_schema.py                 # Function family specification dataclass
│   ├── families_*.py                    # 160 handwritten bug families across 10 exception types
│   ├── build_dataset.py                 # Deterministic 700/100/150 builder with live traceback capture
│   ├── validate_dataset.py              # Family-disjoint & normalized AST skeleton overlap checker
│   ├── train_qlora.py                   # Completion-only 4-bit QLoRA trainer with KdaSafePadCollator
│   ├── evaluate.py                      # Base vs QLoRA evaluator with parallel sandbox unit tests
│   └── infer_demo.py                    # Standalone 4-bit GPU inference & live sandbox patch demo
├── tests/
│   └── test_pipeline.py                 # Offline CPU unit tests for schema, patching, and splits
└── results/
    ├── train_summary.json               # Kaggle T4 training telemetry and peak VRAM stats
    ├── train_log_history.json           # Step-by-step training and validation loss curve
    └── eval_results.json                # 150-case Base vs QLoRA per-exception metrics
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/python-traceback-diagnosis/` 目录下执行。

### 步骤 1：重建训练集并运行零 GPU 离线管道自检

仓库已随附 `data/val.jsonl`（100 条）与 `data/test.jsonl`（150 条）。在任意 CPU 环境运行 `build_dataset.py` 即可在数秒内确定性生成 `data/train.jsonl`（700 条），并校验训练、验证、测试三折之间的匿名 AST 骨架零重叠：

```{code-cell} ipython3
%%bash
# Deterministically build data/train.jsonl (700 cases) and run AST zero-leakage checks on CPU
python3 scripts/build_dataset.py
python3 scripts/validate_dataset.py
python3 -m unittest discover -s tests -v
```

### 步骤 2：在单张 T4 / L4 GPU 上启动 4-bit QLoRA 微调

在安装好 GPU 依赖后，运行 `scripts/train_qlora.py` 启动 3 轮只算回复区间损失的 QLoRA 微调：

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU instance: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Launch single-GPU 4-bit NF4 QLoRA fine-tuning (peak ~10.1 GB reserved VRAM on T4)
# python3 scripts/train_qlora.py --config configs/qlora_t4.yaml
```

### 步骤 3：下载公开 QLoRA 权重运行自动化沙箱评测与单次推理示例

从 GitHub Release 下载作者发布的 `ling3-traceback2fix-v1.0` 适配器权重后，可调用 `evaluate.py` 在 150 道测试题上复现 Base 与 QLoRA 沙箱对比，或运行 `infer_demo.py` 查看 3 个典型报错函数的实时修复与断言验证：

```{code-cell} ipython3
%%bash
# Download published QLoRA adapter and run live sandbox inference demo on GPU
# curl -fL -o traceback2fix-adapter.zip \
#   https://github.com/Zeyu66666/ling-cookbook/releases/download/ling3-traceback2fix-v1.0/ling3-traceback2fix-qlora-adapter.zip
# unzip -q traceback2fix-adapter.zip -d ./published_adapter
# python3 scripts/infer_demo.py --adapter ./published_adapter
# python3 scripts/evaluate.py --adapter ./published_adapter --test-file data/test.jsonl
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_results.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "python-traceback-diagnosis"
    if cand.exists():
        root = cand

res = json.loads((root / "results" / "eval_results.json").read_text(encoding="utf-8"))
for split_key in ("base", "qlora"):
    if split_key in res:
        m = res[split_key]["metrics"]
        print(
            f"{m['eval_name']:14s} | Schema: {m['schema_compliance_rate']:.2%} "
            f"| RootCause Macro-F1: {m['root_cause_macro_f1']:.2%} "
            f"| Line Acc: {m['faulty_line_accuracy']:.2%} "
            f"| Exec Pass@1: {m['exec_pass_at_1']:.2%}"
        )
```

+++

## 7. 典型结果

### 54 题独立云端沙箱复测结果（30 留出未见模板 + 24 全新手写业务函数）

在独立 Colab T4 环境加载公开权重，对 30 道留出测试题与 24 道完全脱离原数据生成器的手写 Python 报错函数（含正则解析、滑动窗口边界、嵌套配置合并、浮点容差断言等）运行子进程沙箱检验：

| 评测指标 | 微调前基座（4-bit NF4） | 微调后（QLoRA r=8） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 严格 5 字段 JSON 与单行补丁合格率（54 题） | 64.8% | 98.1% | +33.3 pp |
| 20 类细粒度根因分类准确率（54 题） | 11.1% | 90.7% | +79.6 pp |
| 需修改源码行号精确定位率（54 题） | 37.0% | 88.9% | +51.9 pp |
| 子进程沙箱断言通过率 Exec Pass@1（全量 54 题） | 22.2%（12/54） | 81.5%（44/54） | +59.3 pp |
| 子进程沙箱断言通过率（30 道留出未见模板） | 23.3%（7/30） | 90.0%（27/30） | +66.7 pp |
| 子进程沙箱断言通过率（24 道全新手写函数） | 20.8%（5/24） | 70.8%（17/24） | +50.0 pp |

### 作者 150 题完整未见家族基准结果

| 指标（150 题，覆盖 10 类异常 × 40 个未见函数家族） | 微调前基座 | 微调后 QLoRA | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 严格 JSON Schema 合规率 | 14.67%（22/150） | 96.67%（145/150） | +82.00 pp |
| 20 类细粒度根因准确率 / 宏 F1 | 14.00% / 14.52% | 92.00% / 92.19% | +77.67 pp（宏 F1） |
| 缺陷行精确定位率（`faulty_line`） | 52.00%（78/150） | 85.33%（128/150） | +33.33 pp |
| 隔离沙箱隐藏单测通过率（Exec Pass@1） | 32.00%（48/150） | 76.67%（115/150） | +44.67 pp |

+++

## 8. 常见问题与进阶方向

### 消费级 8 GB 显卡与更快训练配置

1. 8 GB 消费级显卡本地推理（如 RTX 4060 / 4060 Ti 8 GB）
   - `scripts/infer_demo.py` 内置了 `--max-gpu-mib 7200` 显存上限配置，4-bit NF4 权重加载后常驻显存约 4.6 GB，可直接在本机离线运行诊断与沙箱回归测试。
2. 在 Ampere / Ada 24 GB 显卡上加速训练（如 L4 / RTX 3090 / 4090）
   - `configs/qlora_t4.yaml` 中 `compute_dtype: auto` 会自动在 SM80+ 显卡切换至原生 BF16 计算并启用 Triton KDA 算子；可将 `per_device_train_batch_size` 调至 `4`、`gradient_accumulation_steps` 调至 `4`，3 轮训练时间可由 T4 上的 5.1 小时缩短至约 25 分钟。

### 常见报错排查与进阶方向

- KDA 短序列维度断言错误：当单个批次最大长度不足 65 tokens 时，KDA 分块训练模式会触发形状报错；请保留 `train_qlora.py` 中的 `KdaSafePadCollator`（自动补齐至至少 72 tokens 且对齐 8 的倍数）。
- 缩进丢失导致 `IndentationError`：替换原文件指定行时切勿对 `fixed_line` 调用 `.strip()`，应使用 `scripts/common.py` 中的 `apply_single_line_patch` 原样保留模型生成的左侧缩进空格。
- 进阶扩展方向：当前单行补丁在需要同时修改函数签名与调用点的多行缺陷上无法覆盖，后续可将输出契约扩展为限制在 3 至 5 行内的最小 Unified Diff 块，并结合沙箱单测通过信号做 GRPO 强化后训练。
