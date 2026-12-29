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

- 感谢 [@ljh136123](https://github.com/ljh136123) 提供此微调用例。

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

# 光传输网多轮受控工具巡检：顶部注意力层 QLoRA 微调 Ling-3.0-tiny 与规则基线对照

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

在多步只读工具调用（Multi-Turn Tool-Calling）研究中，未微调的小参数模型经常暴露两类典型行为失误：一是强烈的「列表首行位置偏置」，当监控工具返回多行记录且第 1 行带有显眼告警字样但数值未达阈值、真正超阈值的静默异常排在第 2 或第 3 行时，基座模型极易盲目围绕第 1 行调用后续工具；二是尚未调齐链路拓扑与上下游功率证据便提前输出最终结论。

本参考教程基于北京邮电大学公开的 ROADM 光传输网实验台衰减故障实测数据集，在关闭思考模式（`enable_thinking=False`）下对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行顶部 12 层注意力 QLoRA 微调，演示如何纠正多轮工具调用中的位置偏置与跳步结案：

- 模型按顺序与 3 个只读遥测查询工具交互（先查接收光功率变化表，筛选下降幅度 `>= 10.0 dB` 的目标端口，再查该端口所属物理拓扑连接与两端实时光功率），最后输出带证据字段校验的结构化巡检结论。
- 在作者留出的物理拓扑 3（8 个光通道共 288 个衰减步）回放评测中，端到端证据链通过率从基座的 18.40%（53/288）升至 97.92%（282/288），其中需跳过首行干扰的样本从 0/13 升至 13/13。在 56 轮独立云端多步会话复测（30 轮留出 ROADM 拓扑 + 26 轮合成非首行异常与 `9.95 dB` 临界边界会话）中，证据链总通过率从 3.6%（2/56）升至 85.7%（48/56），其中 26 轮非首行与临界合成集达 96.2%（25/26）。

![Ling-3.0-tiny 光传输网多轮受控工具巡检微调前后与确定性代码基线对比](../../../../../../resources/assets/optical-inspection-tool-lora/evaluation-before-after-zh.png)

+++

## 2. 注意事项（工程选型客观评价）

- 把本教程放入 `more-recipes` 二级参考目录，是为了向读者传递一条清晰的工程选型原则：当输入已经是字段完全固定的结构化遥测表、判断阈值明确固定（如 `delta_db >= 10.0`）且后续工具调用顺序完全确定时，生产系统应当直接编写普通确定性代码，而不应部署大语言模型。
- 在完全相同的 56 轮云端复测会话上，一段 15 行的确定性 Python 函数通过率为 100.0%（56/56）、CPU 单会话平均耗时仅 0.0028 毫秒；而 4-bit NF4 微调模型通过率为 85.7%（48/56）、T4 GPU 单会话平均耗时 5,445 毫秒。
- 因此，本用例的真正参考价值不在于替代固定阈值监控脚本，而在于提供一套干净、可复现的「MoE 路由专家 4-bit 打包加速 + 消除多轮工具列表首行位置偏置 + 外部证据链状态机校验」实验方法论；只有当上游输入包含非结构化运维工单描述、跨厂商异构日志或开放式排障意图时，才适合引入微调模型作为工具路由层。

+++

## 3. 模型与微调框架介绍

作者在 [`recipe/experts.py`](recipe/experts.py)、[`recipe/runtime.py`](recipe/runtime.py) 与 [`rx/train.py`](rx/train.py) 中针对 `Ling-3.0-tiny` 的 128 专家 MoE 架构实现了一套高效的单卡混合精度训练方案：

- 将 23 层 MoE 中全部冻结的 128 个路由专家权重打包为紧凑 NF4 格式并配合自定义分组矩阵乘算子，同时保持其余主干非专家模块为原生 BF16，使单张 RTX 4090 D（24 GB）在 7.7 分钟内即可跑完 2 轮共 624 步训练（峰值已分配显存 15.45 GiB）。
- 仅在模型顶部 12 层（第 12 至 23 层）挂载 45 个注意力投影 LoRA 模块（`r=16, lora_alpha=32`，可训练参数 2,617,344，约 2.62M，权重包 9.23 MB），不触碰任何路由门控。
- 显式启用 `attn_implementation="eager"`，并在训练数据构造（[`rx/positions.py`](rx/positions.py)、[`rx/augment.py`](rx/augment.py)）中对异常端口在返回表格中的行位置做均匀随机置换，专门打破模型只盯第 1 行的捷径偏好。

公开模型、回放包与上游物理实验台数据如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调权重与评测回放包（v3.0.2） | [GitHub Release `ling-optical-inspection-v3.0.2`](https://github.com/ljh136123/ling-cookbook/releases/tag/ling-optical-inspection-v3.0.2) |
| 上游 ROADM 光网络故障实测数据集 | [shengnanli1996/optical-network-fault-dataset `v1.0.0`](https://github.com/shengnanli1996/optical-network-fault-dataset/releases/tag/v1.0.0) |
| SHA-256 资产清单与自动拉取器 | [`assets.json`](assets.json)、[`hydrate.py`](hydrate.py) |

+++

## 4. 设备要求

| 项目 | 作者原始训练与云端复测配置 |
| :--- | :--- |
| 训练显卡 | 单张 NVIDIA RTX 4090 D（24 GB 显存，NF4 专家打包 + BF16 主干，624 步耗时 7.7 分钟，峰值已分配显存 15.45 GiB） |
| 云端轻量推理 | 单张免费 Colab / Kaggle T4（15 GB，标准 `Transformers + PEFT + bitsandbytes` 4-bit NF4 加载占约 4.7 GB 显存） |
| 软件环境 | Python 3.11+、PyTorch 2.6+、`transformers==4.57.6`、`peft==0.18.1`、`bitsandbytes>=0.45.0`（见 [`requirements-gpu.txt`](requirements-gpu.txt)） |

+++

## 5. 任务分析

### 跳过排头低幅度告警、定位第 3 行静默劣化端口的多步交互示例

在首轮工具返回中，第 0 行带有显眼的 `LOS_WARN` 告警标签但功率仅下降 `3.6 dB`（未达 `10.0 dB` 复测线），第 1 行处于 `9.95 dB` 临界值以下，真正需要发起拓扑与两端功率复核的是第 2 行静默下降 `11.4 dB` 的 `N5-P1`：

```text
Turn 1 Tool Output (query_rx_changes):
  row 0: node=N1, port=P2, delta_db=-3.60, active_alarm=LOS_WARN
  row 1: node=N2, port=P4, delta_db=-9.95, active_alarm=NONE
  row 2: node=N5, port=P1, delta_db=-11.40, active_alarm=NONE
```

在未经微调时，基座模型在这个任务上被第 0 行的告警词吸引，第 2 步错误调用 `query_topology(node="N1", port="P2")` 导致证据链校验失败。微调后的模型跳过前两行干扰，依次查清 `N5-P1` 的上下游连接与实时光功率，最后提交与工具返回逐项对齐的结论 JSON。

### 配套源码目录结构

```text
optical-inspection-tool-lora/
├── optical-inspection-tool-lora-zh.ipynb  # Chinese compiled notebook
├── optical-inspection-tool-lora.ipynb     # English compiled notebook
├── requirements-gpu.txt                   # GPU package dependencies
├── assets.json                            # SHA-256 manifest for release weights & replay data
├── hydrate.py                             # Verified downloader for v3.0.2 data & adapter bundles
├── rebuild.py                             # Raw ROADM telemetry converter & split builder
├── run.sh                                 # Reproducible offline environment wrapper
├── test_setup.py                          # Zero-GPU offline setup & manifest integrity test
├── pair_score.py                          # Paired episode comparison scorer
├── hf_inference.py                        # Standard Hugging Face PEFT inference entry
├── recipe/
│   ├── experts.py                         # Packed NF4 routed-expert MoE memory reducer
│   ├── runtime.py                         # Eager causal attention & 192-dim padded SDPA helper
│   ├── decode.py                          # Constrained multi-turn tool-call loop driver
│   └── model_files.py                     # Base model file digest verifier
└── rx/
    ├── tools.py                           # Read-only optical telemetry & topology tool handlers
    ├── positions.py                       # Row-order permutation builder to eliminate row-0 bias
    ├── augment.py                         # Boundary & no-action negative episode synthesizer
    ├── train.py                           # Top-12-layer attention QLoRA training loop
    ├── eval.py                            # Multi-turn replay evaluator
    ├── score.py                           # Deterministic evidence-chain & field verifier
    └── test_workflow.py                   # Offline CPU unit tests for tool state & scoring
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/more-recipes/optical-inspection-tool-lora/` 目录下执行。

### 步骤 1：在纯 CPU 上运行工具状态机与证据链评分器单元测试

无需 GPU 或下载模型权重，直接运行 `test_setup.py` 与 `rx/test_workflow.py` 校验多轮工具协议、行顺序置换与证据链判定逻辑：

```{code-cell} ipython3
%%bash
# Run offline CPU unit tests for asset digests, read-only tool handlers, and evidence-chain scoring
python3 -m unittest test_setup.py rx/test_workflow.py -v
```

### 步骤 2：拉取带 SHA-256 校验的 v3.0.2 回放数据包与公开 LoRA 权重

运行 `hydrate.py` 自动从 GitHub Release 拉取并按 `assets.json` 中的 SHA-256 指纹解压实验回放集与 9.23 MB 适配器权重：

```{code-cell} ipython3
%%bash
# Download and SHA-256-verify the v3.0.2 optical telemetry episodes and published LoRA adapter
# python3 hydrate.py
```

### 步骤 3：在 GPU 上复现多轮巡检推理或启动顶部 12 层 QLoRA 训练

准备好 `Ling-3.0-tiny` 本地目录并设置 `LING_HOME` 后，可通过 `hf_inference.py` / `rx/eval.py` 执行多轮工具回放，或调用 `rx/train.py` 重新训练：

```{code-cell} ipython3
%%bash
# Optional on a 16GB-24GB GPU machine: run multi-turn inspection inference or top-12-layer training
# pip install -q -r requirements-gpu.txt
# export LING_HOME=/path/to/Ling-3.0-tiny
# bash run.sh hf_inference.py
# bash run.sh -m rx.train
```

+++

## 7. 典型结果

### 56 轮独立云端多步会话复测与 15 行确定性 Python 代码客观对照

在独立 Colab T4（4-bit NF4）环境下对 30 轮留出 ROADM 拓扑会话与 26 轮合成非首行异常 / `9.95 dB` 临界边界会话运行完整多步工具交互，并同步与 15 行确定性 Python 巡检函数对比：

| 方案与评测子集 | 微调前基座（4-bit NF4） | 微调后（顶部 12 层 QLoRA） | 对照：15 行确定性 Python 代码 |
| :--- | :---: | :---: | :---: |
| 全量 56 轮会话证据链总通过率 | 3.6%（2/56） | 85.7%（48/56） | 100.0%（56/56） |
| 留出 ROADM 物理拓扑会话通过率（30 轮） | 3.3%（1/30） | 76.7%（23/30） | 100.0%（30/30） |
| 合成非首行异常与 `9.95 dB` 临界集通过率（26 轮） | 3.8%（1/26） | 96.2%（25/26） | 100.0%（26/26） |
| 单轮多步会话平均端到端耗时 | ~4,900 ms（T4 GPU） | 5,445 ms（T4 GPU） | 0.0028 ms（单核 CPU） |

### 作者原生 BF16 主干 + NF4 专家环境全量拓扑 3 回放结果（288 步）

| 指标（独立物理拓扑 3，共 8 通道 288 个衰减步） | 微调前原生基座 | 微调后 LoRA（v3.0.2） |
| :--- | :---: | :---: |
| 288 步端到端证据链校验总通过率 | 18.40%（53/288） | 97.92%（282/288） |
| 首行未达阈值、需跳过首行定位后排端口（13 步） | 0.00%（0/13） | 100.00%（13/13） |
| 全部端口均未超阈值、应直接结案不误报（152 步） | 误报 73/152（通过 51.97%） | 误报 3/152（通过 98.03%） |

（注：云端 T4 复测在留出 30 轮上为 76.7%，与作者 24 GB 卡原生 BF16 主干的 97.92% 之间的差距主要来自全模型 4-bit NF4 量化在极相近数值比较上的轻微精度损失。）

+++

## 8. 常见问题与进阶方向

### 轻量级显卡适配与真正适合引入 LLM 的混合架构方向

1. 在 15 GB 免费 T4 与 24 GB 单卡之间的精度权衡
   - `hf_inference.py` 支持直接用标准 `BitsAndBytesConfig(load_in_4bit=True)` 在 15 GB 免费 T4 上加载该适配器；若需要复现作者 97.9% 的临界数值区分精度，推荐使用 24 GB 显卡配合 `recipe/experts.py`（仅量化冻结专家、保持注意力主干为 BF16）。
2. 生产架构融合建议（自然语言意图解析 + 确定性规则执行）
   - 在真实网管运维系统中，推荐把「固定阈值筛选与固定拓扑遍历」保留在 0.003 ms 的确定性 Python 代码内执行，仅把微调后的 `Ling-3.0-tiny` 用于解析值班工程师的自然语言排障提问、关联非结构化割接公告与生成可读性巡检摘要。
