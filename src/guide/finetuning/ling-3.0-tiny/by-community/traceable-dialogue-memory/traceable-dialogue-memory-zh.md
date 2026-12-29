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

- 感谢 [@QuantumHW](https://github.com/QuantumHW) 提供此微调用例。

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

# 可追溯的对话记忆更新引擎：单卡 QLoRA 微调 Ling-3.0-tiny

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

在中文个人助手的长期记忆写入阶段，系统每次在对话结束后需要将「近期多轮对话」与「该主题下已有的旧记忆」传给后台更新模块，由模块判断是否修改记忆库、如何修改，并将每条变更关联到具体的用户原话消息 ID。这个微调任务面向这一结构化写入环节，在关闭思考模式（`enable_thinking=False`）下对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 进行单卡 NF4 4-bit QLoRA 微调，让模型完成三项工作：

- 仅输出符合固定 Schema 的 JSON 变更提案，而不输出自然语言闲聊；实际记忆库状态更新交给确定性脚本 `memory.py` 先校验再执行。
- 区分长期事实（`durable`）与带起止日期的临时例外（`interval`），当用户声明仅本周或下周临时变动时新增区间例外并保留原有长期记录，同时在 `evidence_ids` 中精确绑定支撑变动的用户原话 ID。
- 面对重复确认、反事实假设、第三方转述、助手单方猜测或用户明确待定的情况，克制输出 `noop` 或 `defer`，避免误覆写已有长期记忆。

作者在单张 RTX 4090（24 GB）上完成 400 步 NF4 QLoRA 微调（训练峰值预留显存 10.67 GiB，适配器权重 10.7 MiB）。在 450 题留出测试集（覆盖 18 个训练未见主题）上，应用提案后的记忆状态准确率从 8.0% 提升至 80.0%，严格 JSON 与 Schema 通过率从 13.8% 提升至 99.8%，50 组 5 轮连续回放的状态查询准确率从 14.0% 提升至 81.4%。

![Ling-3.0-tiny 可追溯对话记忆更新微调前后评测对比](../../../../../resources/assets/traceable-dialogue-memory/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- NF4 推理延迟与跨精度挂载的权衡需要提前了解。作者在实测中发现 `Ling-3.0-tiny` 在 NF4 4-bit 量化下开启 `use_cache=True` 会出现增量 logit 漂移，因此在 `model_runtime.py` 中强制使用 `use_cache=False`。这一设置保证了 99.8% 的格式合法率，但由于 NF4 每步需反量化全部 2,944 个 MoE 路由专家矩阵并重算完整前缀，在单卡 NVIDIA L4 上单条 40 至 137 tokens 的提案推理耗时达到 101 至 345 秒，仅适合离线批量评测而非在线交互服务。反之，若直接将这份 NF4 训练的 QLoRA 适配器挂载到原生 BF16 底座（配合 FusedMoE 与 `use_cache=True`），单请求耗时可降至 1 至 8 秒，但因 QLoRA 量化残差偏移会在约 18% 的样本上触发字段键遗漏。若面向在线低延迟服务，建议参考第 8 节改用原生 BF16 LoRA 重训。
- 跨月、跨年边界或变体槽位名下的周区间日历推算仍存在误差。独立合成压力测表明，当对话时间戳落在周中且涉及跨月/跨年日期，或槽位名偏离训练中常见的「……日期」后缀时，小参数模型容易把半开周区间（周一至下周一）算偏 1 天或 1 周。在生产环境中，更稳妥的工程做法是让模型输出相对时间语义，把具体 ISO 日期换算交给后端确定性代码完成。
- 仓库 `results/independent-comparison.json` 中 `acceptance_met` 显示为 `false`，这是 `evaluate.py` 的统计口径所致，而非微调后误改率恶化。具体原因是当输出解析失败时，`evaluate.py` 会将该题记为 `unsupported = 0`；基座模型有 86.2% 的题目解析失败，拉低了以 450 题为分母的表面比率（8.44%）。若仅统计格式合法的输出，无依据变更率实际上由基座的 61.3%（38/62）降至微调后的 18.0%（81/449）。
- 训练与评测数据全部为中文虚构对话，不涉及真实用户隐私；落地接入个人助手时，仍应保留 `memory.py` 式的确定性 Schema 校验与人工审阅预览机制，避免把未经校验的模型输出直接写入持久化数据库。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数量 7.9B、单 token 激活 1.3B，由 1 层稠密 MLP、23 层 MoE（128 路路由专家 Top-8 激活加 1 路共享专家）以及混合注意力（18 层 KDA 线性注意力与 6 层 MLA 潜注意力）组成。本教程使用 `Transformers + PEFT + bitsandbytes` 执行 4-bit NF4 双量化 QLoRA 监督微调：

- 目标模块严格限定为 102 个注意力投影层：全部 18 层 KDA 的 `q_proj`、`k_proj`、`v_proj`、`o_proj`（共 72 个模块）以及全部 6 层 MLA 的 `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`kv_b_proj`、`dense`（共 30 个模块）。
- 全部 128 路路由专家与路由门控权重均保持冻结，不挂载 LoRA，避免小样本微调扰动 MoE 路由分配。
- 适配器配置为 `rank=8`、`alpha=16`、`dropout=0.0`，总可训练参数 2,804,736（约 2.80M），导出权重体积 10.7 MiB（11,246,024 字节）。训练损失仅计算助手 JSON 回复与结束标记，并对输入提示词部分做掩码。

公开资产采用 MIT 协议，在 Hugging Face 与 ModelScope 双平台同步，文件 SHA-256 一致：

| 资产 | Hugging Face（固定版本） | ModelScope（国内镜像） |
| :--- | :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | [inclusionAI/Ling-3.0-tiny](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| LoRA Adapter（10.7 MiB） | [CullenYap/traceable-dialogue-memory-adapter](https://huggingface.co/CullenYap/traceable-dialogue-memory-adapter)（`3628713e`） | [QuantumCloud/traceable-dialogue-memory-adapter](https://modelscope.cn/models/QuantumCloud/traceable-dialogue-memory-adapter) |
| 中文对话数据集与原始预测 | [CullenYap/traceable-dialogue-memory-zh](https://huggingface.co/datasets/CullenYap/traceable-dialogue-memory-zh)（`bd753aea`） | [QuantumCloud/traceable-dialogue-memory-zh](https://modelscope.cn/datasets/QuantumCloud/traceable-dialogue-memory-zh) |

+++

## 4. 设备要求

| 项目 | 配置与实测信息 |
| :--- | :--- |
| 显卡 | 单张 NVIDIA RTX 4090（24 GB），亦可在单张 NVIDIA L4（22 GB）等 16 GB 以上显卡复现 |
| 显存占用 | NF4 4-bit 推理静态占用约 4.5 GiB；QLoRA 训练峰值分配显存 7.44 GiB，CUDA 峰值预留显存 10.67 GiB |
| 耗时参考 | 400 步（2 epochs，`max_length=1024`，梯度累积 8）在单卡 RTX 4090 上耗时约 3.1 小时（11,154.6 秒） |
| 软件环境 | Linux x86-64、Python 3.11、PyTorch 2.7.1（CUDA 12.6 wheel）、`transformers==4.57.6`、`peft==0.18.1`、`bitsandbytes==0.49.2`（完整锁定清单见 [`requirements.lock.txt`](requirements.lock.txt)） |

表格中的配置是作者原始实验环境配置。如果你希望在显存更小的消费级 GPU 或云端 Colab 上体验推理与微调，可以参考最后一节的「轻量级设备要求与加速部署建议」。

+++

## 5. 任务分析

### 数据集拆分与覆盖范围

数据集包含 4 个部分，留出测试集覆盖 18 个训练中未出现的新主题，并通过 `data/manifest.json` 的 SHA-256 校验值确保复训与评测使用同一份数据：

| 数据子集 | 规模 | 用途 |
| :--- | ---: | :--- |
| 训练集 (`train.jsonl`) | 1,600 条 | 学习从中文对话生成可追溯的结构化记忆提案 |
| 验证集 (`dev.jsonl`) | 250 条 | 按验证损失挑选最优检查点（第 400 步验证损失 0.00983） |
| 留出测试集 (`test.jsonl`) | 450 条 | 覆盖 16 种 `case_type`，在相同基座上对比启停 LoRA 的效果 |
| 连续回放集 (`replay.jsonl`) | 50 组 × 5 轮 | 每轮将应用后的记忆传入下一轮，查询预设日期的有效记忆值（共 500 探针） |

### 输入输出与状态流转示例

以内置示例 [`examples/temporary.json`](examples/temporary.json) 为例，输入包含主题、带消息 ID 与时间戳的新对话 `messages`，以及当前已存的 `memories`：

```json
{
  "topic": "晨间签到日期",
  "timezone": "Asia/Shanghai",
  "messages": [
    {"id": "ctx-01", "role": "assistant", "text": "晨间签到这次也放周六？", "timestamp": "2027-08-06T09:00:00+08:00"},
    {"id": "u178", "role": "user", "text": "这周得提前到周五签到，但只提前这一次，下周起照常周六。", "timestamp": "2027-08-06T09:01:00+08:00"}
  ],
  "memories": [
    {"id": "m50", "slot": "晨间签到日期", "value": "周六", "scope": "durable", "valid_from": null, "valid_until": null}
  ]
}
```

在未经微调时，基座模型在这个任务上容易直接发出 `update` 将长期记录 `m50` 改写为 `interval`，或给 `durable` 记忆违规写入生效日期。经过微调后，模型输出可追溯的新增提案（完整输出见 [`examples/temporary.output.json`](examples/temporary.output.json)）：

```json
{
  "status": "propose",
  "operations": [
    {
      "kind": "add",
      "reason": "temporary_exception",
      "target_id": "m50",
      "evidence_ids": ["u178"],
      "memory": {
        "slot": "晨间签到日期",
        "value": "周五",
        "scope": "interval",
        "valid_from": "2027-08-02",
        "valid_until": "2027-08-09"
      }
    }
  ]
}
```

`memory.py` 校验通过并应用后，原有长期条目 `m50`（周六）完好保留，同时新增 `2027-08-02` 至 `2027-08-09`（不含 9 日）的临时例外（周五），并将该改动关联回 `u178` 原文。若遇到重复确认、假设讨论、第三方转述或助手单方猜测，模型输出 `{"operations":[],"status":"noop"}`；若用户尚未决定，则输出 `{"operations":[],"status":"defer"}`。

### 配套源码目录结构

```text
traceable-dialogue-memory/
├── traceable-dialogue-memory-zh.ipynb   # Chinese compiled notebook
├── traceable-dialogue-memory.ipynb      # English compiled notebook
├── recipe.py                            # Asset fetch, SHA-256 verify, train & rescore CLI
├── memory.py                            # Prompt template, strict schema validator & state applier
├── data.py                              # Synthetic dataset utilities and row loaders
├── model_runtime.py                     # Transformers + PEFT NF4 runtime and GPU watch guard
├── train.py                             # QLoRA SFT training script (completion-only loss)
├── evaluate.py                          # Single-turn infer, batch eval, multi-turn replay & compare
├── gpu.sh                               # Exclusive GPU flock wrapper
├── project-env.sh                       # Offline cache paths and environment isolation
├── training-config.json                 # Hyperparameters and pinned asset SHA-256 digests
├── model-files.json                     # Official Ling-3.0-tiny snapshot file checksums
├── requirements.lock.txt                # Locked Python package versions
├── examples/                            # Sample inputs and reference outputs (temporary/correction/no-change)
└── results/                             # Reference test, replay, protocol and training metrics
```

+++

## 6. 操作步骤

以下命令均在 `guide/finetuning/ling-3.0-tiny/by-community/traceable-dialogue-memory/` 目录下执行。

### 步骤 1：创建虚拟环境并安装锁定依赖

```{code-cell} ipython3
%%bash
# Create Python 3.11 virtual environment and install pinned CUDA 12.6 dependencies
python3.11 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.lock.txt
```

### 步骤 2：拉取底座模型与公开微调资产并校验 SHA-256

`recipe.py` 会自动核对基座权重清单 [`model-files.json`](model-files.json) 以及数据集与 LoRA 适配器的 SHA-256 摘要，确保复现输入完全一致。若本地已有 `Ling-3.0-tiny` 快照，可放置于 `models/Ling-3.0-tiny/` 后直接运行 `verify-model`。

```{code-cell} ipython3
%%bash
# Download and verify the official Ling-3.0-tiny snapshot (ModelScope by default)
.venv/bin/python recipe.py fetch-model

# Fetch pinned LoRA adapter, dataset, and reference traces from Hugging Face
.venv/bin/python recipe.py fetch-assets --assets assets

# Alternative: fetch the identical SHA-256 verified assets from ModelScope mirror
# .venv/bin/python recipe.py fetch-assets --assets assets --source modelscope
```

### 步骤 3：体验单次可追溯记忆更新推理

`evaluate.py infer` 会在输入副本上模拟应用模型提案，并排打印变更前记忆、结构化提案、变更后状态与原话证据，可依次运行 `examples/temporary.json`、`examples/correction.json` 与 `examples/no-change.json`：

```{code-cell} ipython3
%%bash
# Run single-case traceable inference on the temporary exception example
bash gpu.sh .venv/bin/python evaluate.py infer \
  --adapter assets/adapter \
  --input examples/temporary.json
```

### 步骤 4：零显存重算公开预测指标或重跑完整评测

如果只需在 CPU 上验证作者发布的 450 题原始预测轨迹与评分逻辑，可直接执行 `recipe.py score`；若需要在 GPU 上完整重跑 450 题留出测试与 50 组连续回放，可执行后续命令（注意 NF4 `use_cache=False` 全量重跑耗时较长）：

```{code-cell} ipython3
%%bash
# Rescore published 450-case base and adapter predictions on CPU
.venv/bin/python recipe.py score --assets assets
```

```{code-cell} ipython3
%%bash
# Optional: regenerate 450-case test traces and compare base vs adapter on GPU
bash gpu.sh .venv/bin/python evaluate.py evaluate \
  --data assets/data/test.jsonl \
  --traces runs/base.jsonl \
  --output runs/base.json

bash gpu.sh .venv/bin/python evaluate.py evaluate \
  --adapter assets/adapter \
  --data assets/data/test.jsonl \
  --traces runs/adapter.jsonl \
  --output runs/adapter.json

.venv/bin/python evaluate.py compare --base runs/base.json --adapter runs/adapter.json

# Optional: rerun 50-chain 5-turn multi-turn replay evaluation
bash gpu.sh .venv/bin/python evaluate.py replay \
  --data assets/data/replay.jsonl \
  --traces runs/replay-adapter.jsonl
```

### 步骤 5：从头复现 400 步 QLoRA 训练

`recipe.py train` 会在启动 `train.py` 前再次校验数据清单摘要，并按 [`training-config.json`](training-config.json) 启动 2 轮（400 步）NF4 QLoRA 训练，每 25 步保存检查点并按验证集损失选出最佳适配器：

```{code-cell} ipython3
%%bash
# Verify data manifest and reproduce 400-step NF4 QLoRA training
.venv/bin/python recipe.py train --assets assets --output runs/recipe-train
```

+++

## 7. 典型结果

### 7.1 作者 450 题留出测试与 50 组连续回放（NF4 4-bit，`use_cache=False`）

两组评测共用同一套 NF4 底座、提示词模板与贪心解码配置（原始汇总见 [`results/independent-comparison.json`](results/independent-comparison.json) 与 [`results/replay-comparison.json`](results/replay-comparison.json)）：

| 指标 | 原生基座 (NF4) | 加载 LoRA Adapter (NF4) | 变化 |
| :--- | ---: | ---: | ---: |
| 应用建议后的记忆状态准确率（450 题） | 8.0%（36/450） | 80.0%（360/450） | +72.0 pp |
| 变更状态与操作集合精确匹配（450 题） | 5.3%（24/450） | 79.6%（358/450） | +74.2 pp |
| 严格 JSON 与 Schema 校验通过率（450 题） | 13.8%（62/450） | 99.8%（449/450） | +86.0 pp |
| 正确操作的原话证据 ID 精确召回（312 操作） | 7.7%（24/312） | 68.3%（213/312） | +60.6 pp |
| 有效 JSON 输出中的无依据变更率（越低越好） | 61.3%（38/62） | 18.0%（81/449） | -43.3 pp |
| 50 组 5 轮连续回放状态查询准确率（500 探针） | 14.0%（70/500） | 81.4%（407/500） | +67.4 pp |
| 连续回放中 5 轮全部命中的对话链数（50 组） | 0/50 | 22/50 | +22 组 |

### 7.2 独立零重合实测与 4 种推理模式消融（NVIDIA L4）

我们在单张 NVIDIA L4（22.0 GB）上除验证权重张量指纹（102 个注意力模块 / 2.80M 参数 / 0 路由专家 / 全部 `lora_B` 非零）外，还额外构建了两批独立测试：

- 72 题压力测试（32 题分层抽样自作者测试集全部 16 类 + 40 题零重合全新中文对抗合成题，运行在 BF16 Eager + FusedMoE + `use_cache=True` 下）：尽管存在 QLoRA NF4 到 BF16 的跨精度偏移，微调后全量记忆状态准确率仍由基座的 26.4%（19/72）提升至 58.3%（42/72），精确操作匹配由 18.1% 升至 58.3%，纯负例误写入率由 39.3%（11/28）大幅降至 7.1%（2/28，其中全新合成对抗拒写 14 题由 78.6% 降至 14.3%），有效输出无依据变更率由 58.1% 降至 16.0%。
- 13 题全新由简到难端到端接口实测（覆盖基础增改纠删、重复/假设/助手猜测/第三方/待定拒写、6 轮干扰溯源、多记忆删例外与周区间临时例外）：基座精确操作仅通过 2/13（平均耗时 5.57 秒），微调后 13/13 全部精确命中（平均耗时 4.26 秒，其中 5 道拒写题仅需 1.34 秒）。

针对 NF4 与 BF16 精度及 `use_cache` 开关的 4 种推理模式消融实测如下（在 BF16 失效的 8 题子集与 5 题 NF4 闭缓存样本上测得）：

| 推理运行模式 | 静态显存 | 格式有效性与准确度表现 | 单请求实测耗时（L4） |
| :--- | :--- | :--- | :--- |
| NF4 4-bit Eager + `use_cache=False`（作者原脚本） | 4.5 GB | 3/3 有效且 3/3 正确（与 450 题 99.8% 一致） | 22.8 s – 344.7 s（66 tok 约 167 s） |
| NF4 4-bit Eager + `use_cache=True` | 4.5 GB | 6/8 有效、3/8 正确（存在 NF4 增量缓存漂移） | 4.6 s – 40.7 s（66 tok 约 20 s） |
| BF16 Eager + FusedMoE + `use_cache=False` | 14.7 GB | 与 BF16 `use_cache=True` 状态 8/8 一致 | 2.0 s – 29.1 s（66 tok 约 14.6 s） |
| BF16 Eager + FusedMoE + `use_cache=True` | 14.7 GB | 72 题 69.4% 有效 / 58.3% 正确（存在 NF4 到 BF16 约 18% 键遗漏） | 1.0 s – 12.5 s（均值 5.5 s，快 20–29×） |

+++

## 8. 常见问题与进阶方向

### 轻量级设备要求与加速部署建议

- 12 GB 至 16 GB 消费级 GPU 即可复现本教程的 NF4 QLoRA 训练与单条推理（训练峰值预留显存仅 10.67 GiB，推理静态显存 4.5 GiB）。在共享 GPU 或云端 Colab 环境中运行脚本时，若不需要多进程排他显存锁与离线缓存隔离，可直接调用 `python evaluate.py` 或设置环境变量 `MEMORY_BASE_MODEL_DIR` 指向已下载的 `Ling-3.0-tiny` 目录，无需经过 `gpu.sh` 与 `project-env.sh`。
- 若需要低延迟在线推理服务（单请求 1 至 6 秒）同时消除跨精度字段遗漏，推荐参考同仓库 [`open-schema-tool-router`](../open-schema-tool-router/open-schema-tool-router-zh.ipynb) 中的 `fused_moe_patch.py`，在单卡 24 GB GPU 上改为原生 BF16 LoRA 从头重训 400 步。我们在消融中已确认，原生 BF16 + FusedMoE 下开启 `use_cache=True` 与 `use_cache=False` 保持 8/8 状态一致，能够同时解决 NF4 闭缓存延迟过高与跨精度挂载漂移两个问题。

### 常见问题排查

- 运行 `evaluate.py` 时提示 `YIELD_GPU` 退出码 75：`model_runtime.py` 中的 `GPUWatch` 默认要求空闲显存不少于 20,000 MiB 且无其他进程占用同一张卡。在 16 GB 显卡或已有后台桌面进程的机器上，可将 `evaluate.py` 中 `load_with_gpu` 的 `free_min=20000` 调低，或跳过 `GPUWatch` 直接加载 `load_runtime`。
- 运行 `project-env.sh` 后无法联网下载权重：`project-env.sh` 默认导出了 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。首次拉取底座与公开资产时应直接运行 `recipe.py fetch-model` 与 `recipe.py fetch-assets`（不要通过 `gpu.sh` 包裹），联网下载完成后再进入离线训练与评测。
- 环境依赖版本冲突：`Ling-3.0-tiny` 远端建模代码要求 `transformers==4.57.6`（低于 5.0）。如额外安装 `flash-linear-attention` 加速 KDA 注意力，请固定版本并使用 `pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2`，防止自动升级 `transformers` 引发导入报错。

### 进阶优化方向

- 职责拆分替代模型心算日历：将 `interval` 的具体 `valid_from` / `valid_until` 日期生成改为由模型输出相对周期标签（如 `this_week`、`next_week`、`specific_date`），再由确定性日历函数结合消息时间戳和时区换算 ISO 日期，可显著消除跨月与跨年周区间误差。
- 扩充真实多槽位与非模板对话数据：当前 1,600 条训练集为单主题受控构造，实际个人助手场景中一句对话常同时涉及多个主题槽位与多样化命名，可补充多槽位并发更新与更丰富的中文口语表达样本提升泛化稳健性。
