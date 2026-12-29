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

- 感谢 [@huoyiit](https://github.com/huoyiit) 提供此微调用例。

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

# 对话长期记忆增益判别器（MemoryCritic）：4-bit QLoRA 微调 Ling-3.0-tiny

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

在对话智能体的长期记忆检索链路中（与仓库内面向记忆写入阶段的 [`traceable-dialogue-memory`](../traceable-dialogue-memory/traceable-dialogue-memory-zh.ipynb) 互补），向量数据库或重排器按静态相似度召回的 Top-K 历史摘要，往往同时混有与当前问题只是共享人物词汇的无关事件，以及多段反复提及同一事实的重复记录。传统双塔检索与 Cross-Encoder 每次只能单独评估「问题与单条记忆」的相关度，无法感知当前已选入上下文的其他记忆已经覆盖了哪些信息。

本教程在关闭思考模式（`enable_thinking=False`）下对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 进行 4-bit NF4 QLoRA 微调，构建位于检索之后、回答之前的读取侧逐条记忆筛选器（MemoryCritic）：

- 每次输入用户问题 `query`、当前本轮已选入的记忆列表 `selected_memories`（0 至 2 条）与下一条候选记忆 `candidate_memory`，判断候选能否补充尚未覆盖的作答事实，仅输出 `{"decision":"ADD"}` 或 `{"decision":"SKIP"}`（单次推理仅生成约 7 tokens）。
- 同一问题与同一条候选记忆，在 `selected_memories` 尚未覆盖该事实时输出 `ADD`，在已选记忆已包含同义事实时自动翻转为 `SKIP`，避免重复占用主对话上下文。
- 在按完整对话严格隔离的 391 条 LoCoMo 测试样本上，筛选准确率与二分类宏 F1 从基座的 41.94% / 31.28%（以及 MiniLM Cross-Encoder 重排器的 67.01% / 60.57%）提升至 85.42% / 84.57%，36 组同候选条件翻转对（`flip`）双对率从 0.00% 提升至 50.00%。在 60 题独立云端复测（30 题 LoCoMo 留出样本 + 30 题中英双语全新合成题）中，宏 F1 从 33.5% 提升至 84.3%，纯英文训练权重在 30 道中英双语合成题上零样本泛化准确率达 86.7%（基座 46.7%）。

![Ling-3.0-tiny 对话长期记忆增益判别器微调前后评测对比](../../../../../resources/assets/memorycritic/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 本模型只负责在单轮问答生成前筛选送入提示词的候选记忆子集，输出 `SKIP` 仅代表本轮回答无需重复拼入该条记录，不会删除或改动底层长期记忆库中的原始数据。
- 当候选记忆把已知旧事实与一小段新线索揉在同一句话里（`partial_overlap` 子类）时，微调模型偏向保守去重：在 LoCoMo 测试集仅有的 5 条该类样本上召回率为 20.0%（1/5），在独立云端复测抽样中约为 50.0%（双语合成互补组为 87.5%）。若下游业务对长句局部细节漏召回极度敏感，建议在入库阶段先将复合摘要拆分为单事实原子条目。
- 数据集派生自学术长对话基准 [LoCoMo](https://github.com/snap-research/locomo)（上游语料采用 CC BY-NC 4.0 非商用研究许可）。本仓库仅分发 MIT 许可的构建评测代码与统计摘要；请通过 `fetch_data.py` 按需拉取研究用途数据集，若用于商业产品请替换为自有业务对话日志重新运行微调。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数 7.9B、激活参数 1.3B（18 层 KDA 线性注意力 + 6 层 MLA 潜注意力 + 23 层 MoE）。本教程使用 `Transformers + PEFT + bitsandbytes` 进行 4-bit NF4 双重量化 QLoRA 训练（详细超参见 [`config/train.json`](config/train.json)）：

- 仅在 18 层 KDA 线性注意力的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 共 72 个投影模块上挂载 `r=8, lora_alpha=16, lora_dropout=0.05` 的适配器，6 层 MLA 与全部 128 路 MoE 专家保持冻结，可训练参数仅 2,064,384（约 2.06M，权重文件 7.89 MiB）。
- 加载基座时显式指定 `attn_implementation="eager"`，训练阶段使用 `chunk_kda` 并仅对助手决策 JSON 与结束符计算交叉熵损失；推理阶段将 18 层 KDA 切换为 `fused_recurrent` 递归状态模式并限制 `max_new_tokens=24`，在 T4 上单条判定平均耗时约 0.5 秒。
- 1,612 条样本按完整长对话严格切分（训练集对话 26/30/41 共 982 条，验证集对话 44 共 239 条，测试集对话 48/50 共 391 条），确保跨折问题、对话人物与记忆文本零重叠。

公开模型与数据资产汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 QLoRA 权重与评测包（7.89 MiB） | [Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA (Hugging Face)](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA) |
| 按会话隔离的数据集（982 / 239 / 391） | [Huoyiit/MemoryCritic-LoCoMo-v1 (Hugging Face Datasets)](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1) |
| 训练超参配置与离线复核脚本 | [`config/train.json`](config/train.json)、[`audit_results.py`](audit_results.py) |

+++

## 4. 设备要求

| 项目 | 作者原始训练与评测配置 |
| :--- | :--- |
| 训练显卡 | Kaggle 免费双卡 2× NVIDIA Tesla T4（15 GB × 2，PyTorch DDP，每卡微批次 8，有效批大小 16，FP16 计算） |
| 单卡训练与推理 | 单张 15 GB Colab T4 即可运行 `train_qlora.py`（微批次 4 + 梯度累积 4，峰值显存约 8.2 GB）；4-bit 推理仅需 ≥ 8 GB 显存 |
| 耗时参考 | 双卡 T4 训练 3 轮（186 步）约 51.5 分钟；单张 T4 复测 60 条样本约 30 秒（约 0.5 秒/条） |
| 软件环境 | Python 3.10+、PyTorch 2.4+、`transformers==4.57.6`、`peft==0.18.1`、`bitsandbytes>=0.45.0`、`flash-linear-attention==0.4.2`（见 [`requirements.txt`](requirements.txt)） |

+++

## 5. 任务分析

### 同一候选记忆随已选集合翻转的输入输出示例

假设用户提问「Dave 最喜欢哪几类车？」，候选记忆为「上周末 Dave 去了车展，对老爷车和汽车工程非常着迷」。

当 `selected_memories` 仅覆盖「改装车」而未提及「老爷车」时（测试集第 179 行）：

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

候选首次补充了「老爷车（classic cars）」这一缺失答案要点，微调模型输出：

```json
{"decision":"ADD"}
```

当 `selected_memories` 已经明确包含「Dave 喜欢老爷车与改装车」时（测试集第 227 行，问题与候选记忆字面完全相同），在未经微调时基座模型仍会输出 `{"decision":"ADD"}`（测试集 231 条应跳过样本中基座误加了 226 条），而微调后的 MemoryCritic 识别出无新增作答要点，翻转为：

```json
{"decision":"SKIP"}
```

### 配套源码目录结构

```text
memorycritic/
├── memorycritic-zh.ipynb          # Chinese compiled notebook
├── memorycritic.ipynb             # English compiled notebook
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

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/memorycritic/` 目录下执行。

### 步骤 1：在纯 CPU 环境复算核验全部训练日志与 391 题对照评测表

无需安装深度学习依赖或连接网络，直接运行 `audit_results.py` 即可用 Python 标准库逐行重算 186 步训练损失、5 种对比方法的宏 F1 以及 139 组成对翻转/稳定一致性指标：

```{code-cell} ipython3
%%bash
# Deterministically recompute and cross-check all 391-case metrics and 139 controlled pairs on CPU
python3 audit_results.py
```

### 步骤 2：拉取带 SHA-256 校验的数据集与公开 QLoRA 权重

在联网机器上运行 `fetch_data.py`，自动从 Hugging Face 下载并校验 `train.jsonl`（982 条）、`validation.jsonl`（239 条）、`test.jsonl`（391 条）以及公开的 `published_adapter/` 权重：

```{code-cell} ipython3
%%bash
# Fetch SHA-256-verified dataset splits and the published 7.89 MiB QLoRA adapter
# python3 fetch_data.py
```

### 步骤 3：运行成对翻转推理演示或从头启动 4-bit QLoRA 微调

在单张 T4 / L4 / 消费级 GPU 上，先用 `train_qlora.py --mode demo` 现场验证第 179 行与第 227 行同候选翻转样本，或使用 `--mode train` 从头运行 3 轮 4-bit QLoRA 训练：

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

## 7. 典型结果

### 60 题独立云端复测结果（30 LoCoMo 留出样本 + 30 中英双语全新合成题）

在独立 Colab T4 环境加载公开权重，同时测试 30 道 LoCoMo 留出样本与 30 道新编写的中英双语智能体记忆去重/同名他人干扰样本（考察纯英文微调后的跨语言泛化表现）：

| 评测指标 | 微调前基座（4-bit NF4） | 微调后（MemoryCritic QLoRA） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 全量 60 题 ADD / SKIP 二分类宏 F1 | 33.5% | 84.3% | +50.8 pp |
| 全量 60 题冗余与干扰剔除 SKIP F1 | 8.0% | 84.8% | +76.8 pp |
| LoCoMo 会话隔离留出集宏 F1（30 题） | 31.8% | 81.9% | +50.1 pp |
| 全新中英双语合成集判定准确率（30 题） | 46.7% | 86.7% | +40.0 pp |
| 双语合成互补新事实召回率（`partial_overlap`） | 100.0%（无差别全选 ADD） | 87.5% | 有效建立去重边界 |

### 作者 391 题 LoCoMo 留出测试集与消融对照结果

其中 `Without-Memory Ablation` 指对同一个微调后模型在推理时隐去 `selected_memories`（置为空列表 `[]`），用于隔离验证模型是否真正利用了已选记忆集合：

| 对比方法（391 题，160 ADD / 231 SKIP） | 总体准确率 | 宏平均 F1 | ADD F1 | SKIP F1 | 36 组同候选翻转双对率（`flip`） | 103 组抗噪稳定双对率（`stable`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 向量余弦相似度阈值（`all-MiniLM-L6-v2`） | 56.52% | 51.21% | 35.11% | 67.31% | 0.00%（0/36） | 49.51%（51/103） |
| Cross-Encoder 重排阈值（`ms-marco-MiniLM`） | 67.01% | 60.57% | 44.64% | 76.50% | 0.00%（0/36） | 61.17%（63/103） |
| 未微调基座 `Ling-3.0-tiny`（4-bit NF4） | 41.94% | 31.28% | 58.35% | 4.22% | 0.00%（0/36） | 50.49%（52/103） |
| 微调模型隐去已选记忆消融（`selected=[]`） | 81.59% | 80.92% | 77.36% | 84.48% | 0.00%（0/36） | 85.44%（88/103） |
| 微调后完整模型 `MemoryCritic`（QLoRA） | 85.42% | 84.57% | 80.94% | 88.20% | 50.00%（18/36） | 82.52%（85/103） |

可以看到，任何不读取 `selected_memories` 的基线（包括隐去已选记忆的同一个微调模型）在 36 组翻转对上的双对率恒为 0.00%，而完整输入已选集合后双对率升至 50.00%，冗余样本剔除准确率从隐去集合时的 33.33% 提升至 72.22%。

+++

## 8. 常见问题与进阶方向

### 单卡消费级设备与端侧轻量部署

1. 单卡 15 GB Colab T4 或 12 GB 消费级显卡复现训练
   - 原实验使用 Kaggle 双 T4 DDP（每卡微批次 8）以缩短训练总耗时；在单卡环境下直接运行 `python3 train_qlora.py --mode train --batch-size 4 --epochs 3`（内部自动以梯度累积 4 步对齐有效批大小 16），训练峰值显存约 8.2 GB，精度与双卡一致。
2. 推理延迟进一步压缩（单步 A/B 或 ADD/SKIP Logit 判别）
   - 由于输出空间严格固定为 `ADD` 与 `SKIP` 二元决策，高吞吐线上检索链路可参考同目录 [`mulms-measurement-linking`](../mulms-measurement-linking/mulms-measurement-linking-zh.ipynb) 的单步首词元 Logit 比较做法，将 7 tokens 的自回归解码进一步压缩为单次 Prefill 前向打分，并共享同一问题前缀的 KV Cache。

### 常见报错排查

- 推理耗时异常偏高（每条超过 3 秒）：检查推理前是否将 18 层 `BailingMoeV3KimiDeltaAttention` 的 `layer.mode` 设为 `"fused_recurrent"` 并开启 `use_cache=True`。
- 基座或微调模型输出乱码：确认 `AutoModelForCausalLM.from_pretrained` 显式传入了 `attn_implementation="eager"`，且 `apply_chat_template` 设置了 `enable_thinking=False`。
