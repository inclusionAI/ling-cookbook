# 可追溯的对话记忆更新引擎

**让个人助手记住变化，也能说清为什么改。**

当用户说「这周得提前到周五签到，但只提前这一次，下周起照常周六」，引擎给出一条有明确生效区间的变更建议，保留「平常周六」的长期安排，并把这次变更连回用户原话。命令行并排展示原记忆、变更建议、应用后的预览和原文证据。

这份 Recipe 使用 **Ling-3.0-tiny + Hugging Face Transformers、PEFT 与 bitsandbytes**，在单卡 RTX 4090 上完成 NF4 QLoRA 微调。第 400 步的 adapter 在 450 条留出测试上把**记忆状态准确率从 8.0% 提升到 80.0%**，连续更新评测的状态查询准确率达到 **81.4%**。训练期间 CUDA 峰值预留显存为 **10.67 GiB**，adapter 权重为 **10.7 MiB**。

## 体验一次有出处的更新

以下是测试样本 [临时签到安排](examples/temporary.json) 的实测输出：

| 你关心的内容 | 引擎给出的信息 |
| --- | --- |
| 哪条记忆仍然有效 | 长期安排保留为「周六」 |
| 这次有什么变化 | 2027-08-02 至 2027-08-09（不含 9 日）的例外为「周五」 |
| 为什么这么记 | 消息 u178：「这周得提前到周五签到，但只提前这一次，下周起照常周六。」 |

可查看[完整输出](examples/temporary.output.json)，或运行[事实更正](examples/correction.json)与[重复确认](examples/no-change.json)两个示例。命令行在输入的副本上模拟应用，便于预览和审阅。

## 场景与数据

面向中文个人助手的记忆写入阶段。输入是一项主题、带 ID 和时间的对话消息及相关旧记忆；输出包括更新状态、变更列表、目标记忆 ID 和支持变更的用户消息 ID。长期条目与带生效区间的例外使用独立记录。

| 数据 | 数量 | 用途 |
| --- | ---: | --- |
| 训练 | 1,600 条 | 学习从中文对话生成结构化变更 |
| 验证 | 250 条 | 按验证损失选取 adapter |
| 留出测试 | 450 条 | 对比同一底座启用和停用 adapter |
| 连续回放 | 50 组，每组 5 轮 | 检查每轮写入后，指定日期读到哪条记忆 |

数据为虚构对话。留出测试覆盖 18 个训练中未出现的主题。固定数据文件与清单校验值随复现资产一起提供。

## 运行 Recipe

实验环境：Linux x86-64、Python 3.11、RTX 4090、PyTorch 2.7.1（CUDA 12.6 wheel）、Transformers 4.57.6、PEFT 0.18.1、bitsandbytes 0.49.2。命令在 Recipe 目录运行。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.lock.txt
.venv/bin/python recipe.py fetch-model
```

底座来自 [ModelScope 官方仓库](https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny)，也可从 [Hugging Face 官方仓库](https://huggingface.co/inclusionAI/Ling-3.0-tiny)取得。已有快照可放在 `models/Ling-3.0-tiny/`，用 `.venv/bin/python recipe.py verify-model` 核对[模型文件校验清单](model-files.json)。运行时使用此快照内的模型实现。

**公开资产（MIT 协议，Hugging Face 与 ModelScope 双平台同步，文件 SHA-256 一致）**：

| 资产 | Hugging Face（固定版本） | ModelScope（国内镜像） |
| --- | --- | --- |
| LoRA Adapter（10.7 MiB） | [CullenYap/traceable-dialogue-memory-adapter](https://huggingface.co/CullenYap/traceable-dialogue-memory-adapter)（`3628713e`） | [QuantumCloud/traceable-dialogue-memory-adapter](https://modelscope.cn/models/QuantumCloud/traceable-dialogue-memory-adapter) |
| 中文对话数据集与原始预测 | [CullenYap/traceable-dialogue-memory-zh](https://huggingface.co/datasets/CullenYap/traceable-dialogue-memory-zh)（`bd753aea`） | [QuantumCloud/traceable-dialogue-memory-zh](https://modelscope.cn/datasets/QuantumCloud/traceable-dialogue-memory-zh) |

下载脚本把文件整理到 `assets/adapter/`、`assets/data/` 和 `assets/predictions/` 并自动校验权重与数据清单的 SHA-256：

```bash
# 从 Hugging Face 下载（默认拉取上述已校验版本）
.venv/bin/python recipe.py fetch-assets --assets assets

# 或从 ModelScope 国内镜像下载
.venv/bin/python recipe.py fetch-assets --assets assets --source modelscope
```

也可以使用本地资产运行：

```bash
.venv/bin/python recipe.py verify-assets --assets assets

bash gpu.sh .venv/bin/python evaluate.py infer \
  --adapter assets/adapter --input examples/temporary.json
```

[训练配置](training-config.json)采用 rank 8、alpha 16、序列长度上限 1024、梯度累积 8、学习率 1e-4、固定种子 42 和两轮监督微调；损失覆盖答案和结束标记。复训使用同一份数据清单：

```bash
.venv/bin/python recipe.py train --assets assets --output runs/recipe-train
```

## 实测表现

基座与微调组共用同一套 NF4 底座、提示、输入和贪心解码设置。下表直接对模型输出评分。

| 指标 | 原生基座 | 加载 LoRA adapter |
| --- | ---: | ---: |
| 应用建议后的记忆状态正确 | 36/450（8.0%） | **360/450（80.0%）** |
| 变更状态与操作集合正确 | 24/450（5.3%） | **358/450（79.6%）** |
| JSON 与字段校验通过 | 62/450（13.8%） | **449/450（99.8%）** |
| 正确操作的证据集合命中，以参考操作数为分母 | 24/312（7.7%） | **213/312（68.3%）** |
| 连续回放中的状态查询正确 | 70/500（14.0%） | **407/500（81.4%）** |

查看[独立测试完整评分](results/independent-comparison.json)、[连续回放评分](results/replay-comparison.json)和[固定评测协议](results/protocol.json)。每轮回放把应用后的记忆传给下一轮，并查询预设日期的有效值。

用原始预测重新打分（CPU）：

```bash
.venv/bin/python recipe.py score --assets assets
```

重新生成 450 条测试预测并对比（GPU）：

```bash
bash gpu.sh .venv/bin/python evaluate.py evaluate \
  --data assets/data/test.jsonl --traces runs/base.jsonl --output runs/base.json

bash gpu.sh .venv/bin/python evaluate.py evaluate \
  --adapter assets/adapter --data assets/data/test.jsonl \
  --traces runs/adapter.jsonl --output runs/adapter.json

.venv/bin/python evaluate.py compare --base runs/base.json --adapter runs/adapter.json
```

连续状态查询用以下命令复跑：

```bash
bash gpu.sh .venv/bin/python evaluate.py replay \
  --data assets/data/replay.jsonl --traces runs/replay-base.jsonl

bash gpu.sh .venv/bin/python evaluate.py replay \
  --adapter assets/adapter --data assets/data/replay.jsonl \
  --traces runs/replay-adapter.jsonl
```

**记忆写入时留下证据，回查时找得到原话。**
