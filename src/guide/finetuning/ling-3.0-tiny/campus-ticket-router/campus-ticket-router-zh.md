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

# 用 MLX 微调 Ling-3.0-tiny，分派校园 IT 工单

[English](campus-ticket-router.ipynb) · [任务 #11](https://github.com/inclusionAI/ling-cookbook/issues/11)

学生在图书馆上网课，手机连不上校园无线网，这张工单由网络组处理。另一位学生已经连上 VPN，却无法下载学校订阅的论文，这张工单需要图书馆介入。两人都提到网络和图书馆，分派时要分清故障发生在哪里、什么服务已经恢复、哪个问题仍未解决。

本例把中文短工单分给六个队列之一。使用同一组 96 条留出工单，原模型分对 **32 条**，加载 LoRA 后分对 **65 条**。微调纠正了 38 条，也带来 5 条新增错误。实验采用模拟工单，适合研究队列推荐与人工复核。

| 测试组 | 原模型 | 微调后 | 准确率变化 | 宏 F1 变化 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 32/96（33.33%） | 65/96（67.71%） | +34.38 个百分点 | 0.3103 → 0.6681 |
| 直接描述 | 20/48（41.67%） | 34/48（70.83%） | +29.17 个百分点 | 0.3971 → 0.6957 |
| 含干扰信息 | 12/48（25.00%） | 31/48（64.58%） | +39.58 个百分点 | 0.2171 → 0.6322 |

## 1. 先复核结果

从仓库根目录进入 `guide/finetuning/ling-3.0-tiny/campus-ticket-router/`。下列命令和本页的 Python 单元格均在该目录运行。查看已有记录只需要 Python 标准库，已在 Python 3.9 和 3.12 上验证。训练与模型推理需要 Apple 芯片的 Mac。

```bash
python3 review.py
python3 -m unittest discover -v
```

[复核脚本](review.py)校验数据摘要、检查点选择及逐条预测，再计算主测试与补充检查的指标。运行 `python3 explore.py` 可从保存的记录重建[离线对照页](results/explore.html)，下载到本地用浏览器打开即可筛选纠正和新增的错误。

| 资源 | 获取方式 |
| --- | --- |
| 原模型及转换版 | [inclusionAI 原模型](https://huggingface.co/inclusionAI/Ling-3.0-tiny) · [本次使用的 Xylolabs MLX 固定版本](https://huggingface.co/Xylolabs/Ling-3.0-tiny-MLX-4bit/tree/f145e70205256225406a82993f3f0081334fbd46) · [文件摘要](model_sha256.json) |
| LoRA 适配器 | [资产清单与 SHA-256](release.json) · [下载适配器和数据集](https://github.com/Markel0ffZzz1337/ling-cookbook/releases/download/campus-ticket-router-v1.0.0/campus-ticket-router-assets-v1.0.0.zip) · [校验文件](https://github.com/Markel0ffZzz1337/ling-cookbook/releases/download/campus-ticket-router-v1.0.0/campus-ticket-router-assets-v1.0.0.zip.sha256) · [Release 说明](https://github.com/Markel0ffZzz1337/ling-cookbook/releases/tag/campus-ticket-router-v1.0.0)。没有资产包时可按第 5 节从头训练。 |
| 数据 | [训练集 288 条](data/train.jsonl) · [验证集 36 条](data/valid.jsonl) · [测试集 96 条](data/test.jsonl) · [额外 15 对样例](data/contrast.jsonl) |
| 代码 | [配置](config.json) · [训练](train.py) · [推理](infer.py) · [评测](evaluate.py) · [计分](report.py) |
| 实测记录 | [各轮训练记录](results/training.json) · [逐条候选得分](results/predictions.jsonl) · [混淆矩阵](results/summary.json) · [独立重训](results/repeats.json) |

+++

## 2. 定义队列和输入

每张工单只有一个主责队列。模型看到的是[职责列表和工单正文](build_data.py)，其余字段只用于审计或计分。

| 代号 | 主责队列 | 判断边界 |
| --- | --- | --- |
| A | 统一身份、一卡通、通行 | 门禁权限归 A，读卡器损坏归 E |
| B | 联网、网费、VPN | VPN 连接失败归 B，连接后仍无文献权限归 F |
| C | 教务、教学、普通教室 | 课表内容错归 C，缺少调课通知归 D |
| D | 校园邮箱、通知 | 邮件转发规则失效归 D |
| E | 公共设备硬件 | 图书馆内的键盘损坏也归 E |
| F | 图书馆、阅览空间 | 研讨间预约归 F，普通教室借用归 C |

主实验的 420 条模拟工单分为 48 个训练问题族、12 个验证问题族和 24 个测试问题族。一个问题族代表同一种具体诉求，例如无线信号覆盖、带宽限制和无线认证证书。三个划分分别编写，包装句式也分开。每个划分内六类等量，每个队列有一半工单带干扰信息。种子 20261217 用于分配句式和打乱顺序。执行 `python build_data.py` 可重建这三个 JSONL 文件。

```{code-cell} ipython3
import json
from pathlib import Path
from collections import Counter
from itertools import combinations

def records(name):
    return [json.loads(line) for line in Path(name).read_text(encoding="utf-8").splitlines()]

splits = {s: records(f"data/{s}.jsonl") for s in ("train", "valid", "test")}
for name, rows in splits.items():
    counts = Counter((r["label"], r["kind"]) for r in rows)
    assert len(counts) == 12 and len(set(counts.values())) == 1
    print(name, len(rows), "tickets,", len({r["family"] for r in rows}), "families")
for a, b in combinations(splits.values(), 2):
    for key in ("family", "template", "text"):
        assert {r[key] for r in a}.isdisjoint(r[key] for r in b)
```

## 3. 评测的是队列选择

关闭思考模式，用相同聊天模板读取最后一个有效位置的下一词元得分。六个字母分别对应词元 32 至 37，分数按 A 到 F 顺序保留，平分时取首个最大值。训练损失为六个分数上的交叉熵。原模型和 LoRA 使用完全相同的候选集合、提示词、输入顺序及右侧填充方法。主实验编码长度为 78 至 91 个词元，未发生截断。该任务不考察开放生成或拒答能力。

宏 F1 对六个队列等权平均。按队列分层、以问题族为单位配对重抽 10,000 次，准确率变化的 95% 区间为 +22.92 至 +46.88 个百分点。每类仅四个测试问题族，区间不包含重复训练造成的波动。

```{code-cell} ipython3
from report import load_pairs, summary_for
from review import contrast_summary, check_training

rows = load_pairs(Path("data/test.jsonl"), Path("results/predictions.jsonl"))
scores = summary_for(rows)
assert scores == json.loads(Path("results/summary.json").read_text())
for model in ("base", "tuned"):
    m = scores[model]
    print(model, m["correct"], "/", m["n"], f"{m['accuracy']:.2%}", f"Macro F1 {m['macro_f1']:.4f}")
print("Corrected", scores["paired"]["wins"], "Newly wrong", scores["paired"]["losses"])
for change in (1, -1):
    r = next(r for r in rows if (r["tuned"] == r["label"]) - (r["base"] == r["label"]) == change)
    print(r["id"], r["text"], r["base"], "→", r["tuned"], "expected", r["label"])
```

**错误分析。** 原模型把全部 16 条硬件工单分到了图书馆。适配器纠正其中 7 条，但仍把 7 条分给网络组。教务类两次都只答对 6/16，教材征订还出现了新增错误。真实系统需要设置复核流程，尤其要处理多诉求、类别不均衡和超出队列范围的请求。

## 4. 同一背景下改变故障位置

首次训练和测试结束后，另写了 15 对不带统一前后缀的工单，覆盖六个队列的每一种两两组合。每对共享背景，主责队列不同。两条都对才算这一对通过。它们没有用于训练或选检查点，也未加到 96 条主测试中。

原模型逐条答对 12/30，整对通过 2/15。原始交付适配器逐条答对 24/30，整对通过 9/15。第 4 对能区分门禁授权和读卡器脱落，第 9 对仍把 VPN 故障和文献授权问题都交给网络组。可查看[逐条得分](results/contrast_predictions.jsonl)和[对照汇总](results/contrast_summary.json)。

```{code-cell} ipython3
pairs = load_pairs(Path("data/contrast.jsonl"), Path("results/contrast_predictions.jsonl"), contrast=True)
diagnostic = contrast_summary(pairs)
print(diagnostic)
for row in pairs:
    if row["pair"] in (4, 9):
        print(row["id"], row["text"], row["base"], "→", row["tuned"], "expected", row["label"])
```

## 5. 在 Mac 上复现

实测设备是 M4 Pro，24 GB 统一内存，macOS 26.1，Python 3.12.13、MLX 0.32.5、MLX-LM 0.32.2。底座两个权重文件约 5.52 GB，包含 4、6、8 位混合量化和 BF16 张量。使用 MLX-LM 内置 Bailing MoE V3 实现。已有相同权重时，把 `MODEL` 指向已有模型目录即可跳过下载。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MODEL="$PWD/models/ling-3-tiny-mlx"
hf download Xylolabs/Ling-3.0-tiny-MLX-4bit \
  --revision f145e70205256225406a82993f3f0081334fbd46 \
  --include '*.json' --include '*.jinja' --include '*.safetensors' \
  --include 'LICENSE*' --include 'NOTICE' --local-dir "$MODEL"
python verify_model.py --model "$MODEL"
export HF_HUB_OFFLINE=1
```

### 选择一种方式获取适配器

**复测原始权重。** 将上表的资产 ZIP 存入 Downloads。运行下列命令会校验整个文件和包内数据的 SHA-256，仅把两个适配器文件写到新目录。目录已存在时会停止，已有安装可以只设置 `ADAPTER`。

```bash
python review.py --bundle "$HOME/Downloads/campus-ticket-router-assets-v1.0.0.zip" \
  --install-to work/released
export ADAPTER="$PWD/work/released"
```

**从头训练。** 随机小模型仅用于检查前向和保存流程。训练脚本只读取训练集和验证集。以下输出写入 `work/`，仓库内的原始评测记录保留不变。

```bash
python check_mlx.py
python train.py --model "$MODEL" --output work/adapters --results-dir work/results
export ADAPTER="$PWD/work/adapters"
```

### 试用和复测

```bash
python infer.py --model "$MODEL" --adapter "$ADAPTER" \
  '在图书馆看网课，手机一直连不上学校无线网。' \
  '连上了学校的 VPN，数据库仍然不让我下载全文。'
```

原始适配器输出 B、F。去掉 `--adapter` 及其路径可试用原模型。省略工单参数可进入交互模式。

```bash
python evaluate.py --model "$MODEL" --adapter "$ADAPTER" --results-dir work/results
python review.py --replay work/results
python report.py --predictions work/results/predictions.jsonl \
  --summary work/results/summary.json --report work/RESULTS.md
```

`review.py --replay` 会报告标签一致数及最大得分差。使用原始资产、相同硬件及软件时可追加 `--exact` 检查全部分数。重新训练时不要求分数逐位相同。若只想跑主测试，给 `evaluate.py` 加 `--split test`，再单独用上面的 `report.py` 命令计分。

## 6. 训练选择和可复现性

第 1 至 23 层冻结。每次读取一层，处理所有批次后释放该层权重，将第 23 层输出缓存在内存中。第 24 层的注意力仍使用整段上下文。训练时只对最后有效位置计算逐词元的 MoE 和归一化，独立评测时从文本完整前向。首轮训练脚本用时约 43 秒，MLX 峰值分配 1.54 GB，该数字不含其他应用及系统内存。

两种方案均使用秩 8、缩放 8、无 dropout 的 LoRA，AdamW、权重衰减 0.01、全局梯度范数上限 1。批大小 12，每轮 24 步，各训练 6 轮。第一种仅在最后一层的 `attention.q_b_proj`、`attention.kv_a_proj_with_mqa`、`attention.dense` 上加 LoRA，学习率 0.0004。第二种另对 `lm_head` 加 LoRA，学习率 0.00025。两者学习率不同，无法单独归因于输出层。

每次在 12 个候选检查点中取验证集宏 F1 最高者，平分时取验证损失较小者。第一次选中 72,192 个可训练参数的注意力方案，验证集上缓存路径与完整前向的 36 条分类一致，最大得分差为 0.125。对主测试使用同样批次复核，逐层计算和 MLX-LM 原生前向的两组分数完全一致。

| 运行 | 所选轮次 | 验证宏 F1 | 测试准确率 | 测试宏 F1 | 补充检查整对答对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始适配器 | 6 | 0.7391 | 65/96（67.71%） | 0.6681 | 9/15 |
| [重训 02](results/repeats/02/training.json) | 6 | 0.7720 | 74/96（77.08%） | 0.7532 | 6/15 |
| [重训 03](results/repeats/03/training.json) | 5 | 0.7451 | 61/96（63.54%） | 0.6327 | 8/15 |

使用相同种子和配置独立重训两次，三次均选中注意力方案，结果有波动。资产包保留第一次选定的适配器。用新环境重载该权重后，主测试两组共 192 次分类的得分逐项一致。

```{code-cell} ipython3
config = json.loads(Path("config.json").read_text())
for folder in ("results", "results/repeats/02", "results/repeats/03"):
    log = json.loads((Path(folder) / "training.json").read_text())
    best = check_training(log, config)
    run = load_pairs(Path("data/test.jsonl"), Path(folder) / "predictions.jsonl")
    m = summary_for(run)["tuned"]
    print(folder, best["name"], best["epoch"], f"val F1 {best['valid']['macro_f1']:.4f}",
          f"test accuracy {m['accuracy']:.2%}")
```

## AI 使用策略报告

Codex 协助定义队列职责、编写模拟工单、实现训练与评测代码。通过问题族和句式拆分、去重和类别平衡测试来检查生成数据。语料和标注来自同一套设计，仍可能存在共同偏差。额外的成对检查用于暴露依赖地点或关键词的错误。

最初整模载入时遇到内存压力。改用逐层加载后，先在小型随机模型上验证梯度、保存与重载，再用真实权重做完整前向复核。对照实验保存每条工单的六个候选得分，独立重训记录也一并保留，便于区分固定权重复测和重新训练。
