# MemoryCritic v1 实验记录

[中文教程](memorycritic-zh.ipynb) · [English](memorycritic.ipynb) · [数据说明](DATASET.md) · [完整指标](results/metrics.json) · [测试运行配置](results/run.json)

本次实验分别回答两个问题。第一，在相同提示词下，微调能否改善候选决策？第二，保持微调权重不变，模型能否利用已有记忆识别候选的新增价值？前者比较原始 Ling 与微调 Ling，后者比较完整输入与隐藏已选记忆的输入。

## 训练与选模

![186 步训练损失与验证集 Macro-F1](figures/training-zh.png)

在 982 条训练样本上运行 3 轮，每轮 62 次更新。在 239 条验证样本上先比较 Macro-F1，同分时依次比较翻转、稳定对照的双正确率。第 3 轮胜出后固定适配器。

| 轮次 | 训练损失 | 验证准确率 | 验证 Macro-F1 | 翻转双对 | 稳定双对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.11884 | 82.85% | 82.70% | 6/30 | 51/59 |
| 2 | 0.04422 | 85.36% | 85.18% | 11/30 | 52/59 |
| **3** | **0.02456** | **86.19%** | **85.94%** | **13/30** | **51/59** |

损失取[逐步日志](results/training_log.json)中各步损失按监督 token 数加权的平均值。186 次参数更新累计约 51.5 分钟，未计入下载、模型加载、试训和逐轮验证。完整分数见[各轮验证记录](results/validation_metrics.json)。

## 独立测试

![五种方法的测试集 Macro-F1 和准确率](figures/benchmark-zh.png)

测试集有 160 条 ADD 和 231 条 SKIP。始终选择 SKIP 的准确率为 59.08%。Ling 输出必须是仅含一个 `decision` 键的 JSON 对象，值为 ADD 或 SKIP。格式不合法记作错误。本次两组 Ling 共 782 个原始输出，均可解析。

| 方法 | 准确率 | Macro-F1 | ADD 精确率 | ADD 召回率 | ADD F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 向量相似度 | 56.52% | 51.21% | 45.10% | 28.75% | 35.11% |
| Cross-Encoder | 67.01% | 60.57% | 71.23% | 32.50% | 44.64% |
| 原始 Ling | 41.94% | 31.28% | 41.30% | 99.38% | 58.35% |
| 微调 Ling，隐藏已选记忆 | 81.59% | 80.92% | 77.85% | 76.88% | 77.36% |
| 微调 Ling，完整输入 | **85.42%** | **84.57%** | **87.05%** | 75.625% | **80.94%** |

精确率表示模型选入的候选中有多少应该保留，召回率表示应该保留的候选中有多少被选入。Macro-F1 给 ADD 和 SKIP 的 F1 相同权重。原始 Ling 把 391 条中的 385 条判为 ADD，因此即使 ADD 召回率接近 100%，它也会保留大量无用记忆。

| 实际决策 | 原始 Ling 选入 / 跳过 | 微调后隐藏记忆，选入 / 跳过 | 微调后完整输入，选入 / 跳过 |
| --- | ---: | ---: | ---: |
| 应选入的 160 条 | 159 / 1 | 123 / 37 | 121 / 39 |
| 应跳过的 231 条 | 226 / 5 | 35 / 196 | 18 / 213 |

向量基线复用同一问题的 Top-10 检索余弦分数。重排器用 [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) 对问题和候选文本输出单个 logit。两种方法都在验证集上选择使 Macro-F1 最高的阈值，同分时优先准确率更高、阈值更大的方案。达到阈值判 ADD。实际阈值分别为 0.707028 和 5.183622360229492，详见[校准记录](results/calibration.json)。两者看不到已选记忆，衡量的是只用问题和候选能做到什么程度。

## 已选记忆的作用

![按候选类型统计恢复已选记忆后改对和改错的判断](figures/ablation-zh.png)

只把 `selected_memories` 改成空列表，其他内容和原始标签保持不变。清空后每个提示词都能精确匹配测试集中已有的空记忆样本，可按 `masked_line` 复用微调预测。这样衡量模型失去已有信息后的变化。原本为空的 113 条输入保持不变，下面单独分析实际改变的 278 条。

| 类别 | 行数 | 隐藏记忆时答对 | 恢复记忆后答对 | 改对 | 改错 | 净变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完全冗余 | 36 | 12 | 26 | 15 | 1 | +14 |
| 新增事实 | 48 | 38 | 41 | 5 | 2 | +3 |
| 无关 | 134 | 127 | 130 | 5 | 2 | +3 |
| 互补 | 55 | 40 | 39 | 4 | 5 | −1 |
| 部分重叠 | 5 | 5 | 1 | 0 | 4 | −4 |
| **全部非空** | **278** | **222** | **237** | **29** | **14** | **+15** |

准确率从 79.86% 升至 85.25%，按原始分数计算增加 **5.40 个百分点**。排除完全冗余后，剩下 242 行合计只净多答对 1 条。对 35 个问题分别算准确率，9 题提高、6 题降低、20 题持平。

### 成对判断

双正确率要求同一对中的两行都答对。每一行独立推理，配对顺序不进入模型。对照行可能在不同组之间复用。

| 方法 | 翻转对照，36 对 | 稳定对照，103 对 |
| --- | ---: | ---: |
| 向量相似度 | 0/36 | 51/103 |
| Cross-Encoder | 0/36 | 63/103 |
| 原始 Ling | 0/36 | 52/103 |
| 微调 Ling，隐藏已选记忆 | 0/36 | 88/103 |
| 微调 Ling，完整输入 | **18/36** | **85/103** |

- **翻转对照**固定问题、候选和已选条数，只替换一条已选记忆，正确标签随之改变。完整输入时 18 对方向正确，10 对始终选入，8 对始终跳过。只看问题和候选的确定性方法在两端接收相同输入，双正确率必为零。
- **稳定对照**增加一条无关记忆，正确标签应保持不变。完整输入时有 8 对发生了不该发生的变化。稳定双正确率从 85.44% 降至 82.52%，说明利用上下文也有代价。

翻转对照来自 9 个问题，其中 `conv-50/11` 一题贡献了 18 次成功中的 7 次。先算每个问题的翻转双正确率，再对 9 题取平均，结果是 36.57%。本次只在两段独立对话上测试，不能把 391 行当作 391 个独立问题来推断泛化能力。

### 失败案例

第 134 行问的是「Calvin 遇到困难时谁会支持他？」。已有记忆提到朋友的鼓励，候选提到 **朋友和团队**。隐藏已有记忆时预测 ADD，恢复后预测 SKIP。参考答案是 ADD，因为「团队」尚未覆盖。这个例子提示，语义相似的候选可能仍包含新的答案要点。

训练集只有 13 条部分重叠样本，测试集 5 条来自 3 个问题。后续可在训练分区增加「覆盖全部事实」和「只覆盖一部分」的配对样本，在验证集上同时监测漏选与冗余误选。测试记录保留为本版结果。

## 离线复算

在本目录运行 [`python audit_results.py`](audit_results.py)，可用 Python 标准库复算各轮平均损失、五种方法的测试指标、相对原始模型的提升及分组和配对结果。脚本会逐项核对归档的测试分数。图中提升值按未舍入的原始分数计算。

在本目录打开 Python，或将下段保存到本目录后执行。仅使用标准库，从[预测表](results/predictions.csv)与[对照表](results/pairs.csv)重新计分，不需要权重或 GPU。两表的行号都从 1 开始。

```python
import csv
from pathlib import Path

def load(name):
    with (Path("results") / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

rows = load("predictions.csv")
pairs = load("pairs.csv")
index = {int(r["line"]): r for r in rows}
assert len(rows) == 391 and set(index) == set(range(1, 392))
assert len(pairs) == 139

for method in ("cosine", "reranker", "base", "without_memory", "critic"):
    hits = {i: r[method] == r["decision"] for i, r in index.items()}
    f1 = []
    for label in ("ADD", "SKIP"):
        tp = sum(r["decision"] == r[method] == label for r in rows)
        denom = sum(r["decision"] == label for r in rows) + sum(r[method] == label for r in rows)
        f1.append(2 * tp / denom)
    both = [sum(hits[int(p["line_a"])] and hits[int(p["line_b"])]
                for p in pairs if p["mode"] == mode) for mode in ("flip", "stable")]
    print(method, f"{sum(hits.values()) / len(rows):.2%}", f"{sum(f1) / 2:.2%}", both)

changed = [r for r in rows if int(r["selected_count"]) > 0]
gains = sum(r["without_memory"] != r["decision"] == r["critic"] for r in changed)
losses = sum(r["without_memory"] == r["decision"] != r["critic"] for r in changed)
assert (len(changed), gains, losses) == (278, 29, 14)
```

最后一行模型输出应为 `critic 85.42% 84.57% [18, 85]`。如需检查解析，见[含原始生成文本的记录](results/predictions.jsonl)。
