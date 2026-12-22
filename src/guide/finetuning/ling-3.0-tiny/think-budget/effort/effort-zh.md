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

# 用 Ling-3.0-tiny 选择 Qwen3.8-27B 的思考强度

一道数学题值得多花多少 token？[Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 只读取英文题目。它一次前向预测 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 在每种策略下答对的概率和生成长度，程序再根据预算返回 JSON。求解器只需执行选中的策略。

默认 `native` 在 `off / low / medium / xhigh` 之间选择。四档使用同一条用户指令和 1,536 token 上限，通过 Qwen 聊天模板控制思考。模板本身会改变部分输入 token。`extended` 另加关闭思考的 `compact`。它要求 96 token 内紧凑列式，提示和上限均不同。

## 下载模型与实验数据

- [模型包](https://github.com/luesther655-dotcom/ling-cookbook/releases/download/thinkbudget-v2.0/ThinkBudget-effort-model.zip)包含注意力 LoRA、预测头、长度校准参数和推理脚本。解压后从 `MODEL.md` 开始，基座权重需另行下载。
- [完整实验包](https://github.com/luesther655-dotcom/ling-cookbook/releases/download/thinkbudget-v2.0/ThinkBudget-effort-full.zip)包含 12 组训练产物、配对答题记录、训练与评测数据及交互报告。进入解压后的 `ThinkBudget-effort` 目录，使用 Python 3.12 运行 `python evaluate.py --check` 即可在 CPU 上复核结果。

两个压缩包都可以独立使用。下载时任选一个，文件和版本信息见 [ThinkBudget v2.0](https://github.com/luesther655-dotcom/ling-cookbook/releases/tag/thinkbudget-v2.0)。

## 如何选择策略

预算紧时，逐题分配更有价值。目标均值为 64 个输出 token 时，四档路由实测均值为 68.80，正确率为 77.93%。在相同实际平均用量下，不看题面的最佳固定策略随机混合可达 71.51%。两者相差 6.42 个百分点，按题配对重采样的 95% 区间为 3.54 到 9.42 个百分点。区间固定本批的分配结果，每次重新计算混合参照，未校正多重比较。

若平均能用约 126 个 token，固定 low 是本次测试中更简单的选择。下表比较默认价格 0.05，所有路由器都只能选原生四档。除最后一行外，Ling 每批处理 16 题。

| 策略 | 答对 / 512 | 正确率 | 平均输出 token | 平均效用 |
|---|---:|---:|---:|---:|
| 固定 off | 220 | 42.97% | 4.70 | 0.4273 |
| 固定 low | 496 | 96.88% | 125.77 | 0.9059 |
| 固定 medium | 498 | 97.27% | 143.26 | 0.9010 |
| 固定 xhigh | 486 | 94.92% | 220.15 | 0.8391 |
| 按题长分组 | 497 | 97.07% | 133.35 | 0.9040 |
| 原生 Ling | 489 | 95.51% | 141.11 | 0.8845 |
| 只训练预测头 | 495 | 96.68% | 129.70 | 0.9019 |
| 共享专家 LoRA | 495 | 96.68% | 129.60 | 0.9020 |
| **注意力 LoRA** | **495** | **96.68%** | **129.75** | **0.9019** |
| 联合 LoRA | 495 | 96.68% | 130.96 | 0.9013 |
| 注意力 LoRA 逐题推理 | 494 | 96.48% | 130.47 | 0.8996 |

验证集平均效用依次为 0.82827、0.83140、0.83185、0.83165，选中注意力 LoRA。部署种子为 1221，使用第 1 轮权重。123,392 个 LoRA 参数与 15,370 个预测头参数参与训练。四个方法在默认价格下答对题数相同，未证明内部 LoRA 优于只训预测头。目标均值为 64 时，四者分别答对 390、392、399、402 题，实际均值为 64.60、65.21、68.80、70.23，花费有差异。

相对原生 Ling，注意力 LoRA 批量路由多答对 6 题，平均输出减少 8.05%。正确率差的配对 95% 区间为 −0.20 到 2.54 个百分点，效用差区间为 0.0049 到 0.0299。四档分别选择 11、270、160、71 次。默认设置下固定 low 比动态路由多答对 1 题，平均少用 3.98 个 token。

| 菜单 | 目标均值 | 实测均值 | 路由正确率 | 同开销固定混合 |
|---|---:|---:|---:|---:|
| 原生四档 | 48 | 53.17 | 70.90% | 64.55% |
| 原生四档 | 64 | 68.80 | 77.93% | 71.51% |
| 原生四档 | 96 | 98.81 | 89.65% | 84.87% |
| 原生四档 | 128 | 130.52 | 96.68% | 96.98% |
| 加紧凑列式 | 64 | 68.21 | 84.57% | 78.79% |
| 加紧凑列式 | 96 | 100.66 | 93.55% | 88.99% |

Ling 平均读取 156.97 个 token。单张 RTX A6000 预热 3 题后，在 64 道验证题上逐题测得中位延迟 177 毫秒，P95 为 191 毫秒。批量和逐题推理得到的数值有差异，默认四档决策有 458/512 题一致。单题 CLI 与批次 CLI 都逐个编码，复核它们的行为请查看 [评测记录](reference/metrics.json) 中的 `serving`。

## 1. 在 CPU 上复核决策

进入本篇所在目录，使用 Python 3.12。`reference/routes.jsonl` 包含每道测试题的编号、预测值和实际结果。`python quickcheck.py` 复核 2 种菜单、7 种价格和 6 种批次预算。`python -m unittest -v` 运行边界测试。这两步只依赖标准库。运行 `python report.py` 将参考结果生成为可断网打开的交互页面。

```{code-cell} ipython3
from pathlib import Path
from observe import read
from policy import decision, choose
from quickcheck import measure
rows = read(Path("reference/routes.jsonl"))
for price in (0.0, 0.05, 0.2, 0.4):
    ids = [choose(r["p"], r["tokens"], price) for r in rows]
    print(price, measure(rows, ids, price))
```

单题选择使 `预计答对概率 − λ × 预计生成 token 数 / 100` 最大的策略。默认 λ 为 0.05，表示多花 100 token 需要预期正确率提高 5 个百分点。并列时先选预计更短的策略，再按策略顺序选择。`estimates` 保留所有预测，只有当前菜单中的策略参与选择。

### 单题实测

面包店烤了 8 盘面包，每盘 12 个。卖出 36 个后，每袋装 5 个，能装满几袋？在下面这道英文新题上，Ling 预计 low 的成功概率为 96.40%，长度为 89.45，medium 的成功概率为 97.50%，长度为 81.40。程序计算的效用分别为 0.9192 和 0.9343，选择 medium。Qwen 实际生成 96 个 token，其中思考 92 个，最后输出 12。预测概率只用于排序，不能当作对单题的保证。

```{code-cell} ipython3
print(read(Path("examples.jsonl"))[0]["question"])
import json
plan = json.loads(Path("reference/plan.json").read_text())
answer = json.loads(Path("reference/answer.json").read_text())
print(plan["strategy"], plan["estimates"][plan["strategy"]])
print(answer)
```

批次模式只读取各题的预测值，对价格做二分搜索，并在价格相同时拆分分配。目标是让预计平均开销不超过给定值。离散选择可能留下余量，实际生成量也可能超出预计。若预算低于最便宜的预计组合，程序报错。

```{code-cell} ipython3
from allocate import allocate
for target in (64, 96, 128):
    idx = allocate(rows, target)
    print(target, measure(rows, idx, 0.05))
```

## 2. 准备数据与环境

从 [GSM8K](https://huggingface.co/datasets/openai/gsm8k) 的 main 训练集抽 1,200 题训练、200 题验证。按 [protocol.json](protocol.json) 固定版本和种子，打乱官方测试集后跳过第一版的前 512 题，取接下来的 512 题。两版测试题不同，不能把分数相减当作版本提升。训练集和验证集题目沿用第一版，重新收集结果。

在独立的 Linux 环境中安装 Ling 依赖。训练每次占用一张 RTX A6000。加载 Ling 时会执行模型仓库中的自定义代码，请先审阅。可用 `--model` 指定相应的本地模型目录。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps fla-core==0.4.2 flash-linear-attention==0.4.2
python -c "import json; from huggingface_hub import snapshot_download; snapshot_download('openai/gsm8k', repo_type='dataset', revision=json.load(open('protocol.json'))['revision'], allow_patterns='main/*.parquet', local_dir='gsm8k')"
python observe.py --prepare gsm8k
```

另建求解环境，使用 vLLM 0.19.1、Transformers 5.24.1、BF16、贪心解码和两卡张量并行。实验用两组 L40S 同时采集。在同一组卡上依次运行两个分片也可以。固定参数后重新运行会跳过已完成的批次。更换模型、模板或参数时请使用新目录。

```bash
python -m pip install -r solver-requirements.txt
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_VISIBLE_DEVICES=0,1
python observe.py --shard 0
python observe.py --shard 1
```

每题只给求解器题面和策略指令。程序按 `</think>` 分隔思考与最终答案，统计生成 token 时计入结束标记，不保存思考正文。未结束思考时答案留空。数字按十进制精确匹配，紧凑列式需要 `####` 分隔。格式错误按错题计入，截断的输出仍计入开销。每题五条记录，包括全错的题目，合计 9,560 条。

## 3. 微调与选择

切回 Ling 环境。四种方法使用相同的 1,536 到 10 维线性头，分别预测五个成功概率和五个长度。用训练集统计量标准化特征和长度，对正确性计算二元交叉熵，加上 0.15 倍长度均方误差。预测时将各档长度限制在 1 到该档上限之间。验证时发现部分高强度长度被低估，比较原始值、仅加下界和两种收缩权重后，所有方法统一采用 75% 的预测长度加 25% 的该档训练均值，下界为该档训练长度的第 10 百分位。校正仅在选定轮次后用于决策。

`head` 冻结全部主干。另三组在第 24 层加入 rank 8、α 为 16 的 LoRA。`attention` 调整 MLA 的五个投影，`shared` 调整共享专家的 gate、up、down 投影，`joint` 同时调整这八个投影。路由专家和 MoE 门控保持冻结。训练缓存前 23 层的结果，完整前向和缓存计算需通过余弦相似度检查。部署和最终评测重新加载权重，执行完整前向。

AdamW 每批 32 题，训练 6 轮，头和 LoRA 的学习率分别为 0.001 和 0.0003。每次用验证集 Brier 分数加 0.03 倍标准化长度均方误差选轮次。按三种种子和七档价格的验证集平均效用选择方法，部署固定种子 1221。`selection.py` 保存选择及权重摘要，测试前核对。请在新的工作副本中从头训练，避免覆盖已有结果。

```bash
export CUDA_VISIBLE_DEVICES=0
python assemble.py --splits train val
python backbone.py
python experiment.py fit
python selection.py
python assemble.py --splits test
python experiment.py test
python serving.py
python benchmark.py
python evaluate.py
python evaluate.py --check
python report.py --metrics results/metrics.json
```

完整实验包中 `data` 为原始结果和监督数据，`bundles` 为 12 组训练产物，`predictions` 保存验证和测试预测。`python evaluate.py --check` 可在 CPU 上从原始记录重算得分、验证模型选择并核对统计结果。仓库中的精简版通过 `quickcheck.py` 复核最终决策。

## 4. 处理新题目

先在 Ling 环境中生成计划，再在 Qwen 环境中使用同一道题执行该计划。若使用整批预算，输入文件每行包含 `id` 和 `question`，计划按输入顺序输出。

```bash
q="A bakery makes 8 trays of 12 rolls each. It sells 36 rolls and packs the rest in bags of 5. How many bags does it fill?"
# Ling
python route.py "$q" > plan.json
python allocate.py examples.jsonl --budget 96 --output plans.jsonl
# Qwen, on two free GPUs
CUDA_VISIBLE_DEVICES=0,1 python solve.py "$q" --plan plan.json
```

## 5. 评测边界

原生 Ling 对照读取 A 到 E 候选 token 的末位 logits，在可用菜单内取最大值。长度对照按训练题词数五分位分组估计答对概率和长度。固定策略混合参照在同样的实际平均开销内，用测试集汇总结果计算与题目无关的最佳两档随机混合。它只是事后参照。逐题 oracle 可看到实际答对情况和开销，只用来展示上界。

置信区间按题配对重采样 5,000 次。每种策略只有一次贪心观测，结果只覆盖 GSM8K 英文数学题和当前求解器。输入分布、解码设置、模板或模型变化都需要重新校准。生成量不包含 Ling 前向和 Qwen 输入处理成本，不能推断端到端时延或费用降幅。

Codex 协助编写采集、训练、评测、测试和说明文档。标签来自 Qwen3.8-27B 的实际输出与 GSM8K 参考答案的程序化对比。
