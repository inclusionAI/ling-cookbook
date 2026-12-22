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

# 用 Ling-3.0-tiny 为 Qwen3.8-27B 分配推理预算

如需控制原生思考强度、微调 Transformer 末层并查看新留出集结果，请参阅 [ThinkBudget 第二版](effort/effort-zh.ipynb)。本篇保留第一版的提示词和输出长度实验。

在数学应用题上，直接回答消耗的生成 token 较少，复杂题可能需要列式或分步计算。这里让 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 只读题目，给出 A、B、C 中的一个选择，再把对应指令和生成上限交给 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)。每次实际应用仅需执行选中的策略。

三个策略都用 BF16、贪心解码，关闭内部思考模式。A 只输出数字，B 要求紧凑列式，C 要求分步求解。这里同时改变了指令与生成上限，因此只能比较完整策略的效果。

```{code-cell} ipython3
import json
from pathlib import Path
cfg = json.loads(Path("config.json").read_text())
for arm, (limit, instruction) in zip("ABC", cfg["budgets"]):
    print(arm, limit, instruction)
```

## 结果与适用范围

在 512 道测试题上，按预估收益分配预算答对 438 题，比固定长推理少 6 题，解题模型平均输出减少 49.00%。这项任务同时改变指令和长度上限。仅统计解题输出时，不能据此推出端到端推理开销下降了相同比例。Ling 平均还需读入 147.14 个 token 并做一次三选一决策。

| 方法 | 答对题数 | 准确率 | 平均生成 token | A / B / C 题数 |
|---|---:|---:|---:|---:|
| 固定直接回答 | 173 | 33.79% | 3.42 | 512 / 0 / 0 |
| 固定紧凑列式 | 406 | 79.30% | 65.71 | 0 / 512 / 0 |
| 固定分步求解 | 444 | 86.72% | 272.81 | 0 / 0 / 512 |
| 按题目词数分档 | 429 | 83.79% | 146.22 | 0 / 330 / 182 |
| 原始 Ling，验证集校准 | 405 | 79.10% | 68.35 | 0 / 506 / 6 |
| 分类 LoRA，验证集校准 | 406 | 79.30% | 71.46 | 0 / 499 / 13 |
| 收益回归，探索性实验 | 438 | 85.55% | 139.13 | 5 / 329 / 178 |

第一轮的分类微调只多答对 1 题。观察第一轮测试结果后，增加了收益回归实验，沿用相同划分。收益回归比长度规则的准确率高 1.76 个百分点，按题配对重采样的 95% 区间为 −0.59 至 4.10 个百分点。这个结果仍需在新测试集上验证。详见 [完整指标](results/metrics.json) 和 [错误分析及区间](results/audit.json)。

如已解压含 run 目录的完整实验包，在包内执行 `python replay.py` 即可用 CPU 逐条复核原始输出、标签和预算选择。也可以依次执行以下步骤重新训练。解题使用两张 L40S，Ling 微调使用一张 RTX A6000。

## 1. 准备数据

在本教程所在目录运行命令。使用 [GSM8K](https://huggingface.co/datasets/openai/gsm8k) 的 main 子集。按固定种子从官方训练集抽取 1,200 题训练、200 题验证，从官方测试集抽取 512 题测试。保留原始行号供核对，参考答案仅用于离线判分。

```bash
# Activate the Ling environment in this directory. Use Python 3.12.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-deps fla-core==0.4.2 flash-linear-attention==0.4.2
python -m unittest -v
python -c "import json; from huggingface_hub import snapshot_download; snapshot_download('openai/gsm8k', repo_type='dataset',revision=json.load(open('config.json'))['data_revision'], allow_patterns='main/*.parquet',local_dir='gsm8k')"
python collect.py --data gsm8k
```

## 2. 采集三种策略的真实输出

另建 vLLM 环境。已有本地权重时可追加 `--model /path/to/Qwen3.8-27B`。原始输出按批写入 `run/arm0.jsonl` 至 `run/arm2.jsonl`。重新运行会核对已完成的题目 ID 并接着生成。更换权重、指令或划分时应使用全新的输出目录。

```bash
# Separate Python environment on two free 48 GB GPUs
python -m pip install vllm==0.19.1
VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0,1 python collect.py --tp 2
```

按十进制数值精确判分。B、C 必须在最后一个 `####` 后给出数字，缺失时即使中途出现了正确数值也不能得分。对每道题，选取答对且实际生成 token 数最少的策略，平局取编号较小者。三档全错的训练题没有有效标签，评测时保留所有题。每档只观察一次，标签表示这次运行中最省的正确策略。

## 3. 微调、推理与评测

冻结 Ling 主干，只在输出层挂载秩 8 的 LoRA。缓存题目最后一个有效位置的隐藏向量，仅在 A、B、C 三个候选 token 上计算交叉熵。验证集交叉熵最低的检查点保存在 `run/adapter`。推理使用底座自定义模型代码，请先核对所用版本。

```bash
# Switch back to the Ling environment on one free GPU.
python budget.py prepare
python router.py train
python router.py predict
python value_router.py train
python value_router.py predict
python budget.py evaluate
python audit.py
python value_router.py route --question "I have 25 apples, eat 3 and give away half of the remainder. How many apples do I have left?"
```

收益回归使用全部 1,200 道训练题，包括三档都错的题。各档收益等于答对指示值减去 0.0005 乘以实际生成长度。先减去同题三档均值，再对冻结的 Ling 隐藏向量拟合岭回归。按验证集均方误差选择正则化系数，实测选中 3。将三个输出行的权重差写成秩至多为 3 的更新，存入秩 8 的 PEFT 适配器。推理时必须同时加载 routing.json 中的截距，禁止直接用此适配器自由生成。

## 4. 解读结果

`base_raw` 与 `lora_raw` 分别使用原始分数和微调分数。对两者使用相同的验证集校准流程，搜索 A、B 相对 C 的分数偏移，以准确率减去每 100 个生成 token 的 0.05 惩罚为目标。这个成本权重可以按需求修改，修改后需重新校准。长度规则按英文单词数选档，在验证集上搜索两个阈值。逐题知道正误的 oracle 只用于估计上界。

```{code-cell} ipython3
import json
from pathlib import Path
report = json.loads(Path("run/metrics.json").read_text())
for name, row in report["scores"].items():
    print(name, row["hits"], "/", row["n"], round(row["decode"], 2), row["shares"])
```

`decode` 统计解题模型实际生成的 token 数，`prefill` 和 `router_input` 分别统计解题和路由输入。不能将解题输出减少直接解释为端到端提速。每批的总时长包含批处理影响。用 `run/audit.json` 查看分档错误类型及按题配对重采样的 95% 区间。

批量分配时，额外比较固定配额。按三档原始分数经 softmax 后的档位期望值排序，向约 20%、50%、30% 的题目分配 A、B、C。长度对照按题目词数排序。这样三种方法使用相同数量的各档请求，实际生成量仍可能不同。

固定配额实验还用相同分配算法分别处理原始分数和回归收益。要求三档各使用 102、256、154 次，最大化总分。原始模型答对 388 题，收益回归答对 404 题，准确率差的 95% 区间为 −0.39 至 6.64 个百分点。

## AI 辅助说明

使用 Codex 协助编写数据采集、LoRA 微调、结果回放和单元测试代码。Qwen3.8-27B 生成候选答案，程序用 GSM8K 参考答案判分并构造标签。测试标签只用于离线对照，不输入路由器。
