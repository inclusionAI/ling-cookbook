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

# 用 Ling-3.0-tiny 改写中文多轮检索查询

[一条真实工单](https://github.com/Moriafly/SaltPlayerSource/issues/1178)里，先有人反馈“在steam版1.4.20版复现”，后来有人问“最新 1.7.0 EA 还会出现此问题吗？” 如果要查有故障报告的版本，第二条是提问。原生 Ling 两个版本都查，规则加字符 SVM 两个都不查。微调后只生成 `repo:moriafly/saltplayersource is:issue "1.4.20"`，在检索快照中第一条就是原帖。

这里练习两个相连的步骤。先用工单选出检索约束，再用独立的 QLoRA 示例把含指代的追问写成检索句。两种微调各有自己的数据、权重和对照。

## 先看一次纠正和一次误判

[下载复核包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-search-20261214/ling-issue11-search-20261214.zip)，解压后可直接打开 **工单复核.html**。顶部可切换整单选版、首条或前五条找回，以及不同对照和标注。选择“只有对照对”，或输入编号查看错误。离线统计使用保存的推理分数和搜索结果，只有点击来源或实时检索才会联网。

以下单元在本教程目录运行，仅需 Python 3.10+ 标准库。每单两条评论，每条提及一个不同的点分版本。两位二进制码按时间分别表示是否查这个版本。两条都有明确报告就分别查，均无证据则先澄清。

```{code-cell} python
from dialogue_query import replay

for case in ["d149", "d011", "d131", "d004"]:
    sample = replay(case)
    print(case, *sample["turns"], sep=" | ")
    print(sample["advice"], [q["query"] for q in sample["searches"]])
    print("Ling / tuned / label", sample["native"], sample["selected"], sample["annotated"])
```

- **d011** 两个人都想要汉化包，模型把第二条误读成故障报告。选中的 2.9.12 也能找回原帖，说明只看搜索排名会漏掉这个错误。
- **d131** 两条都报告故障，两个版本都应查。**d004** 选对了 1.3.3，但前五条未找到原帖。两类失败需要分别排查。

## 从逐条分数复算

```{code-cell} python
import json
from pathlib import Path
import subprocess
import sys

subprocess.run([sys.executable, "-B", "-S", "search_replay.py",
                "--output", "replay", "--html", "replay/issues.html"], check=True)
report = json.loads(Path("replay/results.json").read_bytes())
for metric in ["selection", "top1", "top5"]:
    result = report["gold"][metric]["all"]
    print(metric, result["n"], result["exact"])
print(report["gold"]["top5"]["all"]["paired"]["hybrid"])
```

终端运行 `python -B -S search_replay.py --output replay --html replay/issues.html` 可得到相同报告。运行 `python -B -S -m unittest discover` 核对评分边界。程序校验输入、来源摘要、训练与预测记录，重新训练对照 SVM，再计算每个方法的结果。若要验证模型推理，请使用后面的 GPU 命令。

| 方法 | 选版 221 | 相邻 81 | 应澄清 100 | 首条 121 | 前五 121 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 故障词与否定规则 | 151 | 54 | 74 | 40 | 58 |
| 字符 SVM | 144 | 56 | 81 | 30 | 48 |
| 规则和 SVM | 163 | 58 | 82 | 41 | 62 |
| 原生 Ling 单条提问 | 63 | 27 | 10 | 19 | 39 |
| 原生 Ling 引用评论并读上下文 | 92 | 40 | 32 | 26 | 43 |
| 原生 Ling 两问均值 | 77 | 33 | 21 | 17 | 37 |
| 仅训练两问分数的缩放与偏置 | 136 | 60 | 79 | 29 | 42 |
| **微调 Ling 输出层** | **174** | **66** | **84** | **43** | **69** |

**主指标为整单选版。** 必须选中全部且仅有明确故障报告的版本。微调相对同提示双问原生，独对 102 单、独错 5 单。相对纯规则净多 23 单，差值 10.41 个百分点，95% 区间为 4.17 到 16.82。相对规则加 SVM 净多 11 单，区间为 −0.48 到 10.80。区间用仓库为单位配对重采样 5,000 次，仅作描述。

**前五与首条只考察 121 单有报告的工单。** 先要求整单选版正确，再要求每个应查版本都在指定名次内找回来源工单。100 单无明确报告只计入选版，澄清不算检索命中。完美选版在当前索引下也只有 97 单能进前五，60 单能排首条。

- 前五的 69 单中，单版故障为 50/82，双版为 19/39。双版上原生两问达到 22/39。原抽样里只需查一版的 23 单，微调和纯规则同为 13 单。补齐的 59 单中分别为 37 和 30 单。沿用之前的模型、规则与阈值。
- 以同一批工单比较前五结果，微调相对双问原生净多 32 单，95% 区间为 17.21 到 35.83 个百分点。对规则为 0.00 到 17.95，对规则加 SVM 为 −1.69 到 13.39。强对照仍有竞争力。
- 按每版一次计算，双问原生建议 320 次检索，误选 172 版、漏选 12 版。微调建议 162 次，误选 30 版、漏选 28 版。若业务最在意漏报，需要人工检查模型排除的版本。规则加 SVM 建议 153 次，误选 29 版、漏选 36 版。

## 如何复核数据和标注

训练集为 183 个仓库的 230 单。测试集为 206 个其他仓库的 221 单，同一工单只取一组按时间排列的真实评论，其中 81 组相邻。作者可能不同，版本可能指运行环境。明确报错、仍可复现和附和同一问题算有报告。单纯询问、建议、环境说明和已恢复不计。详见 `dialogue/protocol.txt` 与逐条 `labels.jsonl`。样本偏向简短的版本讨论，无法排除预训练见过原文。

Codex 协助清洗、初标、训练、核对来源和编写评测。三位隔离的同系列 AI 只看评论独立投票，逐位多数与初标整单一致 215/221。换用多数票，微调整单选版为 174/221，前五为 71/122。仍缺独立人工标注。发布时重取了 442 条评论，保存原文 SHA-256。可自愿联网运行 `python -B -S dialogue_source.py --id d149` 抽验一单。

同一仓库内按 `repo:owner/name is:issue "版本"` 调用 GitHub Issues 搜索，保留默认相关性排序前五的工单号。先对按编号摘要选定的 60 单查两版，再补齐初标或多数票标为故障的 115 个版本，最后查完其余 207 个版本。共 442 个检索位置，见 `dialogue/search*.jsonl`。这是同一测试集的补充验证。索引会变，查回原帖不能证明版本导致了故障或建议可以修复。

按实际检索位置拆开看，160 个报告版本里有 135 个在前五条找回原帖，282 个未报告故障的版本里也有 228 个找回。若只统计选中、有报告且找回的版本数，微调为 109/162 次建议检索，双问原生为 123/320，规则为 106/174，组合为 103/153。双问原生找回的相关版本总数更多。这个口径允许一单中部分命中，不能与整单得分混用。

## 在 GPU 上运行新工单和复训

将版本替换成同一占位符。对每条评论分别提问一次，再给模型两条评论并引用目标原文，反转第二问 A/B 的含义。原生分数取同向分差的均值，校准学两个缩放系数和一个偏置。微调另外学习每问各 1,536 维的输出层修正，共 3,075 个参数。训练集按仓库五折选正则化系数，取 0.03 后全量重训。分数大于零才选入。工单分支不加载 LoRA 或规则，也不输入仓库、版本先后大小及测试标签。

[官方基座](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)使用固定快照 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`。实测 Linux、Python 3.10、CUDA 11.8、单张 A40、NF4 双重量化、BF16 计算。先在 shell 设置 `RECIPE_GPU` 为所选设备 UUID。下载脚本依赖 Linux 文件锁，加载前请核查模型仓库的自定义代码。训练设置在 `dialogue/training.json`，执行逻辑在 `fit_dialogue.py`。首个示例读取随附的 `dialogue/dialogue-head.json`。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python dialogue_query.py --model "$MODEL" --repo example/app --turns "1.2.0 打不开" "升级到 1.2.1 正常了"
python fit_dialogue.py --model "$MODEL" --inputs dialogue/train-inputs.jsonl \
  --labels dialogue/train-labels.jsonl --output fitted
python fit_dialogue.py --model "$MODEL" --inputs dialogue/inputs.jsonl \
  --weights fitted/dialogue-head.json --output predicted
python -B -S search_replay.py --predictions predicted/external.jsonl --output fresh
```

原记录中，训练含加载耗时 349.09 秒，外测含加载 285.83 秒，峰值预留显存 10,834 MiB。批次和设备可能影响临界样本。两版必选其一的历史 63 单中，调整批次后原生为 61 或 62，单选微调为 62，旧 LoRA 为 60。该任务与上表分开报告。

## 选做练习 · 从“那它呢”到独立查询

`example.json` 先问 Python 3.9 发布日期，再问“那它什么时候停止维护”。QLoRA 输出“Python 3.9 停止维护的时间”。用 [CPU 评测包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-issue11-evaluation.zip) 中的 `data/` 与 `results/`，以及 [LoRA 权重包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-lifecycle-adapter.zip) 的 `adapter/`，放到本教程目录。保留当前脚本。首条可在 CPU 上运行，其余沿用刚才的 GPU 环境。配置 `train.json` 使用 rank 8、alpha 16，验证集选中第 120 步。

```bash
python -B -S evaluate.py score --split test --data-dir data \
  --predictions results/test/predictions.jsonl --output replay/cpu
python evaluate.py rewrite --model "$MODEL" --adapter adapter --dialogue example.json
python train_qlora.py --config train.json --model "$MODEL" --data-dir data --run-dir runs/train
python evaluate.py predict --split dev --model "$MODEL" --data-dir data \
  --train-run runs/train --output replay/dev
```

固定 BM25 的 120 条模板测试中，原生改写 nDCG@10 为 0.4680，拼接用户历史为 0.8165，QLoRA 为 0.8825。该分数仅用于生命周期追问。[完整实验与局限](https://github.com/cai-56/ling-cookbook/blob/6b7438d5efcf65e9c54ca2bbc6c4174970e12379/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite-zh.md) 和 [原 17 组离线复核包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-dialogue-20261214/ling-issue11-dialogue-20261214.zip) 保留全部历史材料。
