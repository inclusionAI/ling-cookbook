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

[这条工单](https://github.com/aqiu817/magpie-atomcode/issues/6)先说 0.3.1 超时，随后有人问 0.3.5 为什么还没合并。若要检索有故障报告的版本，第二条不该触发搜索。原生双问、上一版微调和规则加 SVM 都查了两个版本。新输出层只生成 `repo:aqiu817/magpie-atomcode is:issue "0.3.1"`。

输入是同一工单中按时间排列的两条评论。每条含一个不同的点分版本号，可能是运行环境。判断每条是否明确报告故障，再把选中的版本写入检索式。两条都报告就分别查，都没有就先澄清。这里微调的是**选哪些版本**，查询格式由程序生成。文末另有用 QLoRA 生成完整检索句的练习。

## 在新仓库里，微调的收益来自哪里？

[下载含特征的复核包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-cpu-20261215/ling-issue11-cpu-20261215.zip)，解压后打开 **新工单复核.html**。先把对照切换成“上版输出层”，输入 `n059` 看刚才的纠正，再看 [n185](https://github.com/threatexpert/ProxyLane/issues/12)。上一版选对了 1.5.1，新版把两条都略过。默认策略优先减少多查，切换“优先召回”可以观察另一组取舍。

**主要结果**　新输出层选对 156/202 单，原生同提示双问 67 单，规则加字符 SVM 为 131 单。相对组合多对 25 单，其中 24 单来自正确澄清。有明确报告的 116 单只多对 1 单。若最怕漏掉报告，需审查模型排除的版本。

| 方法 | 整单 /202 | 有报告 /116 | 应澄清 /86 | 误选版本 | 漏选版本 |
|---|---:|---:|---:|---:|---:|
| 纯规则 | 127 | 75 | 52 | 54 | 26 |
| 字符 SVM | 117 | 63 | 54 | 57 | 41 |
| 规则加 SVM | 131 | 79 | 52 | 50 | 25 |
| 原生，单条提问 | 66 | 56 | 10 | 175 | 15 |
| 原生，引用评论读上下文 | 78 | 56 | 22 | 132 | 21 |
| 原生，同提示双问 | 67 | 55 | 12 | 154 | 15 |
| 仅校准原生分数 | 114 | 41 | 73 | 34 | 70 |
| 上一版输出层，230 单训练 | 154 | 77 | 77 | 21 | 30 |
| **新版输出层，451 单训练** | 156 | 80 | 76 | 21 | 27 |
| 新版，优先召回 | 152 | 81 | 71 | 29 | 23 |
| 组合，优先召回 | 125 | 79 | 46 | 69 | 16 |

两条判断都正确才计一单。后两列按版本计数，共 149 个应查版本、255 个其他版本。新版相对双问原生独对 100 单、独错 11 单，净增 44.06 个百分点。相对组合独对 44 单、独错 19 单，净增 12.38 个百分点，95% 区间为 4.95 到 19.80。相对上一版独对 12 单、独错 10 单，净增仅 0.99 个百分点，区间为 −3.47 到 5.45。每个仓库只有一单，配对重采样 5,000 次，区间仅作描述。**新旧微调的差异仍不确定。**

## 从保存的预测复算

在教程目录用 Python 3.10+ 运行。此单元只用标准库。程序逐条核对摘要，重新训练传统对照并输出每单结果。终端也可直接运行 `python -B -S fresh_check.py`。

```{code-cell} python
import json
from pathlib import Path
import subprocess
import sys

def run(*args):
    subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", *args], check=True)

run("fresh_check.py")
run("challenge.py")
run("fresh_view.py", "--output", "fresh-replay/issues.html")
run("dialogue_query.py", "--id", "n059")
run("dialogue_query.py", "--id", "n185")
report = json.loads(Path("fresh-replay/results.json").read_bytes())
print(report["slices"]["all"], report["paired"]["hybrid"])
```

**训练和外测严格分开。** 本轮将之前的 230 单训练和 221 单历史测试合为 451 单开发数据，来自 389 个仓库。新版只在另外 202 个仓库评测。其中 138 单来自新搜索，64 单来自以前索引但未评分的候选。新搜索子集上，新旧微调同为 102/138，组合 91/138。有 68 对相邻评论，96 对超过上轮长度限制。不同作者和组件可能混在同一工单。排除训练仓库和遮蔽数字后重复的评论，保留每仓库一单，不能推断线上故障比例或排除预训练见过原帖。

Codex 协助数据清洗、训练和复核。三位隔离的同系列 AI 评审按不同随机顺序只看评论。可复现、仍存在、明确附和记为报告，建议、纯提问、环境说明及已恢复不计。逐位多数票为参考。195 单三票一致，其中新版 153 单正确，组合 127 单。尚未做独立人工验证。每条评论保留公开来源、时间及摘要。已用 GitHub REST API 复核全部 404 条评论。可联网抽验 `python -B -S dialogue_source.py --id n059`。

## 用 CPU 重新训练 3,075 个参数

先遮掉版本，针对每条评论问一次，再提供两条评论并引用目标原文，第二问反转 A/B 含义。同一冻结的 Ling 生成两组 1,536 维表示和原生分差。原生双问取同向分差均值，校准仅训练两个缩放系数与偏置，微调额外学习两组输出投影。推理不使用规则、仓库信息、版本大小或旧 LoRA。

解压包内 `cache/` 保存这两次真实 GPU 前向的末位隐藏状态与分差。CPU 环境只需另装 PyTorch，实测 Windows 上 PyTorch 2.9.1、单 CPU 线程。每批特征附带输入、代码和二进制摘要。安装后在解压目录运行下列命令，开发集按仓库五折重新选正则系数并全量训练，再读取外测特征做无标签预测。运行 `python -B -S -m unittest discover` 可检查评分边界。

```bash
python -B -S refit.py export
python -B refit.py fit
python -B refit.py predict
python -B -S fresh_check.py --predictions work/scores.jsonl --weights work/head.json --output refitted
```

本次训练不含导入约 7.7 秒，选择的正则系数为 0.03。默认分差大于零才查。召回优先阈值只在训练集折外分数上设定，目标为 90% 召回。新版外测实际由 81.9% 提至 84.6%，仍未达到 90%。漏报从 27 降到 23，误选从 21 增到 29。原生双问仅漏 15 版，同时多查 154 版。不同设备可能产生细小浮点差异。

## 看到主结果后追加的检验

不更改主模型、标签或阈值。将规则权重与 SVM 阈值组合成 205 种配置，仅按开发集五折整单正确数选择。选中规则权重 0.5、阈值 −0.05，外测 130/202。原始组合得分更高，主表沿用原先的对照。

另对 116 单有故障报告的工单，实查全部 149 个应查版本。必须整单选对，且每个版本的查询都在同仓库 GitHub Issue 搜索前五名找回原帖。新版微调和规则加 SVM 均为 59/116，两者各自独对 14 单。上版微调为 55 单，双问原生为 40 单。即使选版全对，也只有 88 单能通过这项检验。找回已知来源不能证明已经定位根因或解决故障。

## 从官方基座重新提取特征

[官方基座](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)固定到 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`。实测 Linux、Python 3.10、CUDA 11.8、单张 A40、NF4 双重量化、BF16 计算。先设置 `RECIPE_GPU` 为所选设备 UUID。下载脚本需要 Linux 文件锁。加载前请先核查模型仓库的自定义代码。两次特征提取含加载分别为 454.11 秒和 331.49 秒，最高预留显存 10,838 MiB。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
```

```bash
python -B -S refit.py export
python cache_ling.py --model "$MODEL" --inputs work/dev-inputs.jsonl --output gpu-cache/dev
python cache_ling.py --model "$MODEL" --inputs work/test-inputs.jsonl --output gpu-cache/test
python refit.py fit --cache gpu-cache --output gpu-refit
python refit.py predict --cache gpu-cache --output gpu-refit
python -B -S fresh_check.py --predictions gpu-refit/scores.jsonl --weights gpu-refit/head.json --output gpu-check
python dialogue_query.py --model "$MODEL" --repo example/app --policy updated --turns "1.2.0 打不开" "1.2.1 还会吗？"
```

最后一条命令使用随包发布的新版输出层，改成 `--policy recall` 可使用召回优先阈值。省略该选项会沿用旧权重，便于复现原教程。

## 历史对照 · 221 单选版和实际检索

下面只读原先发布的预测和检索记录。旧输出层用 230 单训练，另测 221 单，旧微调选对 174 单、原生双问 77 单、组合 163 单。在 121 单有报告的工单中，要求整单选对且每个版本都在前五找回原帖，分别为 69、37、62 单。该批已用于新版训练，不能与新版外测相加。另有 63 单的历史强制单选实验，原生随批次为 61 或 62 单，单选微调为 62 单，原 LoRA 为 60 单。[历史教程和完整分组](https://github.com/cai-56/ling-cookbook/blob/7afd8e33e67476659ef787baa4416db8dee3acd7/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite-zh.md)。

```{code-cell} python
from dialogue_query import replay

for case in ["d149", "d011", "d131", "d004"]:
    sample = replay(case)
    print(case, *sample["turns"], sep=" | ")
    print(sample["advice"], [q["query"] for q in sample["searches"]])
    print("Ling / tuned / label", sample["native"], sample["selected"], sample["annotated"])
```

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
