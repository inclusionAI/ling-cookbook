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

# 用 Ling-3.0-tiny 判断哪些版本值得检索

[工单 p131](https://github.com/vocoder712/OpenUtauMobile/issues/5) 的两条评论都用了问号。第一条问 1.0.7 是否仍有问题，第二条描述 1.1.3 已开权限但依旧失败。原生双问、规则加 SVM 和两版旧输出层都想查两次。新模型只查第二条，搜索前五条的第 4 位是原帖。

```text
repo:vocoder712/openutaumobile is:issue "1.1.3"
```

再看 [p016](https://github.com/yuping1989/YPTabBarController/issues/31)。第一条说 2.4.1 仍未解决，第二条说 2.4.3 修好了。新版把两条都略过，旧版与规则组合能找对第一条。对于漏报代价高的业务，需复核被略过的版本。

输入是同一工单中两条按时间排列的中文评论，作者可能不同。每条含一个点分版本候选，两条数字不同。简单匹配也会提取到性能指标。模型学习是否明确报告故障，程序用所选版本和仓库名拼出搜索式。没有明确报告时先澄清。版本可能指运行环境，输出不用于判定故障根因。

## 先用标准库复算

在本教程目录用 Python 3.10+ 执行。每个快照只有打分所需的查询顺序、判断、来源和检索排名。下面重算 100 次查询的结果以及全部预算的平均值。命令行可运行 `python -B -S pair_replay.py --bootstrap` 复算区间。

```{code-cell} python
from pathlib import Path
from pair_replay import replay

for snapshot in ("pair_snapshot.json", "priority_snapshot.json"):
    r, curves = replay(Path(snapshot))
    print(snapshot, r["n"], "issues,", r["positive"], "with a report")
    for method in ("native", "hybrid451", "hybrid", "control", "old230",
                   "old451", "old230Policy", "old451Policy", "raw", "tuned"):
        row = r["methods"][method]
        print(method, "at 100", curves[method]["issues"][100],
              "mean", row["avg"], "strict", row["strict"])
```

打开[复核包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-reviewed-20261215/ling-issue11-reviewed-20261215.zip)内的 **成对检索复核.html** 或 **双问排序复核.html**，切换基线、查询次数和“仅对照严格通过”，查看模型犯错的原文。打开页面和计分不用联网，点击来源链接才访问 GitHub。

## 分开回答两个问题

**逐单检索**要求只选中全部明确报告故障的版本，且每个选中的版本都在同仓库 GitHub Issue 搜索前五条找回原帖。多选、漏选、未找回都失败。没有报告的工单不进入这个分母。

**批量排序**给每个版本一次检索机会，按分数由高到低取前 B 个。一个工单只要有一个应查版本找回原帖就计一次覆盖。两个版本都值得查时，第二次请求对工单覆盖的价值可能较低。我们保留较高分数，将较低的概率乘以 `1 − 0.75 × 较高概率`。平均覆盖对 1 到 2N 次查询的每一档等权，比较的是检索请求数，没有把模型计算成本算在内。

表中严格通过和整单选对按逐单策略计分。漏选和误选按版本计数。原分数行按零阈值决定是否搜索，新策略行使用专门的逐单输出层。第一批额外的原生三问平均覆盖 89.10 单，严格通过 44 单。

### 第一批 · 240 个新仓库

| 方案 | 查 100 次覆盖 | 平均覆盖 | 严格通过 /143 | 整单选对 /240 | 漏选 | 误选 |
|---|---:|---:|---:|---:|---:|---:|
| 原生双问 | 68 | 90.84 | 50 | 77 | 13 | 199 |
| 早期规则加 SVM（451） | 67 | 95.56 | 79 | 163 | 37 | 48 |
| 重训规则加 SVM（653） | 66 | 96.35 | 76 | 168 | 43 | 35 |
| 开发集调参组合（653） | 72 | 98.62 | 78 | 167 | 35 | 48 |
| 旧输出层（230） | 77 | 101.29 | 84 | 190 | 35 | 17 |
| 旧输出层（451） | 72 | 100.21 | 85 | 191 | 36 | 15 |
| 230 单模型加同款调度 | 85 | 103.25 | 84 | 190 | 35 | 17 |
| 451 单模型加同款调度 | 84 | 102.49 | 85 | 191 | 36 | 15 |
| 新排序模型原分数 | 78 | 100.82 | 86 | 189 | 35 | 18 |
| **新策略** | 87 | 103.18 | 91 | 199 | 28 | 15 |

**严格检索**比原 451 单组合多通过 12 单。与在全部 653 单上重新训练并调参的传统组合相比，微调独对 24 单、独错 11 单，净增 9.09 个百分点，配对重采样 95% 区间为 +1.40 到 +17.48。即便选版全对也只有 118/143 单可以找回全部来源。

**批量排序**相对 230 单旧版从 101.29 提至 103.18，但旧版采用同样调度达到 103.25。新版按原始分数仅 100.82。调度本身贡献很大。这是我们另开第二批、专门检验原始分数的原因。

### 第二批 · 再取 160 个不同的仓库

看到第一批结果后，我们保留逐单模型，重新设计排序训练。没有把第一批用于拟合、选阈值或评估第二批的新排序权重。两批分别报告。第二批只跑双问，区间计算跳过未运行的原生三问，修正前后预测逐字节相同。

| 方案 | 查 100 次覆盖 | 平均覆盖 | 严格通过 /84 | 整单选对 /160 | 漏选 | 误选 |
|---|---:|---:|---:|---:|---:|---:|
| 原生双问 | 44 | 49.15 | 28 | 51 | 10 | 123 |
| 早期规则加 SVM（451） | 52 | 51.72 | 35 | 113 | 32 | 22 |
| 重训规则加 SVM（653） | 52 | 52.37 | 34 | 110 | 36 | 20 |
| 开发集调参组合（653） | 52 | 53.89 | 35 | 110 | 32 | 24 |
| 旧输出层（230） | 60 | 56.18 | 45 | 133 | 22 | 7 |
| 旧输出层（451） | 57 | 56.03 | 44 | 131 | 21 | 8 |
| 230 单模型加同款调度 | 61 | 56.69 | 45 | 133 | 22 | 7 |
| 451 单模型加同款调度 | 61 | 56.81 | 44 | 131 | 21 | 8 |
| 新排序模型原分数 | 60 | 56.29 | 45 | 130 | 21 | 10 |
| **新策略** | 61 | 56.38 | 47 | 130 | 17 | 13 |

**只看排序分数**，双问模型比 230 和 451 单旧模型平均多覆盖 0.11 和 0.27 单，95% 区间分别为 [−0.70, +1.01] 和 [−0.52, +1.16]。和调参组合的原分数相比，多覆盖 3.47 单，区间为 [+1.25, +5.90]。三种输出层采用同一调度后，查 100 次都覆盖 61 单。全预算平均新版分别落后 0.31 和 0.44 单，两项区间均包含零。暂不能认定新版排序稳定胜过两版旧模型。

**逐单严格检索**通过 47/84 单。调参组合通过 35 单，新版独对 14 单、独错 2 单，净增 14.29 个百分点，区间为 [+5.95, +23.81]。两者分别发出 101 和 97 个请求。最多能找回全部版本的有 61 单。只看相邻评论，两批分别是 41/64 对 35/64、23/40 对 17/40。第二批按开发集阈值直接用排序器判断可通过 49 单，但多用 5 次请求，仍然按原方案报告 47 单。整单选对数低于两版旧模型。

### 同样的查询次数，能完整找回多少单

补充分析沿用每一档的请求顺序。只要多查一条未报告的版本，已完整找回的工单也会失去这分。下表是所有预算下的平均严格通过数，与上面逐单设阈值的通过数分开计算。

| 检索批次 | 新策略 | 230 同调度 | 451 同调度 | 调参组合 |
|---|---:|---:|---:|---:|
| 第一批 · 1 到 480 次 | 63.53 | 64.93 | 62.92 | 59.18 |
| 第二批 · 1 到 320 次 | 38.88 | 35.20 | 34.85 | 30.93 |

第二批相对两个同调度旧版的配对差值区间为 [+1.53, +5.89] 和 [+2.30, +5.84]。第一批分别为 [−3.12, +0.29] 和 [−1.18, +2.42]。这是看完主结果后对已有曲线的补充核算。只关心触达的工单数时，可保留原排序。要求版本齐全且无误查时，可优先试用第二批的双问排序器。

### 先检查点分数字是不是版本

采样只检查了数字形式。第二批的 [u001](https://github.com/whai362/PSENet/issues/45) 把帧率写成 0.6 和 2.3，[u123](https://github.com/eriklindernoren/PyTorch-YOLOv3/issues/202) 写的是 mAP。这些数值也能匹配表达式。主表保留原始样本与分母。事后只保留两条评论都含至少三段点分数字的工单，重新计算严格通过数。

| 样本 | 原生双问 | 调参组合 | 230 单旧版 | 451 单旧版 | 新逐单模型 |
|---|---:|---:|---:|---:|---:|
| 第一批 99 单，有报告 58 单 | 21 | 36 | 42 | 41 | 45 |
| 第二批 68 单，有报告 35 单 | 13 | 13 | 21 | 20 | 22 |

以上检查会排除真实的两段版本，也不能保证所有长数字都是版本。另将原生双问的单一判断阈值在每批完整测试数据上遍历，取事后最有利结果也只通过 71 和 30 单。这个参照只用来检验改变阈值能否解释微调增益。没有给部署选择该阈值。

在最新版主包中运行 `python -B -S version_review.py` 可复核两表及原生上限。处理自己的数据前，可执行 `python -B -S version_review.py --inputs incoming.jsonl --out mine`，把短数字和格式不合要求的记录放到 `mine/review.jsonl` 等待人工确认。只对保留的 `mine/test-inputs.jsonl` 提取特征。

## 如何训练

原 230 单训练集加上历史 221 和 202 单外测，合计 591 个仓库的 653 单。前 230 单沿用初标，后两批按已有的三位盲读评审逐条多数票，其中 221 单有 6 单与初标不同。按仓库五折选参数。只有后两批共 423 单带旧搜索快照，用于比较折外检索效果。两批新评测均排除了旧仓库和遮蔽版本后重复的评论，每仓库取一单。

1. 冻结 NF4 Ling。把版本号替换成占位符。分别只读目标评论，以及在上下文中反向提问。两组末位表示各 1,536 维。原生双问取对齐后的 A/B 分差均值。逐单输出层学习两个投影、两个分差系数和一个偏置，共 3,075 个参数。训练集选择正则系数 0.01，判断阈值为 −0.2。
2. 第一批排序曾多跑一次针对报告归属的提问，另取末层与往前六层的状态。在折外数据上按调度后覆盖挑选。第二批按调度前覆盖挑选。新排序器只需要原来的两问，把目标表示减去另一条表示的 0.3 倍。损失用 35% 单条二分类和 65% 正负样本成对排序，让故障报告排在无报告之前。逐单策略继续使用原阈值。
3. 规则、字符 SVM、相加方案和开发集调参方案共用相同检索结果。调参组合也能调整权重、尺度、阈值和调度。所有投影都不读仓库名、问题编号、规则分数或版本大小。

每批由三位隔离的同系列 AI 读者以不同顺序盲判，两批分别有 225 和 146 单三票一致。参考来自 AI，尚无独立人工结果。每条评论的时间、正文摘要都通过另一个接口核对。抽样受检索词、日期和可访问页面限制。位置相邻的两条评论只占子集。已知原帖检索不代表成功修复。区间按仓库配对重采样 5,000 次，只作描述性分析。Codex 辅助了收集、训练、实现、复算与写作。

## 从复算到处理新工单

在[主包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-reviewed-20261215/ling-issue11-reviewed-20261215.zip)解压目录运行以下命令。第一步对照逐条预测，检查它们能否重新生成 Notebook 用到的紧凑快照。第二批的完整预测放在 `reserve-report/`。不需要显卡或第三方库。

主包附带一条示例的实测 GPU 特征。解压后可先运行下面的命令，只需 Python 标准库。实测返回 `10`，只查 `2.1.3`。特征提取后请保持输入文件原样。

```bash
python -B -S priority_queue.py --data demo --repo owner/project --output demo-check.jsonl
python -B -S pair_replay.py --rebuild
python -B -S pair_replay.py --snapshot priority_snapshot.json --rebuild
python -B -S budget_check.py --output checked-first
python -B -S -m unittest discover
```

将[特征包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-paired-20261215/ling-issue11-states-20261215.zip)解压到同一目录。重训用 CPU 和 PyTorch 2.9.1。对缓存特征推理只用标准库。下面最后两行分别生成逐单判断和批量检索清单，不会自动发起请求。

```bash
python -B train_pair.py --output cpu.json
python -B rank_fit.py --output cpu-rank.json
python -B -S predict_pair.py --weights cpu.json --output cpu.jsonl
python -B -S budget_check.py --predictions cpu.jsonl --output cpu-first
python -B -S reserve_check.py --strict cpu.json --ranking cpu-rank.json --output cpu-second
python -B -S priority_queue.py --output decisions.jsonl
python -B -S priority_queue.py --budget 100 --output requests.jsonl
```

加 `--budget 100 --order-by old451Policy` 可沿用 451 单旧模型的同款调度。`old230Policy`、`old230`、`old451` 和 `raw` 分别对应早期同调度、两版原分数和新排序原分数。只改变请求顺序，`strict_selected` 仍由新逐单模型给出。

## 在 GPU 上重提特征

从[官方基座](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)的 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4` 版本开始，先审阅自定义代码。实测 Linux、Python 3.10、CUDA 11.8、A40 单卡、NF4 双重量化和 BF16，单次运行最高预留 10,838 MiB。先把 `RECIPE_GPU` 设为选用设备的 UUID。使用干净的主包副本，提取结束后重跑上面的 CPU 训练步骤。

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
python cache_ling.py --model "$MODEL" --inputs work/dev-inputs.jsonl --output experiment/cache/first
python cache_ling.py --model "$MODEL" --inputs work/test-inputs.jsonl --output experiment/cache/second
python perspective.py --model "$MODEL" --inputs experiment/dev-inputs.jsonl --output experiment/cache/devplus
python cache_ling.py --model "$MODEL" --inputs experiment/test-inputs.jsonl --output experiment/cache/test
python perspective.py --model "$MODEL" --inputs experiment/test-inputs.jsonl --output experiment/cache/testplus
python cache_ling.py --model "$MODEL" --inputs reserve/test-inputs.jsonl --output reserve/cache/test
```

自己的新工单每行一个 JSON 对象，保存到 `mine/test-inputs.jsonl`。第二批选出的双问排序器与逐单模型共用特征，只需提取一次。替换仓库名，再按需加 `--budget`。

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```bash
python cache_ling.py --model "$MODEL" --inputs mine/test-inputs.jsonl --output mine/cache/test
python -B -S priority_queue.py --data mine --repo owner/project --output mine/actions.jsonl
```

## 早期实验 · 以下两批已进入训练

下列单元保留旧权重和当时的测试记录。先复算历史 202 单，再复算 221 单。这些结果不计入本次外测。[原教程](https://github.com/cai-56/ling-cookbook/blob/f99404bedb447c9a672df8cfa1cc6b271f56bb7e/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite-zh.md) 中保留采样口径、替代阈值和失败分析。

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
