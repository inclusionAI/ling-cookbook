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

# 查对之后，何时该把另一条查询排到后面？

工单 [j212](https://github.com/vivominigame/issues/issues/213) 只有第 2 条评论明确报告故障。上版在第 71 次查询找回原帖，第 215 次又查了另一个版本。新版的两个位置是 87 和 436。一旦多查，普通覆盖还在，严格检索的得分却会消失。这个例子说明了为什么要同时训练和核查这两个目标。

## 用两条评论跑通流程

在本教程目录运行，或解压[轻量包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-joint-20261215/ling-issue11-joint-20261215.zip)。只需 Python 3.10+ 标准库。命令行运行 `python -B -S triage.py` 看示例，`python -B -S reproduce.py` 跑离线检查。两个命令都不会联网。

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```{code-cell} python
from pathlib import Path
import subprocess
import sys

def run(*args):
    subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", *args], check=True)

run("triage.py")
run("reproduce.py")
```

输出 `10` 表示第一条报告了故障，第二条已恢复。程序据此生成 `repo:owner/project is:issue "2.1.3"`。`00` 表示先澄清。`example.json` 保存了上面这对评论的真实 Ling 特征，刚才在 CPU 上执行了输出层推理。输入自己的评论需先提取特征。

## 固定搜索预算，同时看两个结果

每次搜索只给 GitHub 仓库名和带引号的一个版本号。把同一批 520 次实查的结果按各模型的顺序回放。把下面的 `budget` 改为 1 到 520 中的任意整数再运行。

```{code-cell} python
from triage import read
from evaluate_triage import report

snapshot = read("snapshot.json")
metrics, curves = report(snapshot)
budget = 100
for name in ("head1053+R", "calibrated+R", "refit+R", "report+R", "new+R"):
    series = curves[name]
    print(name, series["covered"][budget], series["strict"][budget],
          round(metrics["methods"][name]["mean"], 2), round(metrics["methods"][name]["mean_strict"], 2))
```

输出依次为方法、该预算普通覆盖单数、该预算严格通过单数、全预算平均普通覆盖和平均严格通过单数。

- 普通覆盖要求至少一个应查版本在搜索前五条中找回原帖。每单最多得 1 分。
- 严格通过要求有故障、只查全部应查版本且每次都找回原帖。一单只要多查了一个无关版本就会失分。260 单中 136 单有报告，其中 105 单具备严格找回条件。
- 固定每档请求数，哪怕继续查会导致严格失分也用完预算。均值对 1 到 520 次等权。查遍所有候选时，所有方法必然打平。检索次数相等，特征提取开销不同。

| 模型 | 普通@50 | 普通@100 | 严格@100 | 普通@200 | 普通均值 | 严格均值 |
|---|---:|---:|---:|---:|---:|---:|
| `native3+R` | 36 | 62 | 46 | 87 | 86.46 | 45.98 |
| `rules_svm+R` | 43 | 77 | 59 | 101 | 93.15 | 54.95 |
| `calibrated+R` | 44 | 73 | 54 | 98 | 92.57 | 52.61 |
| `head653+R` | 47 | 89 | 72 | 104 | 96.72 | 64.78 |
| `head1053+R` | 47 | 89 | 70 | 107 | 97.42 | 59.53 |
| `refit+R` | 46 | 89 | 70 | 107 | 97.60 | 60.21 |
| `report+R` | 46 | 90 | 72 | 107 | 97.33 | 61.31 |
| `transfer+R` | 47 | 88 | 70 | 108 | 97.46 | 64.99 |
| `new+R` | 46 | 90 | 73 | 107 | 97.53 | 67.58 |

上版、新版和调参规则加 SVM 分别平均覆盖 97.42、97.53、92.57 单，平均严格通过 59.53、67.58、52.61 单。

表中 `+R` 都使用上版公布的三项历史找回率。只按版本号首次出现前的字符分组，v/V 为 14.71%，其他英文字母为 29.01%，其余为 94.37%。每个模型先给出分数，取 sigmoid 后乘同一份 R，再将同单低分乘以 `1 − 0.75 × 高分`，最后统一排序。没有用本轮搜索结果预估命中率。

- `native3` 平均三个问法的原生 A/B 分差。`rules_svm` 把规则分数的一半加到字符 SVM 分数上。`calibrated` 按开发集五折调参。两种 SVM 都用全部 1,273 单训练。
- `head653` 是更早的模型。`head1053` 使用[上版](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-coverage-20261215)原始权重。`refit` 用本轮 1,273 单和上版超参数重训，检查增量数据的作用。
- `report` 只用新版分类投影，温度沿用 1.6。`transfer` 将本轮学到的成对排序层接到旧投影上。`new` 结合新版投影与排序层。后两项可分辨收益来自哪个训练环节。

| 新版减对照 | 普通均差 [95% 区间] | 严格均差 [95% 区间] | 普通胜/平/负 | 严格胜/平/负 |
|---|---:|---:|---:|---:|
| `head1053+R` | +0.11 [-0.61, +0.77] | +8.05 [+6.02, +10.11] | 140/287/93 | 477/23/20 |
| `refit+R` | -0.07 [-0.80, +0.59] | +7.37 [+5.40, +9.36] | 127/273/120 | 462/27/31 |
| `head653+R` | +0.81 [+0.06, +1.71] | +2.80 [+0.83, +4.91] | 246/226/48 | 390/76/54 |
| `calibrated+R` | +4.96 [+2.42, +7.67] | +14.97 [+9.87, +20.02] | 450/70/0 | 517/3/0 |
| `rules_svm+R` | +4.38 [+1.83, +7.05] | +12.63 [+7.65, +17.54] | 478/42/0 | 512/7/1 |
| `native3+R` | +11.07 [+7.61, +14.85] | +21.60 [+16.17, +26.92] | 477/43/0 | 514/6/0 |
| `report+R` | +0.20 [-0.22, +0.63] | +6.27 [+4.90, +7.70] | 145/301/74 | 467/32/21 |
| `transfer+R` | +0.07 [-0.59, +0.72] | +2.59 [+1.04, +4.28] | 111/276/133 | 416/41/63 |

按整个仓库成对重采样 5,000 次，每次重新计算两项均值差。区间是单项百分位区间，未校正多重比较。胜平负逐预算比较新版与对应行，邻近预算高度相关。普通覆盖对上版和两种规则加 SVM 的区间下限未全部高于零，尚不能断言稳定领先。严格检索对上版和两种规则加 SVM 的区间下限都高于零。

逐单模式可以不发请求，查询量没有固定。以阈值 -0.6 选择版本时，新版发出 168 次查询，严格通过 87 单，上版用 156 次通过 82 单。请用上面的严格均值比较同等预算。

**收益主要体现在哪里？** 与上版相比，普通均值多 0.11 单，严格均值多 8.05 单。相同训练数据下，普通均值少 0.07 单，严格均值多 7.37 单。把新排序层接到旧投影上，严格均值从 59.53 升到 64.99，换成新投影后为 67.58。上版在 50 次预算下仍多覆盖一单。请按你的请求上限核对曲线。

## 跟踪一次额外查询的代价

下表只挑三票一致且仅需查一个版本的工单。第一行展示推迟无关请求的效果，另两行分别看正确版本提前和推迟最多的例子。运行单元会按发言顺序打印两个位置。

| 工单 | 要查第几条 | 上版查对 / 误查位置 | 新版查对 / 误查位置 |
|---|---:|---:|---:|
| [j212](https://github.com/vivominigame/issues/issues/213) | 2 | 71 / 215 | 87 / 436 |
| [j014](https://github.com/xiaoquantou/jd_spider/issues/3) | 1 | 229 / 495 | 156 / 481 |
| [j246](https://github.com/mayabot/mynlp/issues/32) | 2 | 152 / 95 | 275 / 107 |

```{code-cell} python
for case in ['j212', 'j014', 'j246']:
    j = next(i for i, r in enumerate(snapshot["issues"]) if r["id"] == case)
    row = snapshot["issues"][j]
    print(case, row["url"], row["votes"], row["ranks"])
    for name in ("head1053+R", "new+R"):
        order = snapshot["orders"][name]
        print(name, [1 + order.index(2*j + i) for i in (0, 1)])
```

解压[轻量包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-joint-20261215/ling-issue11-joint-20261215.zip)后打开 `coverage.html`。在“严格检索”曲线上移动滑块，筛选只有一方得分的工单，检查两条评论和各自的查询位置。

## 在 CPU 上重训两个输出层

[完整包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-joint-20261215/ling-issue11-joint-cpu-20261215.zip)单独解压即可，包含三类 Ling 特征、原始评论片段、来源、旧模型、实查结果和逐条分数。建议另建 CPU 环境。轻量包只需执行 `python -B -S reproduce.py --bootstrap` 即可复算两项区间。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -B reproduce.py --refit --bootstrap
```

1. **提取特征。** 冻结 NF4 Ling，所有点分候选先替换为同一标记。前两种问法取末位表示，一种单看发言，一种加入上下文并交换答案顺序。第三种问法给出正反例，取第 17 层与末层。再对无提示的评论在第 10、19 层分别做词元均值池化。每条评论共四次前向计算，上版两次。模型不读取版本数值、项目名字段、工单号或搜索结果。
2. **学会判断故障。** `train_triage.py` 将六组 1,536 维表示分别归一化，和四个投影分数一起训练 9,221 个参数的逻辑回归。正则化系数为 0.14。按仓库分五折，每条开发评论都用未训练过该仓库的投影打分。最后用全体开发样本重训投影。
3. **学会排序。** 取有历史检索记录的 1,043 对折外分数。把自身分数、双方概率及交叉项输入共享的 9 参数排序层。训练时用平滑的两两分数比较近似名次。只有一个版本要查时，严格得分持续的预算数等于误查位置减去正确位置，最低为零。两个版本都需要时，从较晚命中开始得分。优化普通均值与 0.06 倍严格均值之和，并约束权重偏离初值的幅度。整个微调共 9,230 个参数。
4. **检查结果。** `comparison.py` 只读开发数据及无标签输入。`evaluate_triage.py` 才合并投票和本轮排名。`--refit` 比较权重、预测、逐单选择、所有排序和最终队列。跨设备浮点数可能有差异。

## 换一批训练仓库再试

看到外测结果后，额外做了一次训练样本敏感性检查。将开发仓库分成五组，每次去掉一组，重新训练新旧架构和调参规则加 SVM。外测仍用同样的 260 单和冻结的 R。相对等数据旧架构，严格均值五次都提升，幅度为 5.97 到 8.59 单。普通均值仅两次领先，差值在 −0.20 到 +0.25 单之间。两项相对调参规则加 SVM 均为五次领先。这些重训共享数据，不能视作五批独立外测。

完整包内另有 `python -B variance.py`，会写入 `variation-replay.json`，可与 `variation.json` 对照。输出中的 `history` 用被移出的历史工单回放，训练侧独立估计 R，`external` 用固定外测。保留本轮模型，未用这组检查重新选参。

## 来源、限制与 AI 使用

开发集有 1,211 个仓库、1,273 单。过去 220 单现已用于开发。外测另取 260 个仓库，每仓一单，评论遮蔽版本后与开发集无重复。两条发言可来自不同作者，145 对相邻。按日期、关键词、页面可达性和短数字上下文筛选。点分数字有时只是数值。找回已知原帖不代表故障已经解决。

我用 Codex 辅助实现、采样、训练、测试和撰写教程。最初只看首个命中，容易漏掉随后误查的代价，因此额外检查每个预算下的版本集合。三位隔离的同系列 AI 分别盲读随机顺序的评论，用逐条多数票计分，整单 256/260 三票一致，仍缺独立人工标签。全部 520 条原评论经另一个接口复核，实查结果按当时前五条保存。

完整包内 `blind/` 提供两份离线匿名答卷。仅向复核人提供对应的 `review-A.html` 或 `review-B.html`。按 `blind/说明.md` 汇总并裁决分歧，可用独立人工判断重新计算相同的曲线与区间。

## 在 GPU 上处理自己的输入

采用[官方模型](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)固定快照，先审阅其自定义代码。实测 Linux、Python 3.10、CUDA 11.8、单卡 A40、NF4 双重量化与 BF16。新测试集提取特征时峰值预留 10,838 MiB。在独立环境中把开头 JSON 示例保存成 `mine.jsonl`，一行一对。先设置环境变量 `RECIPE_GPU` 为所用显卡的 UUID，替换下方仓库名。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python encode_ling.py --model "$MODEL" --inputs mine.jsonl --output mine.bin
python -B -S triage.py --inputs mine.jsonl --states mine.bin --repo owner/project
```

加 `--budget 1` 生成一条优先请求。多个仓库时用 `--projects projects.json` 替换 `--repo`，文件形如 `{"demo1":"owner/project"}`。短数字会标出待核对，未自动剔除。中途改了内容或顺序时，请重新导出到新文件。输入 JSON 的缩进和键顺序不影响摘要。

要从基座重新生成完整包的两批特征，可在上述环境另执行下列命令。最后一步检查生成的顺序和选择是否与记录完全一致。硬件、量化和分批方式都可能影响结果。

```bash
python encode_ling.py --model "$MODEL" --inputs records/dev-inputs.jsonl --output train-new.bin
python encode_ling.py --model "$MODEL" --inputs records/test-inputs.jsonl --output test-new.bin
python train_triage.py --states train-new.bin --output trained.json
python -B comparison.py --states test-new.bin --weights trained.json --output scored.json
python -B -S evaluate_triage.py --predictions scored.json
```

[上版训练与评测](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-coverage-20261215) · [早期双问和三问实验](https://github.com/cai-56/ling-cookbook/blob/b377e82060dbb462e52deb461a60dd67fb881aaa/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite-zh.md) · [早期训练和逐条记录](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-reviewed-20261215) · [生成式 QLoRA 与独立评测](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
