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

# 查 100 次，能找回多少个工单？

[工单 c074](https://github.com/jd-opensource/nutui/issues/1551) 先有人反馈升级到 3.5.6 仍有问题，下一人询问原因并提供自己的 3.6.32 环境。在 220 个仓库各出一单的队列里，上版排到第 107 次才查 3.5.6，新版排在第 62 次。预算只够查 100 次时，这一单就有了区别。

## 用两条评论跑通流程

在本教程目录运行，或解压[轻量包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-coverage-20261215/ling-issue11-coverage-20261215.zip)。只需 Python 3.10+ 标准库。命令行运行 `python -B -S triage.py` 看示例，`python -B -S reproduce.py` 跑离线检查。两个命令都不会联网。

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

## 同样的调度下比较普通覆盖

一次请求搜索同仓库的一个版本。只有被参考票认定为故障报告的版本在前五条找回原帖，才算这单被覆盖。一个工单最多计一次。按优先级取前 B 次请求，预算从 1 到 440 各算一次，再等权平均。打开包内 `coverage.html` 可比较任意预算，查看仅一方覆盖的原文。

```{code-cell} python
from evaluate_triage import report
from triage import read

snapshot = read(Path("snapshot.json"))
summary, curves = report(snapshot)
budget = 100
for key in ("native", "calibrated+R", "head653", "head653+R", "new", "new+R"):
    stats = summary["methods"][key]
    print(key, "covered", curves[key]["covered"][budget],
          "mean", round(stats["mean"], 2), "strict", stats["strict"])
```

**R 是从历史搜索记录估计的找回率。** 在旧数据里，紧接 v 或 V 的数字与紧接其他英文字母的数字，按纯数字版本检索时较难找回原帖。我们只用候选数字首次出现之前的一个字符分三组。823 个历史工单提供 1,646 次搜索，组内以（找回次数 + 1）除以（查询次数 + 2）。三组约为 14.7%、29.0%、94.4%。这是样本中的关联，数字较短时也可能是性能指标。没有使用本轮的结果、仓库名、问题编号或版本新旧来训练排序。

输出层在屏蔽版本号后估计报告概率。乘以 R 得到排序分数。为减少同单重复请求，所有下表方法都让较小的分数乘以 `1 − 0.75 × 较大分数`，并列按工单标识与位置的摘要排序。查询预算未计模型计算成本。

| 相同调度 | 查 50 次 | 查 100 次 | 查 200 次 | 平均覆盖 | 逐单严格通过 /129 | 逐单查询数 |
|---|---:|---:|---:|---:|---:|---:|
| 原生双问 | 34 | 56 | 76 | 73.63 | 40 | 325 |
| 调参规则加 SVM | 35 | 64 | 99 | 82.57 | 65 | 163 |
| 调参规则加 SVM + R | 40 | 73 | 98 | 84.53 | 65 | 163 |
| 230 单旧版 | 36 | 71 | 97 | 83.96 | 71 | 145 |
| 451 单旧版 | 34 | 69 | 98 | 83.44 | 64 | 129 |
| 653 单上版 | 38 | 71 | 97 | 83.43 | 67 | 135 |
| 230 单旧版 + R | 39 | 77 | 98 | 85.64 | 71 | 145 |
| 451 单旧版 + R | 39 | 76 | 99 | 85.39 | 64 | 129 |
| 653 单上版 + R | 41 | 80 | 98 | 85.40 | 67 | 135 |
| 仅新版输出层 | 37 | 70 | 97 | 83.76 | 74 | 153 |
| **新版输出层 + R** | 40 | 77 | 97 | 86.01 | 74 | 153 |

**如何读表。** 新版较发布过的 653 单上版平均多覆盖 2.58 单，按仓库配对重采样 5,000 次的 95% 区间为 [+0.99, +4.34]。440 档中领先 358 档、持平 76 档、落后 6 档，各档相互关联。关掉 R，新版仅领先 0.33 单。两边都加 R，新版领先 0.61 单，区间 [−0.19, +1.58] 包含零。查 100 次时上版加 R 还多覆盖 3 单。主要收益来自估计找回率，单独更换输出层的优势仍不确定。只按 R 排序的平均覆盖为 61.50。

**最后两列另计。** 逐单模式按开发集阈值选中所有明确报告故障的版本，不得多选，且每个版本都要在前五条找回原帖。129 单有故障报告，最多能完整找回 95 单。新版多发 18 次请求，严格通过 74 单，超过上版的 67 单。改成每档预算都强制用完时，平均严格通过数为 52.37，低于上版 56.08。若漏查和误查代价高，请单独查看严格曲线。

## 查一条成功样例，再看一次退步

```{code-cell} python
for name in ("c074", "c189"):
    j = next(i for i, row in enumerate(snapshot["issues"]) if row["id"] == name)
    print(name, snapshot["issues"][j]["url"])
    for key in ("head653", "head653+R", "new", "new+R"):
        position = 1 + snapshot["orders"][key].index(2 * j)
        print("  ", key, "first comment at", position)
```

[c189](https://github.com/agentscope-ai/AgentTeams/issues/809) 的第一条评论把同一个版本写成 `v1.1.2` 和 `1.1.2`。R 只看第一次出现，压低了实际能找回的请求。它从上版第 58 次掉到新版第 226 次。只看 c074 也会漏掉风险，新版逐单模式多选了该单第二个版本。已知来源检索无法证明故障得到解决。

## 复现训练

[完整包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-coverage-20261215/ling-issue11-reproduce-20261215.zip) 可以独立解压，不需要叠加轻量包。它提供固定基座特征、旧权重、评论与投票、查询结果和预先写下的比较方案。用干净的 CPU 环境执行以下命令。只想复算区间可运行 `python -B -S reproduce.py --bootstrap`。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -B reproduce.py --refit --bootstrap
```

- `train_triage.py` 在冻结 NF4 Ling 的两个 1,536 维末位表示上学习 3,072 个投影系数、两个 A/B 分差系数和一个偏置。两次提问分别只看目标评论和加入上下文后反转选项。按仓库五折，`config.json` 中的 60 种组合按折外普通覆盖选择。最终正则 0.05、对侧系数 0、温度 1.6。逐单阈值 −0.2 在整单正确数接近最优的范围内按严格检索选择。
- `comparison.py` 只读开发数据与无标签输入，生成所有方法的分数。`evaluate_triage.py` 再读取投票和实查排名。用 `python -B -S evaluate_triage.py --budget 50` 换预算。`--refit` 会比对权重、预测、全部排序、逐单决策与实际队列。跨环境浮点运算可能有差异。
- 训练数据为 991 个仓库的 1,053 单。原 230 单沿用初标，已评过的 221、202、240 和 160 单只作开发，按既有三票多数确定参考。新测的 220 个仓库与训练仓库无交集，排除版本遮蔽后重复的评论。日期、检索词和可访问页面限制抽样。允许不同作者，88 对评论相邻。每条评论只允许一种点分数字，两条候选不同。对短数字增加上下文筛选，仍需检查含义。
- Codex 辅助收集、实现、训练、测试和编写教程。三位隔离的同系列 AI 各自按不同顺序盲读，逐条多数票计分，199 单三票完全一致。尚无独立人工标签。440 条原评论经另一接口核验，440 次 GitHub 检索都保存了前五条结果。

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
python -B -S comparison.py --states test-new.bin --weights trained.json --output scored.json
python -B -S evaluate_triage.py --predictions scored.json
```

[早期双问和三问实验](https://github.com/cai-56/ling-cookbook/blob/b377e82060dbb462e52deb461a60dd67fb881aaa/src/guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite/zh-lifecycle-query-rewrite-zh.md) · [早期训练和逐条记录](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-reviewed-20261215) · [生成式 QLoRA 与独立评测](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
