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

# 多轮检索改写｜升级后好了，还要查新版本吗？

[Parakeet 的一段讨论](https://github.com/PaddlePaddle/Parakeet/issues/121#issuecomment-867291658)里，用户找不到 1.2 的参考音频。[回复](https://github.com/PaddlePaddle/Parakeet/issues/121#issuecomment-867917066)说 1.3 补上了。只抄最后一条发言会先查 1.3。对话里需要定位的是 1.2 缺文件，能独立执行的查询应先写 `repo:paddlepaddle/parakeet is:issue "1.2"`。

这两种写法在归档里都把原帖排第一，**查对版本**才是难点。接下来用 Ling-3.0-tiny 练习三件事。先从两轮发言判断故障归属，再按预算决定查询顺序，最后检验能否在另一张旧工单里找到同类问题。

**先跑一遍。** 在教程目录执行 `python -B -S walkthrough.py`，或者从上到下运行下面的单元。七个单元都只用 Python 标准库，已在 64 位 Python 3.11 和 3.13 测试。教学缓存和适配器已随 PR 提供，无需联网、显卡或额外下载。命令行追加 `--out saved` 可以保存两份适配器。Notebook 用临时目录，最后清理自己创建的输出。

**先看模型会在哪里犯错。** 在 PR 的教程目录运行 `python -B -S role_check.py --demo`，对比 `upgrade` 和 `regression`。第 5 节检查换个代号能否稳定选版。第 7 节可以用 CPU 试自己的两句话。

## 1　亲手训练一个 LoRA

程序把两个不同的点分数字当作候选版本，按出现次序记作甲和乙。它会把地址或指标也提进来，例如 b001 的地址和 b009 的 mAP 数值。即使判为无故障，这类负例依然会消耗查询预算。依次用 `10`、`01`、`11`、`00` 表示只有甲报障、只有乙报障、两版都报障、没有足够证据。建议换版、单列运行环境和换版恢复都容易被误判。训练代码把这四个状态映射到词表中的 A、B、C、D。

这一步真正更新输出层的低秩参数。我们预先让 NF4 量化的百灵读完每条输入，保存它预测第一个答案字母之前的状态。只更新 `lm_head` 时，上游的输入 x 不随训练变化，可以在 CPU 上恢复最终归一化，计算四项分数 `Wx + 2 B(Ax)`。A 有 4 × 1,536 个参数，B 只训练四个答案行，每行四个参数。导出时把 B 的其余行填零，得到 PEFT 可载入的权重。监督只在四个字母之间做交叉熵，不训练开放式长文本生成。

```{code-cell} python
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

root = Path.cwd()
if not (root / "lesson-cache.zip").is_file():
    root = root / "guide/finetuning/ling-3.0-tiny/zh-lifecycle-query-rewrite"
if not (root / "lesson-cache.zip").is_file():
    raise FileNotFoundError("Open the recipe folder or the repository root")
sys.path.insert(0, str(root.resolve()))

from walkthrough import compare, published
from lesson_checks import worksheet, numerical
from quickfit import run as fit_lora, CONFIG
from lesson_search import example_rows, run as search
from replay import run as replay, read, describe

worksheet(root)
numerical()
session = TemporaryDirectory()
trial = Path(session.name) / "fit"
params = dict(CONFIG, epochs=6)
results = fit_lora(root, trial, params)
small = trial / "adapter"
full = published(trial / "reference", root)
print(params)
print(json.loads((small / "training.json").read_bytes())["optimized"])
```

先验证数据顺序、两种检索写法和反向传播，再训练前 128 单。固定 Adam、秩 4、缩放参数 8、学习率 0.002、每批 16 单、种子 1216。六轮参考损失从 2.4198 降至 1.1291。重新加载 `adapter_model.safetensors` 后，在 A、B 各自前 32 单上判对数从 3、5 提高到 19、15。将代码中的 `epochs=6` 改为 1，可以只重训小模型。`full` 始终是同配置用 3,593 张工单训练的公开适配器。

## 2　只换一句回复

```{code-cell} python
examples = example_rows(root)
for item in examples[:2]:
    print(item["id"], *item["turns"])
mini, reference = compare(small, full)
print({k: round(v, 3) for k, v in reference["decisions"][0]["probabilities"].items()})
```

前两条自编工单的上文相同。换成 v1.8.3 后恢复，预期 `10`。如果升级后仍闪退，预期 `11`。128 单适配器分别答成 `01` 和 `00`。全量适配器在四个例子上均符合预期，但第一题最高概率仅约 0.398，次高约 0.345。低置信时值得先向用户核实。`00` 也会标记复核。为了保持实验预算一致，回放仍会排满所有请求。

**试一个改动。** 将上面的 `compare(small, full)` 改成 `compare(small, full, budget=2)`。看看“新版本也出错”的工单能否在两次请求中查齐。自编例子用虚构仓库，只预览查询。修改文字后必须重新编码，不能拿旧缓存给新句子打分。文末有新输入的命令。

## 3　为什么判断对得更多，严格完成却可能下降？

每张工单按两个候选各生成一条 GitHub 查询。一次请求只看前五，重复词照常扣费。**普通覆盖**要求至少一个真实故障版本找回源帖。**查齐**要求每个故障版本都命中。**严格完成**还要求到现在为止没有搜过额外版本。如果一张只有甲故障的工单先命中甲、随后又查乙，严格计数会先升再降。没有故障的工单始终不得分。

```{code-cell} python
limit = 10
use_prefix = False
for adapter in (small, full):
    jobs, curves, gain = search(adapter, budget=limit, prefix=use_prefix, root=root, show=2)
    assert curves["base"][-1] == curves["fitted"][-1]
```

| 64 张教学工单 | 第 10 次普通 / 严格 | 全程平均普通 | 全程平均严格 | 全程平均查齐 |
|---|---:|---:|---:|---:|
| 原生 | 5 / 3 | 14.586 | 5.125 | 10.320 |
| 128 单微调 | 6 / 3 | 15.586 | 4.234 | 11.938 |
| 3,593 单微调 | 6 / 2 | 17.328 | 5.594 | 14.188 |

全程平均是第 1 至 128 次查询后工单数的算术平均。小模型比原生早完成必要查询，严格增益中这部分为 +0.461 单，但它也更早查了无关版本，损失 1.352 单。全量模型的两部分分别为 +2.191 和 −1.723，净增 0.469 单。第 10 次却仍输了 1 单。改变 `limit` 或设 `use_prefix=True` 自己验证。后者保留版本数字前相连的字母，查询顺序保持不变。64 张是演示子集，不另计入测试规模。

## 4　到真实工单上查账

下一步回放已冻结的真实搜索页。`trained` 在百灵的七种遮盖输入上另训读出层，`first` 为[前一版](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-rank-20261216)。二者共享版本提取、调度、历史找回率与预算。`requests` 表示该版本在全部请求中的次序，`source ranks` 表示源帖在各自前五结果中的名次，0 表示没找到。不要把这两列混为一谈。

```{code-cell} python
_ = replay("A", 200, case="a288", method="trained", against="first")
for ticket in ("a415", "a113"):
    describe(read("A"), ticket, "bare", ["trained", "first"])
```

| 观察 | 前一版 → 新读出 | 含义 |
|---|---|---|
| [a288，音频补上了](https://github.com/PaddlePaddle/Parakeet/issues/121#issuecomment-867917066) | 首次命中 507 → 186 | 在第 200 次之前就查到缺文件的 1.2 |
| [a415，装得上和能运行](https://github.com/buxiangzhiren/DDCap/issues/9#issuecomment-1333163257) | 首次命中 215 → 363 | 先搜了仅列作环境的 0.6.12，之后再查 0.3.4 也不能严格完成 |
| [a113，两个版本都有反馈](https://github.com/BlueMatthew/WechatExporter/issues/7#issuecomment-796557858) | 首次命中 110 → 127，查齐 672 → 536 | 低预算第一次命中变晚，却更早查齐两版 |

这些是可复核的案例，不能代替整批检验。只查档案中已经出现过的版本号，即使找到源帖也没有证明能够解答用户。后面的跨帖检验专门评估这个缺口。


## 5　同样的请求数，哪一步带来收益？

**先把训练和评估分开。** 开发集 3,593 单，其中最早 2,173 单用于开发期拟合，另四组共 1,420 单用于选型，最后在全部开发样本上重训。历史对照保留原发布顺序，同时提供按相同方式解码的控制组。测试共 3,222 张公开 GitHub 工单，各来自不同仓库。每张截取两条有时序的发言，2,313 张来自不同发言者。1,722 张两版分处两轮，其他 1,500 张在同一条里提到两版。筛选刻意偏向容易混淆的情况，不能估计一般客服流量中的故障比例。

| 冻结批次 | 每批单数 | 当时的主方案 | 相对 `first` 全程平均普通 / 严格变化（单） |
|---|---:|---|---|
| A / B | 500 | `trained`，七种输入读出 | +4.38 / +6.89 及 +2.58 / +3.15 |
| C / D | 500 | `enhanced`，30% 线性读出、70% 证据片段读出 | +4.21 / +9.34 及 +4.31 / +3.51 |
| E / F | 111 | 同一 `enhanced`，只取分轮工单 | +0.55 / +1.02 及 +0.63 / +1.19 |
| G / H | 500 | `selected`，加入数字角色和第 20 块 LoRA | +6.09 / +16.32 及 +4.81 / +12.66 |

前三行用于解释研发过程。A–F 的误差已经影响后续假设，检验 `selected` 只看最后一行。C 的严格完成增益中 +5.36 单来自推迟额外请求，约占 57.4%。D 前 100 档的普通覆盖低 0.08 单。E、F 前 100 档严格完成提高 2.80、2.53 单，其中必要动作贡献 2.52、2.89 单，但两批全程普通覆盖的区间仍含零。

**单独看教程中的输出层。** 在 A–D 上，`course` 里同一提示的原生 → 微调四分类判对数分别为 110 → 325、94 → 341、80 → 310、74 → 341。四批全程平均普通覆盖增加 15.79、20.91、18.73、19.31 单，严格完成变化为 +0.71、+0.97、−3.90、+1.41 单。这个单提示适配器适合学习和重训。它没有超过旧排序器，尤其容易过早发出第二个请求。

### 多选后提版本就够了吗？

先跑 `python -B -S order_check.py --ticket a001`，再看下表。

回放 A–D 的 2,000 单，每单只能先查一个版本。**联合命中**要求选中的版本有故障且原帖进入前五。两版都没有报障的 1,003 单仍消耗预算。四组共用同一提示、基座状态、候选、历史找回率和调度。先提与后提只看出现次序。

| 输出 | 联合命中 | 仅先提故障 / 461 | 仅后提故障 / 319 | 双故障 / 217 | 只看原帖 |
|---|---:|---:|---:|---:|---:|
| 原生 `base` | 612 | 266 | 166 | 180 | 1,710 |
| 教程默认 `lesson` | 640 | 326 | 137 | 177 | 1,685 |
| 默认加固定偏移 `shift` | 633 | 261 | 195 | 177 | 1,687 |
| 条件监督 `order` | 673 | 301 | 194 | 178 | 1,671 |

`shift` 给默认输出加上开发集上 `order` 与 `lesson` 的四维平均分差。它也能找回后提故障，却损失了更多先提故障。用 `--ticket a001` 看两者都纠正的错误，换成 `a028` 看只有 `order` 保住的先提故障，再看 `a114` 的回退。忽略原帖排名，默认选对先提和后提故障的比例为 83.73% 和 50.16%，`order` 为 74.40% 和 72.73%。单故障分数差的 AUC 从 0.8069 升到 0.8409，固定偏移无法改变这个排序。

逐单比较 `order` 与默认头。两个版本都能找回原帖时，`order` 多中 79 单、少中 42 单。只有一个能找到原帖时，多中 4 单、少中 8 单。净增的 33 单来自前一组的选版改善。

**保留原默认值。** `order` 相对默认逐单 83 胜、50 负，但单看原帖少找回 14 单。切换到共享队列，前 10 档的平均普通覆盖和严格完成从 5.15 / 4.65 降到 5.10 / 4.35。全程严格增益约 84% 来自推迟多余查询。相同首查口径下，归档的规则加 SVM 和旧排序器 `first` 为 666 和 721 单。历史 AI 标注已经分析过，不能据此认定稳定超过强对照或泛化到新仓库。

**从权重复算。** 快速命令读取分数，重新排队计分。按第 7 节取得 `course` 后，在教程目录运行 `python -B -S verify_order.py course`，从冻结状态和两份权重核对每单分数。要重新求解，可用 `python verify_order.py course --refit`（另需 NumPy、SciPy）。`order` 在开发集选型后用全部 3,593 单拟合，固定秩 4 的 B 为四行单位阵，其余行置零。用 L-BFGS 优化 A，在四分类损失上加入权重 0.25 的单故障比较损失，先提与后提两组总权重为 40% 和 60%。求解器也变了，不能把全部增益归给这个损失项。

### 先查了正确版本，还是这张工单排得更早？

例如 [b007](https://github.com/crazecoder/open_file/issues/92) 两版都有故障反馈。`order` 在第 31 次查 3.2.1，前五没有原帖。第 254 次查 3.0.3，原帖排第五。如果只对调这两次请求，在预算 100 时就能命中，但依旧无法查齐。试着把每张工单的两个请求位次固定，只换哪个版本先查。

```{code-cell} python
from statistics import mean
from order_check import choice, packet, schedule
from replay import curves, read

cache = packet()[0]
batches = [read(tag) for tag in "ABCD"]
for batch in batches:
    schedule(batch, cache)


def coverage(slots, pick, budget=100):
    covered = []
    for batch in batches:
        for row in batch:
            # Keep both positions and choose which version goes first.
            row["test"] = sorted(row[slots], reverse=bool(choice(row, pick)))
        covered.extend(n for n, _, _ in curves(batch, "test", "bare")[:budget])
    return mean(covered)


for slots in ("lesson", "order"):
    print(slots, coverage(slots, "lesson"), coverage(slots, "order"))
```

每行先给出提供请求位次的模型，两个数字依次用 `lesson` 和 `order` 选版。按 A–D 四批平均，前 100 档的普通覆盖从 39.6775 增至 41.0250。固定默认位次，仅改选版增加 0.1375 单。固定 `order` 位次则增加 0.2625 单。按两种次序平分交互影响，增量中 **0.2000 单来自选版，1.1475 单来自工单排队变化**。把 `budget` 改为 10 或 1000，观察两部分各自如何变化。

### 把甲乙对换，模型还会选中同一版吗？

在本教程目录运行 `python -B -S role_check.py --demo`。先看 `upgrade`。把先提的版本叫甲、后提的叫乙，`order` 判断只有 1.8.2 出错。把代号和对应的证据片段互换，再把答案换回原指代，仍是 1.8.2。换成 `regression`，1.8.3 才是故障版。这时 `order` 会从选对变成选错，默认头两次都选对。四条例句只用于教学。

下面复用第 8 节的 354 张历史工单。这里按 Sol、Qwen 和 Gemma 的判断对每个版本分别取多数票。第 8 节另报主读者的结果，两张表不能直接相减。每单先查一次，版本字符串、历史找回率、调度器和检索快照都不变。`original` 只做一次前向。`swapped` 保持原话时序，只更换代号和对应引文的位置。`mean` 将两个方向对齐后的分数取平均，推理次数翻倍。换代号的实验不能检验调换两人发言的影响。

```{code-cell} python
from role_check import run as check_roles

check_roles("j007b0c2da117c")
```

原提示下，`base`、`lesson`、`shift`、`order` 的联合命中依次为 117、126、122、114，规则加 SVM 为 126，旧排序为 137。`order` 比默认多中 18 单、少中 30 单。仅后提故障从 27 升到 44，但仅先提故障从 63 降到 36，双故障从 36 降到 34。

**相近的总分掩盖了不同的判断。** 互换代号后，`order` 仍有 115 单命中，首选却变了 221 单，其中 211 单两次都先查叫乙的版本。仅后提故障只命中 12 单。两向平均后，默认与 `order` 均为 130，原生也升到 125。两次推理的效果须与同样做两次推理的对照相比。

把上面单元里的编号换成 `j0c67fe95c7dcc`。用户在 [Xcode 6.3 报错](https://github.com/rickytan/RTImageAssets/issues/36#issuecomment-96862555)，[6.3.1 只是计划尝试](https://github.com/rickytan/RTImageAssets/issues/36#issuecomment-97280603)。两条查询都能把原帖排第一，`order` 却在原提示下先选了 6.3.1。再换成 `j0f6177256cad1` 看默认失分、`order` 得分的反例。两例的三份判断各自一致。

这批来自 276 个仓库，均与训练仓库分开，但只有 19 张来自 A–H 之外的新仓库。三份 AI 读法可能出错。这里检查已有资料上的稳定性，不能代替独立故障确认。

**为什么能离线重算？** 这次在 CPU 上读取 BF16 基座并用 FP32 运算，与 A–D 的 NF4 编码分开报告。四个原生词表行和两份秩 4 适配器的 A 矩阵共 12 行。把归一化后的 1,536 维状态投影到它们张成的空间，就能保留这三套头需要的全部点积。`roles.csv` 每次前向只存 12 个坐标。脚本从权重重算分数，再读选版标签和历史排名。换任意新权重或新文本都要重新准备状态。

### 用另两批检查是否更早命中

G、H 每批各有 250 张分轮和 250 张同条工单，共 391 张取自不相邻发言，474 张间隔至少一天。预测和请求队列在收集版本判断和源帖前五结果之前封存。两批有 50、44 张被判为双故障，428、459 张三份答卷完全一致。只要更换批次就重新排队。

排名时，将仅当前版、仅另一版、两版都坏的概率记作 u、v、w。统一解码对当前版算 `sigmoid(logit(u + 0.9w) − v)`，再乘以同一份 823 单历史估计的检索命中率。普通数字、v 前缀、其他字母前缀的估计分别约为 0.944、0.147、0.290。将单内较低优先级乘以 `1 − 0.75 × 较高优先级`，跨工单排序，同分按候选键的 SHA-256 破平。已发布的 `first`、`previous` 和规则加 SVM 保留各自的打分，使用相同的命中率、折扣、预算和页面。表中 prior_state、earlier_state 和 svm_independent 统一解码。共享的是查询开销，模型前向次数和训练成本有差别。

```{code-cell} python
from checkpoints import compare as compare_requests

for cohort in ("G", "H"):
    for control in ("first", "svm_all_tuned", "matched_frozen", "matched_disabled"):
        summary = compare_requests(cohort, against=control, budget=100, root=root)
        assert summary["selected"]["end"] == summary[control]["end"]
session.cleanup()
```

主检验用纯数字。表里是 `selected` 减去对照，单位是平均多找回的工单数。每格按 G / H 排列。每批单独按仓库配对重抽 5,000 次，每次重排。只在两批各自的 95% 边际区间下限都大于零时，才称这一项稳定领先。粗体标出符合该条件的格子。未对多项比较做联合校正。最后一次请求后所有方案的覆盖量相同。

| 对照 | 前 100 档普通 | 前 100 档严格 | 全 1,000 档普通 | 全 1,000 档严格 |
|---|---:|---:|---:|---:|
| first (1680bf22) | +2.25 / +1.68 | **+8.33 / +9.60** | **+6.09 / +4.81** | **+16.32 / +12.66** |
| previous (e241f364) | +2.70 / +1.72 | **+8.12 / +7.94** | **+6.68 / +5.28** | **+17.90 / +13.90** |
| SVM + rules | **+6.10 / +7.24** | **+16.65 / +19.62** | **+18.87 / +18.01** | **+37.10 / +38.94** |
| enhanced (C–F) | +0.81 / −0.30 | +2.96 / +0.86 | +0.54 / +0.61 | **+3.51 / +3.15** |
| native (7) | **+12.69 / +11.53** | **+16.03 / +16.18** | **+24.14 / +21.34** | **+33.68 / +35.52** |
| prior_state | +2.86 / +0.87 | **+5.73 / +4.70** | **+6.82 / +5.14** | **+18.62 / +15.18** |
| earlier_state | +2.92 / +1.17 | **+5.96 / +5.10** | **+7.00 / +5.13** | **+18.03 / +14.01** |
| svm_independent | **+5.01 / +6.56** | **+14.37 / +16.77** | **+17.96 / +17.65** | **+33.30 / +35.08** |
| matched_frozen | +0.00 / +0.07 | +0.13 / +0.52 | −0.01 / +0.09 | +0.27 / +0.57 |
| matched_disabled | −0.19 / +0.00 | −0.57 / +0.17 | −0.10 / −0.11 | −1.17 / −0.40 |
| reader | −0.21 / +0.05 | +0.38 / +0.85 | +0.04 / −0.04 | −0.30 / −0.01 |

**同一查询成本下，全程普通覆盖稳定超过了两个已发布版本。** 相对 `first`，G、H 的 95% 区间分别为 [+3.68, +8.79]、[+2.61, +7.14] 单。去掉两边的历史估计，差值仍有 +6.87、+4.96 单。对原生七种输入读出和规则加 SVM，四格均通过。更强的 `enhanced` 是 C–F 的开发前身，对它只有全程严格完成在两批都通过。

把预算固定在第 100 次，`first` → `selected` 的普通命中为 85 → 92、86 → 94，严格完成为 65 → 73、67 → 77。看前 100 次的**平均**普通覆盖，区间却为 [−1.05, +5.66]、[−0.91, +4.54]，不支持低预算稳定领先。两批前百请求中分配给分轮工单的次数从 79、85 减至 68、64。分轮对前百普通覆盖的贡献下降 7.89、12.81 单，同条贡献增加 10.14、14.49 单。若业务只处理分轮工单，单独排队后的前百普通差为 +2.31、+1.29 单，两批区间都跨零。

与 `first` 相比，按可达工单的首次正确命中计算，G 有 108、4、82 张分别提早、持平、变晚，H 有 113、0、85 张。每张工单节省的请求位次相加除以 1,000，恰好等于全程普通覆盖差。严格完成的收益可以拆成提早查齐必要版本和改变额外请求时间两部分。两种替换次序各算一次再取平均，双故障全部记入必要项。G 分别为 +6.79 / +9.53 单，H 分别为 +6.14 / +6.51 单。**前百严格增益全部来自更早查齐**，两批推迟额外请求的贡献均为零。看全程，推迟额外请求仍占 58.4%、51.5%。必要动作本身的区间为 [+4.46, +9.18]、[+3.88, +8.56]，但其贡献没有超过额外项。另看两版页面都可命中的双故障，G 的 31 张里有 25 张更早查齐，6 张更晚。H 的 37 张里有 28 张更早，9 张更晚。两批查齐节省的请求位次中位数分别为 81、50。

### 只改变注意力适配器

先把 `enhanced`、预读一遍再遮住版本的读出、保留数字角色的读出按 30%、35%、35% 混合。`selected` 以此占 75%，另 25% 为第 20 块分支经温度 2 校准的分数。开发集按负对数似然选型，1,420 单判对 1,144 单，冻结对照为 1,140 单。`matched_disabled` 只在推理时关掉 LoRA，`matched_frozen` 同时换成在冻结状态下独立训练的读出。混合权重、查询映射和调度不变。

**没有证据把组合收益单独归功于注意力 LoRA。** 在两批共 1,000 单上，主方案四分类判对 828 单，独立冻结对照 823 单，推理时关闭 823 单，拿掉整个注意力分支的 `reader` 为 834 单。相比关闭适配器，主方案全程严格完成反而少 1.17、0.40 单，区间分别为 [−1.74, −0.60]、[−1.01, +0.20]。把注意力分支单独拿出来，联合训练判对 794 单，独立冻结判对 806 单。正式表保留开卷前选定的组合。新场景建议先复核 `reader` 和关闭适配器的结果，再决定是否承担这条分支的计算开销。

**保留的失败。** 固定分批的注意力适配器重载和禁用误差均为 0。开发期第 9 轮把 1,420 条单独运行和混进 3,593 条后运行，最大绝对分差 0.040185，超过预设 0.0001。没有四分类翻转。2,840 个候选中 16 个移动一位，没有跨过第 100 位，严格完成均值改变约 0.00086 单，各项差值方向不变。公开原始失败和复算脚本。正式分支使用开发集选出的第 6 轮。

**这个差异会改变正式排名吗？** 在 G、H 对照修复前后的 CPU 读出代码，权重摘要相同，主模型的最大绝对分差分别低于 3.28×10⁻⁸、1.64×10⁻⁸。两批四分类和 2,000 个请求位次全部不变，去掉历史估计也一样。另一次单独加载注意力适配器时，程序已写出预测，却因缺失冻结状态而在最后一步检查中断。补齐逐例状态后，两批的联合、禁用、冻结三种预测均与初次文件逐字节一致。在 `replication-fit` 中执行 `python reload_effect.py --verify` 和 `python -B -S inference_receipt.py G H` 核对。最大分差取决于 CPU 环境。

**标签分歧有多大？** G、H 的四分类评阅一致性 Fleiss’ κ 分别为 0.849、0.912。这个量只衡量答卷一致程度。要看单换一位评阅者、去掉历史估计或保留版本前缀会怎样，在 `replication` 中执行 `python -B -S robustness.py --against first svm_all_tuned matched_frozen`。脚本从打乱的答卷还原多数票，重算各份单独答卷下的结果，列出分轮、同条和双故障在同一条队列中的贡献。分轮与同条可以相加，双故障与两组都有重叠。

## 6　找到另一张旧工单了吗？

这次不以找回源帖为目标。用前两条中文发言提取查询词，检查能否找回后来回复明确引用的同仓旧工单。在第二条发言以前截取可用正文，从同一中性日期查询的前 100 个候选中过滤，每单只跑一条加权 BM25。模型读不到后续引用、目标编号和候选正文。找不到引用也保留在分母内。

最初的 289 单来自 243 个仓库，适配器 nDCG@10 为 0.22617，原生 0.22248，差值区间 [−0.00375, +0.01170]，直接拼接为 0.22663。新实验在 341 张开发单上按仓五折选参，将原话中每组至多 32 个词放在同一条因果提示里，逐词评分，不回填前词答案。采用末层共享专家和输出层的秩 8 LoRA。该模型与上一节的故障归属模型分别训练。

采集在 1,153 个发现窗口后中断，按开卷前的记录提前停止。新面板包括 100 个新仓库的 101 张来源工单、105 个引用目标和 5,740 条可用历史正文。同一变换下，原生与微调的 nDCG@10 分别为 0.29181、0.26168，配对差及区间为 −0.03013 [−0.06425, +0.00008]。逐单 9 胜、15 负、77 平。原追问 0.19458，拼接 0.26519，词法模型 0.28238，单独调参的原生 0.28646。只有 71 单的候选页含目标。原生前十命中 43 单，微调命中 41 单。

**失败拆解。** 微调漏掉的 60 单中，30 单的页面没有目标，15 单的目标正文与查询没有共同词，另有 15 单有共同词却未进前十。相对原生，微调丢掉 7 次首位命中，只新增 1 次。比如 [NodeClub #561](https://github.com/cnodejs/nodeclub/issues/561#issuecomment-147045406) 后来提到 [#560](https://github.com/cnodejs/nodeclub/issues/560)。微调把 `fork` 的权重从 1.34 提高到 3.32，[#524](https://github.com/cnodejs/nodeclub/issues/524) 升到第一，#560 退到第二。这一词解释两帖分差变动中的 7.96 分。用 `python sparse_diagnose.py` 复查。此处保留全部失败，不用这批引用反复选模型。

引用是可复核的关联信号。旧帖被提及不代表它能解决当前问题，没被引用的旧帖也可能相关。两个面板的仓库不同，不能把原始均值的差直接归因于新模型。

## 7　把输入换成自己的工单

按下面的顺序选入口即可。下载器只取所选组的文件，逐分片和整包检查 SHA-256，解压到新目录。第一次需要联网，缓存齐全后可加 `--offline`。先用 `python -B -S get_lab.py --list` 查看下载和磁盘开销。所有命令从本教程目录开始。每组可单独下载。

| 希望核对的内容 | 下载命令 | 进入同名目录运行 |
|---|---|---|
| 从头训练 3,593 单的输出层 LoRA | `python -B -S get_lab.py course` | `python -B -S course.py --out mine` |
| 在 CPU 上试用 G、H 的完整预测器 | `python -B -S get_lab.py serving` | `python selected_reader.py plan --budget 4` |
| 从每张工单核对表格和区间 | `python -B -S get_lab.py replication` | `python -B -S compare_panels.py --against first previous svm_all_tuned native` |
| 复算 G、H 的模型分数和请求顺序 | `python -B -S get_lab.py replication-fit` | `python validation_score.py recompute` |
| 从倒排表复算跨工单检索 | `python -B -S get_lab.py sparse` | `python sparse_review.py evaluate --verify` |

`course` 用标准库在 CPU 上完整训练，随后加载刚保存的适配器。Python 3.11 和 3.13 在本次测试中得到相同权重摘要。`replication` 表格脚本用 CSV 重算点估计并打印归档区间。用 `python validation_report.py G H --verify` 重新抽样计算区间，用 `python human_review.py prepare readers --kind version --cohorts GH` 生成空白人工复核表。`sparse` 的统计复算需要 NumPy。其余训练或完整模型推理在独立 CPU 环境安装 `python -m pip install -r requirements-cpu.txt`。参考环境是 Python 3.13.5、NumPy 2.1.3、PyTorch 2.9.1+cpu 和 safetensors 0.7.0。

若想拖动预算查看单张工单，在 `replication` 安装 NumPy 后执行 `python dashboard.py --arms ABCD --out preview.html`，再用浏览器打开生成的文件。这个双语页面覆盖 A–D 共 2,000 单。E–H 使用前面的 `checkpoints.py`。

### 用自己的两句话试输出层 LoRA

上面的 `--demo` 只需随 PR 提供的文件。想改写发言，在教程目录用 CPU 直接读取本地 [Ling-3.0-tiny](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)，修订 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`。权重约 15.8 GB。下面用 `Ling` 代表模型目录。

```sh
python -m pip install numpy==2.1.3 tokenizers==0.22.1
python role_check.py --model Ling --input example.jsonl
```

复制 `example.jsonl` 后修改文件名和内容即可。限 1 至 4 行，每行含唯一 `id`、`project` 和两条去除隐私信息的 `turns`。每单恰好两个不同的点分数字，每次编码上限 768 个词元。Windows、Python 3.13.5 单线程实测四条约 5 分钟，速度取决于设备和磁盘。脚本校验模型文件，使用随附 CPU 实现，不执行模型目录中的 Python 代码。

`preview only` 只打印一条建议，不会联网检索。代号互换后判断或首选改变、证据不足、首选与故障判断冲突，都会提示复核。双故障仍需再查另一版。复核提示不改变前面的强制首查成绩。

### 用 GPU 运行注意力分支

先在 `serving` 运行 `python serving_checks.py`，检查预算、输入与缓存匹配以及旧输出保护。随后执行表中的 `plan`。前 4 次请求依次为 `upgrade` 的 1.8.2、`regression` 的 1.8.3、`still` 的 1.8.2 和 1.8.3。它们对应四条自编输入中的三张故障工单。它们只用于演示，不计入测试成绩。

在 `serving` 内按 `example.jsonl` 准备 UTF-8 文件。每行一张工单，`id` 唯一，`project` 用 `owner/repository` 格式，`turns` 按时间顺序放两条字符串，每条最多 350 字。两个候选要能由点分数字区别。仓库名只用来拼检索式。输入不包含答案或搜索结果。请使用有权处理的文本并去除隐私信息。改完原话后重新编码，只改预算时复用编码。

以下是 Linux、Python 3.10、CUDA 11.8、单张 A40 的执行路径。新文本编码需要支持 BF16 的显卡及能容纳底座的主机内存。先审阅[模型代码](https://huggingface.co/inclusionAI/Ling-3.0-tiny)，在独立 GPU 环境配置 `RECIPE_GPU` 为可用的单卡编号。下载脚本固定 ModelScope 修订 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`，编码时会执行该模型的 Python 代码。已有同版本模型可直接指定路径。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.6.0
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps fla-core==0.5.0
python download_model.py --output Ling
python workshop.py check --model Ling
export CUDA_VISIBLE_DEVICES="$RECIPE_GPU"
python selected_reader.py encode --input example.jsonl --model Ling --out new-cache
python selected_reader.py plan --data new-cache --budget 4
python selected_reader.py plan --data new-cache --budget 4 --variant matched_disabled
```

`plan` 只打印检索式。`state` 是整单判断，`slot` 是正在查的候选，`request` 是物理次序，`review` 为真时建议先问用户哪一版确实出现问题。加 `--prefix` 可保留紧邻数字的字母。线上是否继续查取决于业务允许的成本。离线对照一律排满，不能把后排的备选查询都当成故障结论。

### 重训注意力适配器

在 `replication-fit` 的同类 GPU 环境执行。训练第 20 个块中六个注意力投影的 PEFT LoRA，秩 8，alpha 16，可训练的百灵参数为 135,808，另有 216,380 个读出层参数。上游 NF4 层冻结，读出使用第 11、17 块的状态和第 20 块注意力残差，省去该块前馈层和后四块。这条分支实现分类。运行还会保存同初始化的冻结对照、检查禁用适配器后是否还原，并从磁盘重载后评分。

```bash
python attention_review.py --inputs deep-full/raw.jsonl --labels deep-full/status.jsonl --evidence deep-full/decisions.jsonl --entities deep-full/roles.jsonl --config deep-full/setup.json --train 3593 --epochs 6 --rank 8 --lr 0.0008 --blend 0.8 --batch 8 --accum 6 --seed 196 --model Ling --output my-attention
python attention_infer.py --inputs G/raw.jsonl --model Ling --adapter my-attention --output my-G
```

第二条显式使用刚训练的模型。`my-G` 内有联合训练、训练后关闭和全程冻结三份预测。组合模型还需独立训练的其他读出层。`--verify` 使用归档权重，保持原样以便核对。`START.md` 列出各分支、人工复核和失败检查的命令。[归档](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-evidence-20261216)按实验分组，早期发现脚本仅供核查采样过程。历史索引可能变化，复算从已保存的发言和检索快照开始。来源与使用范围见 `NOTICE.txt`。

## 8　固定输出层，看看微调改对了哪一单

**先做个预测。** 如果两版软件都能把原工单排进前五，选对版本会多找回一张工单吗？试着从本节的离线实验里找一例，再看下表。前七节的默认权重和流程保持不变。

在教程目录解压随附的 `version-lab.zip`，打开 `version-lab/workshop.html` 练习调整输出层。`audit.html` 可以交互查看查询预算。下面的核对命令只需要 Python 3.11 标准库，使用保存的分数和排名，无需下载基座。

```sh
python -m zipfile -e version-lab.zip version-lab
cd version-lab
python -B -S check_files.py
python -B -S first_run.py --ticket a001
python -B -S devices.py
python -B -S new_sample.py
python -B -S reg_trial.py
python -B -S single/replay.py
```

**每单只能查一次。** 在同一行内固定读出、查询调度和找回率估计，只开关最后九层的注意力 LoRA。中文首查命中要求版本正确且在前五找到原帖。表中每行都计入全部样本。

| 中文工单 | 关闭 → 开启 | 怎么读 |
|---|---:|---|
| 3,222 单，A40 | 1,173 → 1,194 | 多命中 46 单，同时丢了 25 单 |
| 同一批，笔记本重载 | 1,177 → 1,188 | 净增 11 单，分批配对重抽的 95% 区间包含零 |
| 同一批，笔记本重训 | 1,174 → 1,191 | 三行共用工单，不能视作三次独立验证 |
| 另取 354 单，主 AI 标注 | 164 → 163 | 多 4 单、丢 5 单，另外两份 AI 标注的净差为 0 和 +1 |

为什么要看开关？在这 354 单上，从原生换成完整共享方案，首查从 155 增至 165。单独开关注意力却少了 1 单。又如同一批 3,222 单，整套共享方案跨平台重载只少中 6 单，但有 221 单换了首选。设备、分批和数值实现都可能影响结果。

**换一个有版本登记的检索库。** 在 [Apache Jira 数据](https://doi.org/10.5281/zenodo.14253918)的 103 个留出项目族、3,093 单中，用讨论检索原工单标题。`github_disabled` 与 `github_enabled` 只开关中文训练的注意力。前五命中都是 527，新增与损失各 12 单。另要求版本登记在受影响字段时是 241 → 249。只有 169 单会因选择不同版本改变前五命中。允许同时给两版加权，单次查询就能命中 569 单，但无法给出唯一故障版本。缺少登记也不代表版本正常。

**八单探索单列。** 另外八个未见中文仓库各取一单，标题中的唯一版本仅作参照。原生读出下，原生与实验微调的联合命中为 6 和 8。固定同一训练过的输出层后，原生、旧版、实验版分别为 7、8、7。实验版相对原生改对一单、改错一单。标题并非独立故障确认，样本也没有达到预定规模。

**在自己的显卡上重训。** 解压目录的 `README.md` 给出数据校验、两步试训和四轮训练命令。实测 12 GB 显存笔记本，2,173 单、544 步，PyTorch 峰值保留显存 7,448 MiB。先比对输入和标签摘要，再看 `pc/logs/trained`。脚本止于注意力权重，离线表格始终读取归档预测。

## AI 协作记录

我用 Codex 辅助整理公开材料、写训练和检查程序、准备双语教程。A–H 每张测试工单由三份独立乱序的同系列 AI 答卷按版本投票，评阅者看不到模型和搜索页。E–H 使用 GPT-6.1-Sol，读者配置与 A–D 有差异。开发中的证据句和数字角色也使用 AI 辅助标注。尚无独立真人复标。三份判断可能共享同一种误读。

最有用的一次纠错是拆开“提早查对”和“晚查错”。只看严格完成时，把无关请求推到队尾就能产生看似很大的改进。为此我保留每个候选的实际位置、两种归因以及失败的分批对照，方便读者核实结论。

第八节单独列出三种 AI 读法、登记字段与标题参照，均未作人工金标。
