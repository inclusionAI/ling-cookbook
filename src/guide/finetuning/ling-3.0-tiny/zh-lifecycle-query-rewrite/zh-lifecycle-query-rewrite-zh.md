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

# 从两轮中文工单中找出应查的版本

一条发言里可能同时出现系统版本和故障版本。把两个数字都送去搜索，会占掉下一张工单的机会。在这篇教程中，Ling 判断故障归属和查询优先级。程序用已知仓库及选中的版本生成 GitHub 检索式。你可以先用 CPU 重放一张真实工单，再用同样的请求数检验整个队列。

## 先复核一次真实命中

[工单 z140](https://github.com/byJoey/warp-masque-actions/issues/14) 的两条发言合计提到 4.19.0 和 4.20.0。三份独立 AI 答卷都选 4.20.0。查询 `repo:byjoey/warp-masque-actions is:issue "4.20.0"` 返回的前五条中，原帖排第 1。在同一批请求中，12 月 15 日成对版第 284 次查它，本版第 43 次查它。此例从三方一致、正确归属且能找回的样本中挑选。后面也列出延误案例。

在教程目录运行下方单元，或者解压[轻量包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-early-20261216/ling-issue11-early-20261216.zip)后执行 `python -B -S case.py`。默认离线，使用 Python 3.10+ 标准库。`case.json` 存有这条真实对话的原始发言摘录、特征和搜索快照。程序从两条发言生成候选，重新计算输出层，核对返回名次，并从整批回放取出两种查询位置。

```{code-cell} python
import subprocess
import sys

def run(*args):
    output = subprocess.check_output([sys.executable, "-B", "-S", "-X", "utf8", *args],
                                     stderr=subprocess.STDOUT)
    print(output.decode("utf-8"))

run("case.py")
```

`logit` 是归属分数。`before_schedule` 已乘共同的历史找回率。`priority` 再计入同一单的另一个候选。`rank` 为 0 表示前五条没有原帖。`previous` 与 `current` 表示各自在整批中的查询次序。

## 用自己的输入生成检索式

先看一个容易区分的例子。

```json
{"id":"demo1","turns":["我用 2.1.3 启动仍然闪退。","更新到 2.1.4 之后恢复正常。"]}
```

```{code-cell} python
run("triage.py")
run("reproduce.py")
```

输出 `10` 表示只查第一个版本。`00` 表示先澄清。`example.json` 中已有这对发言的 Ling 特征，所以无需在 CPU 上加载基座。换输入需要按文末步骤重新编码。

若两条发言中有一条同时出现两个不同的版本，`focus_pair.py` 按首次出现顺序创建两个视图，每次只保留一个候选，把另一个标为「【另版】」。编码前，当前候选也会被遮蔽。专门判断归属的问法将当前版记作「甲」，另一版记作「乙」，并额外列出含甲的短句。两轮中只出现一个版本或出现三个以上不同版本时，需要先澄清。日期和小数也可能被误识别。

## 只给一百次搜索，先查谁

每次都按 `repo:owner/project is:issue "版本号"` 搜索。所有主对照都用一个 GitHub 前五条结果快照、相同的找回率表 R 和相同的调度。每档固定用完预算。普通覆盖在某个应查版本首次找回原帖后得一分。严格通过要求有故障、全部故障版本都找回，且没有查其他版本。当多查一次时，严格分可能下降。

```{code-cell} python
from triage import read
from evaluate_triage import report

budget = 100
summary, curves = report(read("snapshot.json"))
print("method            mean 1..100   covered   strict")
for name in ("head1053+R", "joint+R", "rules_svm+R", "calibrated+R",
             "expanded_cal+R", "first+R", "reduced+R", "new+R"):
    counts = curves[name]
    early = summary["methods"][name]["early"]
    print(f"{name:18} {early:10.2f} {counts['covered'][budget]:9} {counts['strict'][budget]:8}")
```

第二次外测来自 **320 个此前未用过的仓库**，包括 240 单一轮提到两个候选、80 单分两轮提到。主指标是预算从 1 到 100 次时，平均每档覆盖多少张不同工单。固定第 100 次的结果单列。各档高度相关，不能当成 100 次独立试验。

|方法|普通@25|@50|@100|@200|严格@100|前百普通|前百严格|全程普通|全程严格|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|`native3+R`|19|33|50|79|28|29.87|16.94|94.17|42.39|
|`native_role+R`|15|29|45|72|29|26.46|15.46|88.99|36.55|
|`rules_svm+R`|14|28|53|82|27|28.06|14.58|97.50|37.47|
|`calibrated+R`|16|28|59|84|32|29.27|15.51|98.80|35.89|
|`expanded+R`|15|30|51|83|27|28.20|14.15|96.81|38.17|
|`expanded_cal+R`|17|30|54|84|29|28.85|14.64|97.66|38.29|
|`head1053+R`|19|37|67|95|41|35.26|19.28|103.87|44.16|
|`joint+R`|20|38|70|101|43|37.32|21.75|106.98|49.78|
|`first+R`|20|40|71|105|43|38.83|23.23|107.12|48.89|
|`reduced+R`|23|41|68|102|41|39.29|23.77|107.17|51.18|
|`new+R`|23|42|77|108|51|42.16|27.20|109.85|58.05|

**选择预算时先看前百列。** 相对已发布的成对版 `joint+R`，本版前百普通覆盖多 4.84 单，87 档领先、12 档持平，第 11 档落后 1 单。相对四种规则加字符 SVM，多 12.89 至 14.10 单。相对原生三问 `native3+R` 多 12.29 单。`native_role` 直接采用同轮归属问法的原生输出。`expanded` 和 `expanded_cal` 加入本版使用的训练视图，后者还调了规则权重和分数尺度。`reduced` 在同一批训练数据上去掉额外问法，每个候选与上版同为四次前向。其余计算成本并不相同。

下面是按仓库配对重采样 5,000 次的双侧 95% 区间，各项单独计算，未校正多重比较。前百普通覆盖预设七项对照中六项下界大于零。对本次首轮中间版 `first+R` 的区间跨零，尚未达到全部稳定领先的预设门槛。全程指预算 1 到 640，普通覆盖对上版的区间也跨零。

|本版减对照|前百普通|前百严格|全程普通|全程严格|
|---|---:|---:|---:|---:|
|`joint+R`|+4.84 [+0.77, +8.74]|+5.45 [+1.48, +9.45]|+2.87 [-0.13, +5.94]|+8.27 [+4.06, +12.47]|
|`head1053+R`|+6.90 [+2.22, +11.48]|+7.92 [+3.03, +12.87]|+5.98 [+2.66, +9.58]|+13.89 [+9.20, +18.77]|
|`first+R`|+3.33 [-0.35, +7.32]|+3.97 [+0.01, +7.96]|+2.74 [+0.03, +5.49]|+9.16 [+5.20, +13.35]|
|`rules_svm+R`|+14.10 [+8.38, +19.54]|+12.62 [+6.90, +17.99]|+12.35 [+7.62, +17.22]|+20.58 [+14.12, +27.16]|
|`calibrated+R`|+12.89 [+7.44, +18.12]|+11.69 [+6.25, +16.88]|+11.05 [+6.61, +15.64]|+22.16 [+15.87, +28.59]|
|`expanded+R`|+13.96 [+8.28, +19.27]|+13.05 [+7.35, +18.51]|+13.04 [+8.13, +18.16]|+19.88 [+13.34, +26.50]|
|`expanded_cal+R`|+13.31 [+7.80, +18.53]|+12.56 [+7.18, +17.82]|+12.19 [+7.44, +17.22]|+19.76 [+13.38, +26.27]|
|`native3+R`|+12.29 [+6.72, +17.92]|+10.26 [+4.10, +16.48]|+15.68 [+9.53, +21.73]|+15.66 [+7.89, +23.68]|
|`native_role+R`|+15.70 [+10.86, +20.59]|+11.74 [+7.19, +16.50]|+20.86 [+15.23, +26.51]|+21.50 [+13.71, +29.53]|
|`reduced+R`|+2.87 [+0.62, +5.64]|+3.43 [+1.10, +6.12]|+2.68 [+0.32, +5.19]|+6.87 [+3.32, +10.54]|

## 把首次找回和推迟误查分开

单报障且能查到的工单，严格计分从正确查询发生时开始，到误查前结束。把两个时刻分别替换成新版位置，按两种替换次序平均，可以分清提前命中和推迟误查各占多少。双报障工单单独计分。下面的分解只解释这套计分规则。

```{code-cell} python
run("timing.py", "--baseline", "joint+R")
```

|预算范围|普通差|严格差|改变正确查询时间|改变多余查询时间|双故障|提前单数|延后单数|
|---|---:|---:|---:|---:|---:|---:|---:|
|1–100|+4.840|+5.450|+4.895|+0.555|+0.000|53|35|
|1–640|+2.870|+8.272|+2.510|+4.757|+1.005|83|53|

对照为 `joint+R`。前百严格增量中 89.8% 来自单故障正确查询时间的改变。全程中，推迟多余查询的贡献仍最大。前百提前和延后单数把 100 次以后的首次命中都截在 101。两版到队尾都找回 138 单。165 单有故障，129 单的全部正确版本都有机会在前五找回。

反例是 [z142](https://github.com/rachpt/lanzou-gui/issues/131)。0.5.1 是程序版本，12.24 从语境看像日期。两者都被提成候选，正确查询从第 3 次推迟到第 98 次。遇到这类歧义，先澄清数字含义。

## 在 CPU 上重训并核对

1. 下载[独立完整包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-early-20261216/ling-issue11-early-cpu-20261216.zip)，解压到空目录。执行 `python -B -S reproduce.py`，核验文件摘要、24 个测试和全预算回放。`coverage.html` 可离线切换对照、拖动预算滑块、查看每个候选的命中名次与查询位置。
2. 在单独环境安装 PyTorch 2.9.1 和 NumPy，运行 `python -B reproduce.py --refit --bootstrap`。参考环境为 Python 3.13.5。脚本重新训练两个分支和去掉归属问法的对照，检查权重、预测、逐单选择、排序和实际请求。浮点差异可能改变分数，程序另行检查队列。
3. 运行 `python -B audit.py` 从原始投票、前五名和预测分数独立重建每条曲线与配对区间。仅需查询位置分解时，运行 `python -B -S timing.py`。
4. 需要重新检查训练敏感性时，用同一新目录依次运行 `python robustness.py --fit --out folds` 和 `python robustness.py --out folds`。每次移除一组训练仓库，再训练本版两个分支。对照和 R 保持发布值。
5. 如需联网核实原文，可运行 `python -B -S verify_source.py --id z140`。网页可能变化，离线复算不进行在线查询。

## 训练中模型学什么

- **分轮。** 冻结 NF4 Ling-3.0-tiny，用三种问法和词元池化提取特征。原有 1,273 张工单中按摘要抽出 360 张，把同单两条发言连接成更难的训练视图，保留原标签并按原仓库分折。训练 9,221 个投影参数和 9 个排序参数。
- **同轮。** 另用首轮外测结束后转为开发数据的 180 条真实比较和上面的 360 个训练视图。加一组判断甲乙归属的表征。两类样本权重为 3 比 1，投影与排序合计 12,304 个参数。用五折中未参加本折训练的分数学习排序，只使用这 180 条真实比较的历史搜索结果。每次推理只走一个分支。
- **损失。** 二元交叉熵判断是否报障。只有一个版本有故障时，成对损失鼓励该版本的分数超过另一个。用平滑排名近似首次正确命中的位置，奖励完整覆盖曲线、严格通过曲线和预算前段的首次覆盖。具体权重见 `config.json`。参考标签和搜索结果只参与训练及离线核对。
- **调度。** 每条查询的优先分先过 sigmoid，再乘由 823 对旧日志固定的 R。首个数字前为 v 或 V、其他英文字母、其余字符的三档值分别约为 0.147、0.290、0.944。同单低分再乘 `1 - 0.75 × 高分`。所有方法按分数降序排列，平分按 `SHA256(id|位置)` 打破。没有仓库名、版本数值或实查结果作为模型输入字段。

**定位收益。** 两边都去掉 R，前百普通覆盖差仍为 +5.14 单，区间 [+0.94, +9.09]。保留上版排序只换新投影时为 43.26 单，保留上版投影只换排序时为 37.74 单。本版的 42.16 低于前一个组合，换来的全程严格通过多 2.13 单。未看本轮结果时已固定采用完整模型。

**把版本选择与检索分开。** 追加分析用 `python -B -S attribution_check.py` 在完整包复核。去掉 R 和调度后，119 个单故障工单中，本版 98 次把正确版本放前面，上版 91 次，调参 SVM 75 次。本版与上版分别独对 16 和 9 次，双侧符号检验 p=0.23。省略预算的阈值模式下，逐单选择完全一致从 178 提高到 212 单，但请求从 310 减至 177 次，漏选从 37 增至 80 个版本。漏查代价高时请使用预算队列并保留人工复核。

## 哪些结论可以迁移

旧 260 单已经用于开发。另取首批 320 个仓库时，中间版前百普通覆盖只从 35.43 增到 36.35，全程从 107.57 降至 107.07。保留该次记录，随后只将其中 180 个同轮样本转为训练。第二批排除上述仓库和遮蔽版本后的重复文本。相对已发布版，第二批的 240 单同轮子集单独排队时前百普通多 5.12，80 单分轮子集少 0.02。分别移除五组训练仓库重训，整体前百普通多 3.75 至 5.52。五次训练互相重叠。

两次测试均使用同一工单按时间排序的两条公开中文发言，可来自不同作者，包含首帖或不相邻的评论。第二次外测 242 对相邻，68 对至少一个查询返回超过五个候选。204 对有一轮没有重复版本号。两轮样本各 320 单，第二轮模型只在第二批作独立评测。困难样本按配额选取，实际使用时的分布可能不同。已知仓库和版本号找回来源只能检验查证路径，未检验一般开放域指代改写或最终修复效果。

**数据与 AI 使用。** 我用 Codex 辅助采集、训练、排查、测试和撰写。每轮三位隔离的同系列 AI 按不同顺序盲读两条原文，按候选取多数。第二轮 289 单三份选择完全一致，尚无人工金标。全部 640 条原文均经 REST 复核。完整包 `blind/` 备有独立人工答卷和分歧处理说明。协议、筛选和可复算记录见[发布页](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-early-20261216)。

## 从基座导出新特征

先查看[官方模型](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)的自定义代码，再决定是否运行。实测 Linux、Python 3.10、CUDA 11.8、单卡 A40、NF4 双重量化和 BF16。第二批两个编码任务合计耗时 464.4 秒，峰值预留 10,840 MiB。设好环境变量 `RECIPE_GPU` 为所用卡的 UUID。把上面示例保存为 UTF-8 的 `mine-raw.jsonl`，一行一对，替换命令里的仓库名。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?Select one available GPU by UUID}"
MODEL=models/Ling-3.0-tiny
python -B -S -X utf8 focus_pair.py mine-raw.jsonl > mine.jsonl
python encode_ling.py --model "$MODEL" --inputs mine.jsonl --output mine.bin
args=()
if grep -q '【另版】' mine.jsonl; then
  python role.py --model "$MODEL" --inputs mine.jsonl --output mine-role.bin
  args=(--roles mine-role.bin)
fi
python -B -S triage.py --inputs mine.jsonl --states mine.bin "${args[@]}" --repo owner/project
```

加 `--budget 1` 只看队首请求。省略预算则按每单阈值输出，查询总量可能不同。多仓库时用 `--projects projects.json` 代替 `--repo owner/project`，映射形如 `{"demo1":"owner/project"}`。改动输入或顺序后，重新导出到新路径。命令输出检索式，不自动发出搜索。

在完整包中可以重建本版使用的四组特征。最后一步核对选择与排序。历史对照沿用存档，硬件、量化和分批方式可能影响数值。

```bash
for part in dev practice adapt test; do
  python encode_ling.py --model "$MODEL" --inputs "records/$part-inputs.jsonl" --output "$part-new.bin"
done
for part in practice adapt test; do
  python role.py --model "$MODEL" --inputs "records/$part-inputs.jsonl" --output "$part-new-role.bin"
done
python train_triage.py --states dev-new.bin --practice-states practice-new.bin \
  --adapt-states adapt-new.bin --practice-roles practice-new-role.bin \
  --adapt-roles adapt-new-role.bin --output trained.json
python -B comparison.py --states test-new.bin --roles test-new-role.bin --weights trained.json --output scored.json
python -B -S evaluate_triage.py --predictions scored.json
```

[前一版成对排序](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-joint-20261215) · [早期生成式 QLoRA](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1)
