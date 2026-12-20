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

# GitHub 重复 Issue 判定与原帖选择

有人报告「文件夹改名后，搜索结果仍然指向旧路径」。五条旧帖里，一条说「目录重命名后搜索结果没有更新」，还有一条说「目录名带空格时无法改名」。这两条都提到了改名，只有前者解释了新帖里的症状。

这里将 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 用作候选选择器。第一轮让模型在 A 到 E 和 N 中直接选择。第二轮对五条历史候选分别打分，再决定是否匹配。第三轮把检索分与模型分结合起来，单独训练拒答器。推理接口将 N 显示为 `NONE`，表示候选中没有匹配项。维护者仍需检查建议。脚本不会操作 GitHub。

### 快速复核公开结果

在本教程目录中运行以下命令。仅需 Python 3.10 以上版本和网络连接，无须下载基座或配置显卡。脚本从 [GitHub Release](https://github.com/neilmorse/ling-cookbook/releases/tag/ling-issue-duplicates-v1) 获取匿名评测特征包并检查 SHA-256。

```bash
export RUN="$HOME/ling-duplicates"
python3 -B fetch_assets.py --output "$RUN/snapshot"
python3 -B replay_scores.py --input "$RUN/snapshot/scores.jsonl.gz"
```

预期核验 11 个验证配置、3 个旧阈值，以及 4 个测试分区和汇总表各 20 项对照。融合排序在 180 条已召回原帖的查询中排对 150 条。使用独立拒答器后，323 条查询中总体答对 180 条。两个分母对应不同任务。

文件含 1,112 条查询，覆盖 8 个分区，保留 5 个候选的 BM25 分数、三套模型打分、标签和 604 组移除对照。新编号保留仓库内相对顺序和原帖分组折号。包中省略了第三方原文、用户信息和 GitHub 编号。脚本可复核给定分数之后的决策。重做文本检索、核查时间、独立验证标注或重新训练 LoRA 需要自备第 3 节的语料。

## 1. 先看两个例子

在本目录中运行以下代码。`demo.jsonl` 包含六条独立编写的英文样例，每类一条。第一个例子应该选 C，第二个需要拒绝匹配。样例只用于检查流程。

```{code-cell} python
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("demo.jsonl").read_text().splitlines()]
for row in rows[:2]:
    print(row["query"])
    for slot, text in zip("ABCDE", row["candidates"]):
        print(slot, text)
    print("Gold", "NONE" if row["label"] == "N" else row["label"])
```

## 2. 准备单卡环境

在仓库中打开本目录，先运行 `python -B -m unittest` 检查数据与指标。下面使用 Linux、Python 3.12 和一张支持 BF16 的 NVIDIA GPU。请将可见设备编号改成你要用的空闲卡。模型、数据和训练输出都放在仓库外。

```bash
python3.12 -m venv "$HOME/.venvs/ling-duplicates"
source "$HOME/.venvs/ling-duplicates/bin/activate"
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
export RUN="$HOME/ling-duplicates"
mkdir -p "$RUN"
python download.py --model "$RUN/models"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models"
python evaluate.py --model "$RUN/models" --data demo.jsonl --output "$RUN/demo.json"
```

下载脚本复用[相邻教程的文件清单](../traceable-dialogue-memory/model-files.json)，从 [ModelScope](https://modelscope.cn/models/inclusionAI/Ling-3.0-tiny) 下载并逐文件核对 SHA-256。模型自带 Python 实现，加载时会执行它。请使用核验过的本地副本。首次调用会编译 Triton 内核。

### 使用发布的适配器

[下载两份 LoRA 与配置](https://github.com/neilmorse/ling-cookbook/releases/tag/ling-issue-duplicates-v1)，按前述步骤准备基座与依赖。下列命令用演示样本分别检查两份适配器。最后一条命令仅需 PyTorch 和特征包，默认在 CPU 上重新拟合第 7 节同条件融合对照。

```bash
python fetch_assets.py --output "$RUN/snapshot" --adapters
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" --adapter "$RUN/snapshot/round1"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" \
  --adapter "$RUN/snapshot/round2" --decision "$RUN/snapshot/round2/decision.json"
python compare_fusion.py --input "$RUN/snapshot/scores.jsonl.gz" --output "$RUN/matched.json"
```

## 3. 构建对照数据

在 `$RUN/inputs.jsonl` 中每行放一条经授权、脱敏的 Issue。以下两行展示字段，实际需要足够的历史帖供检索。

```json
{"repo":"example/editor","number":1,"created_at":"2026-01-02T00:00:00Z","title":"Old search paths after rename","body":"","duplicate_of":null}
{"repo":"example/editor","number":8,"created_at":"2026-02-02T00:00:00Z","title":"Search hits point to stale file names","body":"After renaming a directory","duplicate_of":1}
```

1. `duplicate_of` 指向同仓库更早的已确认原帖。未标记的帖子可以进入候选池。前两轮仅用有明确链接的重复帖作为查询。过滤断链、跨簇文本相同的样本和显式排除的簇。
2. 按仓库和查询时间取 70% 与 85% 分位点分区。跨区的原帖簇保留在最新分区，舍去较早分区的查询。独立仓库整仓留出。训练、验证和测试使用各自的历史候选池。
3. 对每个查询，仅在同分区、同仓库、严格更早的根帖上计算 BM25，标题计两次。保留得分为正的前五条并打乱，少于五条时跳过。原帖没被召回就标 N。保留第六条，方便移除原帖后补位。
4. 清洗后保留标题前 110 个字符和正文前 85 个字符。每条最多输入 44 个词元。模型看不到编号、检索排名、原帖链接和标签。

## 4. 训练与复测

```bash
python prepare.py --input "$RUN/inputs.jsonl" --output "$RUN/data" \
  --holdout-repo QwenLM/qwen-code --holdout-repo langchain-ai/langchain --seed 42
python train.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
  --validation "$RUN/data/validation.jsonl" --output "$RUN/adapter"
python evaluate.py --model "$RUN/models" --adapter "$RUN/adapter" \
  --data "$RUN/data/test.jsonl" "$RUN/data/holdout.jsonl" \
  --train "$RUN/data/train.jsonl" --validation "$RUN/data/validation.jsonl" --pairs --latency 98 --output "$RUN/comparison.json"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" --adapter "$RUN/adapter"
```

如果没有单独留出的仓库，去掉 `--holdout-repo` 和评测命令中的 `holdout.jsonl`。训练与验证文件应非空，验证集要同时有命中和缺失样本。每次训练使用新的输出目录。

[配置](config.json)固定随机种子 42，批量 8，训练两轮。冻结基座、专家和路由，只在最后八层注意力投影上训练 rank 8、alpha 16 的 LoRA。关闭思考和 KV 缓存，右侧补齐，取最后一个有效位置计算六分类交叉熵。按验证集原帖选对率与缺失拒答率的算术平均值选择适配器，平分时保留早一轮。

## 5. 如何读结果

测试查询来自 GitHub 已标记的重复关系。VS Code 的训练、验证和测试集分别有 440、92、98 条。另取 16 条 LangChain 和 2 条 Qwen Code 查询检验跨仓库表现。跨仓样本仅涉及 12 个原帖，适合初步观察。

- 测试集 98 条里有 78 条召回原帖。选对率以这 78 条为分母，误选率以剩下的 20 条为分母。总体准确率同时计入选对与正确拒答。
- BM25 直接取第一条的策略没有拒答功能。逐对方式取 Y 与 N 分数差最大且大于零的唯一候选。加载 LoRA 后的逐对结果用于检查迁移能力，适配器只接受过整组选择训练。
- 将五条候选循环左移一位，按帖子的身份比较两次选择。对于已召回的原帖，再用第六条候选替换它，单独统计仍然误选的次数。
- 在首个评测集上按固定种子打乱全部 98 条，逐条计时。预热后计算含分词和结果回传的 P95，不含模型加载、检索或网络请求。显存按 PyTorch 峰值已分配内存记录。

这些样本只能检验已知原帖缺席时能否拒答。未标注的工单也可能相关，历史帖内容可能在创建后编辑过。候选池经过分区和根帖过滤，因此结果不能直接推算到完整仓库的线上流量。第三方工单文本和训练权重未随代码分发。

### 单张 RTX A6000 上的结果

第 2 轮在验证集上得分较高。训练峰值显存为 18.17 GiB，保存的 LoRA 包含 934,912 个可训练参数。下表按每批 8 个查询统计，尾批保留。

| 方法 | 总体正确 | 召回后选对 | 缺失时误选 ↓ | 移除后误选 ↓ | 轮换一致率 |
|---|---:|---:|---:|---:|---:|
| BM25 第一条 | 58/98 | 58/78 | 20/20 | — | — |
| 原生整组 | 33/98 | 14/78 | 1/20 | 4/78 | 77.6% |
| LoRA 整组 | 36/98 | 22/78 | 6/20 | 16/78 | 61.2% |
| 原生逐对 | 52/98 | 51/78 | 19/20 | 78/78 | — |
| LoRA 逐对 | 51/98 | 50/78 | 19/20 | 76/78 | — |

整组微调多选对了 8 条原帖，也多误选了 5 条。选对率和正确拒答率的等权平均从 56.5% 降至 49.1%。整组模型跨仓库答对数从 10/18 变为 12/18。当前证据不足以支持用这一版模型自动标记重复工单。

| 方式 | 单条答对 | 单条与批量同选 | 单条 P95 | 单条峰值显存 |
|---|---:|---:|---:|---:|
| 原生整组 | 35/98 | 95/98 | 282 ms | 14.78 GiB |
| LoRA 整组 | 36/98 | 90/98 | 288 ms | 14.79 GiB |
| 原生逐对 | 53/98 | 82/98 | 288 ms | 15.00 GiB |
| LoRA 逐对 | 54/98 | 85/98 | 290 ms | 14.87 GiB |

单条执行与批量执行的选择存在差异。一次独立加载后的验证答对数为 37/92，训练时为 38/92。最终在固定种子的进程中确认适配器张量与磁盘一致，并在相同输入上连续两次复现 38/92。尚未确定早先波动的原因。参见[评测记录](results/comparison.json)和[训练记录](results/history.json)。

## 6. 第二轮实验 · 逐对排序和拒答

第一轮 LoRA 虽然选对了更多原帖，但也更容易在候选不匹配时选错。第二轮从同一基座重新训练，保留相同的 440 条查询、LoRA 层、学习率和训练轮数。

1. **挖掘难负样本。** 只让原生模型给训练集前五条候选逐对打分。排除已知原帖，保留分数最高的其他帖子，再取 BM25 首位。如果首位是原帖或已被选中，则改用模型分数第二高的非原帖。共得到 289 对已知正例和 880 对弱负例。8 条查询的第六候选正好是原帖，训练不把备用候选当负例。
2. **给每条候选独立打分。** 输入中没有位置字母，每对只计算 Y 和 N 的分数差。先按候选文本排序，右侧补齐到 192 个词元，推理后还原到调用者给出的顺序。对正例和负例分别取二元损失均值，再加一项鼓励正例分数高出负例至少 1 的平滑排序损失。原帖缺失的查询只贡献负例损失。
3. **校准拒答。** 记候选分数为 $s_i$，唯一最高分的位置为 $k$。用 $s_k - \log(1 + \sum_{j \ne k} e^{s_j})$ 同时考虑其他候选和拒答。并列最高或未严格超过阈值时输出 `NONE`。这个分数用于排序和决策，没有概率校准保证。
4. **锁定阈值和检查点。** 只用 92 条验证样本。以 0.5 为步长在 −12 到 12 之间搜索，并保留全部拒答的选项。24 条自然缺失和 68 条移除原帖的验证样本，分别最多允许 3 次和 8 次误选。满足上限后，原帖选对率占 50%，两种正确拒答率各占 25%。保存得分最高的检查点和阈值。测试集上的误选率可能超过 12.5%。

5. **复核拒答范围。** 两个训练轮次在验证集上都只选对了 10/68 条已召回的原帖，因此在冻结检查点后用同一验证集细搜。对原生模型和两个适配器分别比较原阈值、步长 0.05 的相对分阈值和步长 0.05 的最高分阈值。仍按上一步的目标和限制选取，平分时优先保留粗搜方案。测试集不参与选择。

```bash
python mine.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
  --output "$RUN/mined.json"
python train_pairs.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
  --validation "$RUN/data/validation.jsonl" --mined "$RUN/mined.json" \
  --output "$RUN/pairs"

compare_ling_duplicates() {
  python compare_pairs.py --model "$RUN/models" --train "$RUN/data/train.jsonl" \
    --validation "$RUN/data/validation.jsonl" \
    --data "$RUN/data/test.jsonl" "$RUN/data/holdout.jsonl" "$@"
}
compare_ling_duplicates --latency --output "$RUN/base.json"
compare_ling_duplicates --latency --adapter "$RUN/adapter" --output "$RUN/round1.json"
compare_ling_duplicates --latency --adapter "$RUN/pairs" --output "$RUN/round2.json"
compare_ling_duplicates --refine --output "$RUN/base-refined.json"
compare_ling_duplicates --refine --adapter "$RUN/adapter" --output "$RUN/round1-refined.json"
compare_ling_duplicates --refine --adapter "$RUN/pairs" --output "$RUN/round2-refined.json"
head -n 1 demo.jsonl | python infer.py --model "$RUN/models" --adapter "$RUN/pairs" \
  --decision "$RUN/round2-refined.json"
```

沿用第 4 节的环境变量、数据分区和第一轮适配器。没有额外仓库时去掉 `holdout.jsonl`。额外测试文件可以追加到 `--data`。使用 `--decision` 指定相应的细搜结果文件，推理时只读取 `method` 和 `threshold`。省略时第二轮适配器默认使用同目录的 `threshold.json`，即训练时保存的粗搜工作点。原生和第一轮默认整组推理。

### 复测结果

第二轮从头训练新的 LoRA，训练峰值显存 19.95 GiB。保存第一个训练轮次。细搜在验证集上选中了绝对分规则，最高 Y−N 分差严格大于 1.0 才给出建议。

下表按每批 8 个查询统计。逐对方法都采用同一套推理和阈值选择流程，整组方法保留第一轮的原始输入方式。均衡准确率是召回后选对率与自然缺失时正确拒答率的平均数。移除实验单独报告。

### VS Code 测试集

| 方法 | 总体答对 | 原帖在场时选对 | 缺失时误选 ↓ | 移除后误选 ↓ | 均衡准确率 | 换序一致率 |
|---|---:|---:|---:|---:|---:|---:|
| 原生整组 | 33/98 | 14/78 | 1/20 | 4/78 | 56.5% | 77.6% |
| 第一轮整组 | 36/98 | 22/78 | 6/20 | 16/78 | 49.1% | 61.2% |
| 原生逐对 | 41/98 | 23/78 | 2/20 | 11/78 | 59.7% | 100.0% |
| 第一轮逐对 | 37/98 | 19/78 | 2/20 | 9/78 | 57.2% | 100.0% |
| 第二轮逐对 | 36/98 | 18/78 | 2/20 | 8/78 | 56.5% | 100.0% |

不设拒答阈值时，逐对排序将原帖排到首位的次数从原生的 48/78、第一轮的 49/78 提高到第二轮的 55/78，仍低于 BM25 首位的 58/78。细搜后第二轮比第一轮整组少误选 4 条，也少选对 4 条，总体仍为 36/98。逐对方法换序一致，是固定候选次序和位置映射带来的性质。改变批量大小仍可能改变选择。

在新增的 [Zed 仓库](https://github.com/zed-industries/zed/issues)中，按创建时间连续取 3,800 条公开工单，选出 2026 年 10 月 1 日至 12 月 18 日间能沿重复关系找到窗口内更早根帖的 51 条查询。它们对应 44 个根帖。这个集合只在校准后使用，23 条召回原帖，28 条自然缺失。

| 方法 | 总体答对 | 原帖在场时选对 | 缺失时误选 ↓ | 移除后误选 ↓ | 均衡准确率 | 换序一致率 |
|---|---:|---:|---:|---:|---:|---:|
| 原生整组 | 28/51 | 1/23 | 1/28 | 0/23 | 50.4% | 96.1% |
| 第一轮整组 | 27/51 | 2/23 | 3/28 | 2/23 | 49.0% | 84.3% |
| 原生逐对 | 33/51 | 10/23 | 5/28 | 9/23 | 62.8% | 100.0% |
| 第一轮逐对 | 30/51 | 7/23 | 5/28 | 8/23 | 56.3% | 100.0% |
| 第二轮逐对 | 32/51 | 9/23 | 5/28 | 7/23 | 60.6% | 100.0% |

第二轮在 Zed 上误选 5/28 条，在 LangChain 和 Qwen Code 上误选 5/9 条。验证集上限不能保证跨仓库表现。请交由维护者复核。详见[第二轮训练记录](results/pairs/history.json)以及[原生](results/pairs/base-refined.json)、[第一轮](results/pairs/round1-refined.json)、[第二轮](results/pairs/round2-refined.json)的完整细搜结果。

## 7. 第三轮实验 · 融合排序与独立拒答

要把两个问题分开。第一步只比较五个候选，第二步判断排在首位的那个能否推荐给维护者。冻结第 6 节的适配器，用同一张 GPU 拟合两个小模型。

1. **新数据。** 在原有 440 条训练和 92 条验证查询之外，取 [PowerToys](https://github.com/microsoft/PowerToys/issues) 和 [Rust](https://github.com/rust-lang/rust/issues) 的 6,600 条历史 Issue。按仓库和查询时间的 75% 分位点切分，按原帖簇隔离，得到 189 条额外训练查询和 68 条额外验证查询。另取 [Flutter](https://github.com/flutter/flutter/issues) 的 5,000 条历史 Issue 做整仓盲测。
2. **拒答标签。** 除了检索遗漏，另设一类经核验的新问题。仅对由合并 PR 单独关闭、无重复标记或链接、逐条核对修复说明与历史前五条候选后未发现同题的记录加上 `"reviewed_unique": true`，同时保持 `duplicate_of` 为空。训练、验证和盲测各有 123、10、50 条。所有核验信息仅用于定标签。未标注不等于新问题。有限窗口和事后筛选可能漏掉重复帖，也可能使新问题更容易识别。
3. **排序。** 仅用 327 条召回了原帖的训练查询。每条候选取 BM25 分数的 `log1p`、分数除以查询词 IDF 之和、分数相对最高分、倒数排名和独立 Y−N 分差。线性模型最小化五选一交叉熵。
4. **拒答。** 用按原帖分组的五折交叉拟合生成训练首选，防止新排序器直接用自己的训练内预测教拒答器。第二轮适配器已见过旧训练集。另训逻辑回归判断首选是否正确，使用首选得分、领先幅度和两路评分的一致性。移除原帖、补入第六项的对照权重减半。两个模型使用标准化特征和 0.025 的 L2 系数。推理时并列第一直接拒答。
5. **选阈值。** 只在 160 条验证查询上校准。原帖在场时的选对率占一半，漏检、新问题和手工移除的正确拒答率各占六分之一。三组误选率分别不超过 12.5%，对应最多 6/51、1/10、12/99。测试时不保证这个上限。给单独使用 BM25、基座和前两轮适配器的方法也各自训练拒答器并按相同规则校准。

以下是自备语料的复训练习。每套权重在新进程中对盲测集单独打分。额外的 Zed 测试分区可按相同方法以独立仓库处理，将 2026 年 10 月 1 日以后符合第 6 节窗口条件的查询放在 `$R3/data/fresh.jsonl`，再运行评测。公开分数包已包含这个分区。

以下 Bash 命令沿用第 6 节的环境和权重。另备两个与旧数据分离的脱敏文件 `dev-inputs.jsonl` 和 `blind-inputs.jsonl`，格式与第 3 节一致。对每个文件只添加经过复核的新问题标签，不要把闭单、PR 或审核说明放入模型文本。盲测仓库名按实际情况替换。所有验证类别都需要非空。

```bash
R3="$RUN/round3"
mkdir -p "$R3/data"
python prepare.py --with-scores --input "$RUN/inputs.jsonl" --output "$R3/data" \
  --holdout-repo QwenLM/qwen-code --holdout-repo langchain-ai/langchain
python prepare.py --with-scores --development --input "$RUN/dev-inputs.jsonl" --output "$R3/dev"
cp "$R3/dev/train.jsonl" "$R3/data/multi_train.jsonl"
cp "$R3/dev/validation.jsonl" "$R3/data/multi_validation.jsonl"
python prepare.py --with-scores --input "$RUN/blind-inputs.jsonl" --holdout-repo flutter/flutter \
  --output "$R3/unseen"
cp "$R3/unseen/holdout.jsonl" "$R3/data/blind.jsonl"

cache_ling_scores() {
  python score_fusion.py --model "$RUN/models" --output "$R3/$1" "${@:2}" \
    --data "$R3/data/"{train,multi_train,validation,multi_validation}.jsonl
}
cache_ling_scores base
cache_ling_scores round1 --adapter "$RUN/adapter"
cache_ling_scores round2 --adapter "$RUN/pairs"
python train_fusion.py --data "$R3/data" --cache "$R3" --first "$RUN/adapter" \
  --second "$RUN/pairs" --output "$R3/heads.json"

eval_splits=(test)
for name in fresh holdout; do
  if [[ -s "$R3/data/$name.jsonl" ]]; then eval_splits+=("$name"); fi
done
eval_splits+=(blind)
score_ling_test() {
  for split in "${eval_splits[@]}"; do
    python score_fusion.py --model "$RUN/models" --output "$R3/$1" "${@:2}" \
      --data "$R3/data/$split.jsonl"
  done
}
score_ling_test base
score_ling_test round1 --adapter "$RUN/adapter"
score_ling_test round2 --adapter "$RUN/pairs"
python evaluate_fusion.py --data "$R3/data" --cache "$R3" --heads "$R3/heads.json" \
  --previous "$RUN" --splits "${eval_splits[@]}" --output "$R3/results.json"
head -n 1 "$R3/data/blind.jsonl" | python infer.py --model "$RUN/models" \
  --adapter "$RUN/pairs" --fusion "$R3/heads.json"
```

`--fusion` 读取与五个候选一一对应的 `bm25_scores` 和正数 `query_idf`，查询时须从同一个检索池计算。修改模型、分词器、适配器、提示、依赖版本或数据后使用新目录。复用分数时会检查运行配置和输入摘要。只报告每批 8 条的结果，逐条运行可能产生差异。

在验证集上，融合后直接设阈值选对了 34/99 个原帖，多特征拒答器只保留 12/99。为检查特征数量的影响，在查看测试指标前额外拟合了只用首选得分和领先幅度的简化拒答器。它也保留 12/99。按验证得分在两个拒答器中选了多特征版本，单阈值作为对照。

### 同条件对照

排序列统计未设阈值时排对首位的次数。原生、第一轮和第二轮的总体结果均使用各自独立训练的拒答器。BM25 第一条始终给出建议。两个融合方案使用相同排序器。总体答对包括正确拒答，不计移除对照。

| 方法 | VS Code 排序 | VS Code 总体 | Flutter 排序 | Flutter 总体 | Flutter 漏检时误选 ↓ | Flutter 新问题误选 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| BM25 第一条 | 58/78 | 58/98 | 54/70 | 54/156 | 36/36 | 50/50 |
| 原生 | 48/78 | 37/98 | 41/70 | 87/156 | 8/36 | 8/50 |
| 第一轮 | 49/78 | 31/98 | 44/70 | 90/156 | 5/36 | 3/50 |
| 第二轮 | 55/78 | 39/98 | 45/70 | 87/156 | 8/36 | 9/50 |
| BM25 + 单阈值 | 58/78 | 23/98 | 54/70 | 103/156 | 5/36 | 4/50 |
| BM25 + 拒答器 | 58/78 | 40/98 | 54/70 | 95/156 | 5/36 | 6/50 |
| 融合 + 单阈值 | 67/78 | 49/98 | 59/70 | 97/156 | 19/36 | 24/50 |
| 融合 + 拒答器 | 67/78 | 39/98 | 59/70 | 96/156 | 4/36 | 4/50 |

在 Flutter 的 70 个已召回原帖中，融合排序比 BM25 多排对 5 个。独立拒答器在 50 条新问题中误选 4 条，比直接给融合分设阈值少 20 条，但也只正确推荐了 18 个原帖。单独使用 BM25 分数除以查询 IDF 总和再设阈值，在 Flutter 答对 103/156，超过第三轮的 96/156。建议让维护者复核排序结果，避免直接自动关闭工单。

表中 Flutter 逐对结果使用独立进程复测。最初在同一个进程轮换适配器时，PEFT 提示已有适配器配置。第一轮有 10 组分数发生变化，第二轮仅最后四条查询的分数有变化，融合排序从 60/70 变为 59/70，融合与独立拒答器组合的 156 条决定和 70 个移除对照均不变。具体原因未确定。

各分区的历史候选池受分区、事后确认的重复关系和时间窗口影响。不同仓库的误选率可能相差很大。详见[分区统计](results/fusion/splits.json)、[验证与参数](results/fusion/heads.json)及[全部对照](results/fusion/results.json)。

### 微调本身带来了多少提升

在评测完成后的复核中，保持五个候选、交叉拟合折、特征、正则强度、校准规则和多特征拒答器不变，给三套冻结模型分别重训相同的融合流程。此项追加对照没有用于改选模型或阈值。表中四个测试集按查询数合计，Flutter 单列。直接逐对排序仅按各自的 Y−N 分数比较。

| 冻结模型 | 直接逐对排序 | 加入 BM25 后排序 | 融合并拒答后总体 | Flutter 融合排序 | Flutter 融合并拒答后总体 |
|---|---:|---:|---:|---:|---:|
| 原生 | 110/180 | 149/180 | 184/323 | 60/70 | 97/156 |
| 第一轮 | 113/180 | 148/180 | 179/323 | 60/70 | 94/156 |
| 第二轮 | 121/180 | 150/180 | 180/323 | 59/70 | 96/156 |

单独用模型时，第二轮比原生多排对 11 条。融合同样的 BM25 特征后，差距缩小为 1 条，加入拒答器后原生多答对 4 条。BM25 自身排对 132/180，融合方案相对它的收益不能全部归因于 LoRA。独立仓库不足以证明稳定的泛化优势。详见[同条件重训记录](results/fusion/matched.json)。

**隔离与限制。** 本地核验过 3,672 个不同的 Issue。不同分区之间没有共享编号、原帖簇、规范化全文或经 44 个词元截断后相同的规范化文本。部分不同候选共享标题或异常模板。VS Code 测试池按分区筛出 475 个根帖，检索命中 78/98。在相同的源快照中改用全部 3,141 个合格根帖并继续限制时间早于查询，检索命中降为 70/98。这个离线重排任务无法直接衡量实时全库检索能力。原帖关系和闭单证据反映采集时状态，可能晚于查询发生时间。

**复现边界。** 旧日志采用独立运行的分数。用公开分数重选第二轮的三套拒答阈值，选择结果相同，但第一轮适配器的验证移除误选为 7/68，原记录为 6/68。第三轮决策表按归档分数重放。

## 8. AI 使用说明

使用 Codex 辅助编写 BM25 数据构建、LoRA 训练、评测脚本与测试，并起草六条演示工单。重复标签来自 GitHub 的重复关系。第三轮还使用 Codex 逐条核对修复证据和历史候选，给独立问题打标签。为了避免模型通过位置或元数据猜答案，脚本隔离原帖簇、从语言模型提示中移除检索排名，并用候选轮换和原帖移除做对照。
