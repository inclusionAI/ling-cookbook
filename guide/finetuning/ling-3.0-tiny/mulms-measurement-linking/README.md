# Ling-3.0-tiny 能把数字连到正确的性质吗？

英文材料文献里，一句话可以同时出现测量、条件、结果和多个读数。以 “The length and width were 18 mm and 4 mm, respectively.” 为例，按距离找最近性质会把两个数都连到 width。这个项目把任务拆成可以逐项核查的有向关系，训练小型适配器判断每条候选边，并将两端定位到同一份原始语料。

**适用范围**　输入是单句和已有实体跨度，输出为测量结果、实验条件及性质数值三类关系。实体识别、PDF 解析、表格恢复、跨句推理和自由生成 JSON 的质量不在本任务的分数内。

**读者路线**　第一次接触微调，先运行下一节的四道练习，再读教程第 3.1 节，追踪一道真实训练题的参数更新。只想核对论文得分，可在第 2 节用 CPU 重放。要用自己输入的句子，在第 3 节加载适配器。从头训练则按第 4 节逐项运行。

[数据与评测定义](METHODS.md) · [实验计划](refine-logs/EXPERIMENT_PLAN.md) · [运行记录](refine-logs/EXPERIMENT_TRACKER.md) · [训练配置](recipe.json) · [示例输入](examples.jsonl) · [任务说明](https://github.com/inclusionAI/ling-cookbook/issues/11)

## 从一道题开始

在 [中文 Notebook](mulms-measurement-linking-zh.ipynb) 里可以从头运行一个简化梯度更新、核对模型选择，再比较真实模型在新论文上的表现。笔记本本身不启动训练。项目的 Python 文件、运行脚本和教程 MyST 源文件同样收录在仓库的 `src/guide/finetuning/ling-3.0-tiny/mulms-measurement-linking/`。向上游贡献时，按仓库约定先编辑源文件，再在仓库根目录执行 `python3 scripts/compile_notebooks.py`。下面所有操作在 `guide/` 下的成品目录进行。

在本目录用 Python 3.11 或更新版本即可重放下方练习，无需模型、显卡或第三方库。四题依次为长与 18 mm、长与 4 mm、宽与 18 mm、宽与 4 mm。A 表示连，B 表示不连。把命令中的四个字母换成自己的答案。

```bash
python -X utf8 lesson.py --guess BBAA --question 3
```

第三题只看距离很容易答 A。结合 respectively（分别），18 mm 描述的是长度，第三题应答 B。脚本按行展示原模型和适配器在自造句上的真实输出、输入提示、字符位置及单题损失。这里读取已经保存的结果，运行第三节的命令可以重新推理。训练用的标签来自 MuLMS。此练习只说明问题，正式结果看下面的论文测试集。

## 本机实测

**直接加载保存的模型**　[完整模型重算](results/test_direct.json) 的三类关系微 F1 从 61.83% 升至 79.28%。下表为同一模型用冻结前缀缓存做的主对照。两种算法的适配器在一条条件题上判断有差异，A 减 B 分别为 +0.01529（缓存）和 −0.04608（完整）。后者少命中一条。数值与性质的连接未受影响。

正式测试使用与训练、验证互斥的 7 篇论文、241 个入选句、1,795 个候选判断和 644 条标注边。主结果是未调阈值的量化基座与全量适配器，解码规则相同。以去掉 1 条训练重复句的验证集选择权重，主模型选中第 4 轮。测试前记录 [适配器指纹](results/frozen.json)。

| 方法 | 三类微 F1 | 结果 F1 | 条件 F1 | 数值 F1 | 路径 F1 | 多对象数值全对 | 竞争错连率 ↓ | 归属全对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 最近性质 | — | — | — | 67.98% | — | — | 8.31% | 80.56% |
| 百灵原始基座 | 61.83% | 73.78% | 37.28% | 63.02% | 37.79% | 17.86% | 4.79% | 39.58% |
| 仅用训练集调阈值 | 64.03% | 74.37% | 47.37% | 68.57% | 41.27% | 17.86% | 9.58% | 50.69% |
| 逻辑回归 | 73.23% | 76.57% | 57.33% | 79.91% | 52.93% | 46.43% | 3.83% | 74.31% |
| 百灵 LoRA 全量 | 79.37% | 84.60% | 71.35% | 78.48% | 59.06% | 44.64% | 2.24% | 68.75% |
| 随机删等量 | 78.10% | 82.73% | 72.05% | 76.43% | 54.04% | 28.57% | 9.90% | 63.89% |
| 删除全部竞争对 | 79.05% | 85.03% | 69.51% | 77.85% | 57.40% | 37.50% | 11.50% | 60.42% |
| 百灵 LoRA 留领域 | 78.19% | 82.93% | 71.20% | 76.81% | 57.88% | 44.64% | 2.56% | 68.75% |
| 逻辑回归留领域 | 73.08% | 76.12% | 55.05% | 80.92% | 51.28% | 46.43% | 3.51% | 77.78% |

**主要差异**　微调的严格边级微 F1 从 61.83% 变为 79.37%，变化 +17.54 个百分点。命中 527、误报 157、漏报 117。新增命中 139，丢失原有正确边 38，去掉误报 211，新引入误报 60。以论文为单位重抽 5,000 次，差值的描述性 95% 区间为 +12.60 至 +20.37 个百分点。测试文献数较少，不能把该区间当作对其他数据保证的改进幅度。

**如何复核**　[原模型](results/test_base.json)、[适配器](results/test_tuned.json)、[验证与重载记录](results/history.json)、[证据及错连](results/test_audit.json)、[留领域对照](results/domain_comparison.json)。各行均使用相同的人工实体。每个领域只涉及一篇测试论文，留领域训练也改变了训练样本量。最近性质仅处理数值。两种等量删减仅改变训练，测试不会读取竞争标志。

**为什么调整训练范围**　[第一版及等批量对照](results/dense_controls.json) 中，只训练输出投影、批量为 128 的完整验证微 F1 为 49.08%，比基座的 55.75% 更差。将其批量改成 32，验证微 F1 为 59.49%。在相同批量下改为六个注意力投影得到 68.89%。另有 [表示诊断](results/validation_probes.json)，仅使用训练和验证集，未参与测试排名。

[输入方案选择](results/validation_modes.json) 在正式测试前完成。选择依据只使用最后一列。前面三列均为完整验证集的微 F1，单投影与六投影采用相同批量 32。选中 context，上方测试表的所有百灵方法均采用这一输入。

| 输入 | 基座 | 单投影 | 六投影 | 六投影去重验证集 |
| --- | ---: | ---: | ---: | ---: |
| plain | 55.75% | 59.49% | 68.89% | 68.96% |
| context | 62.26% | 70.38% | 81.25% | 81.35% |

**三个种子的稳定性**　以下各项均为百分数，给出均值和样本标准差。种子为 42、137、2026，主表仍用预先指定的 42。[各次结果](results/test_seeds.json) 反映了训练、初始化及随机删除样本造成的共同变化。

| 训练方式 | 三类微 F1 | 数值 F1 | 路径 F1 | 竞争错连率 ↓ | 归属全对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 百灵 LoRA 全量 | 79.68 ± 0.27 | 79.90 ± 1.27 | 59.52 ± 0.41 | 2.98 ± 1.03 | 70.83 ± 1.84 |
| 随机删等量 | 78.13 ± 0.33 | 77.34 ± 1.92 | 56.19 ± 2.20 | 7.99 ± 2.54 | 66.20 ± 5.26 |
| 删除全部竞争对 | 78.19 ± 1.70 | 75.99 ± 3.01 | 56.35 ± 1.69 | 13.74 ± 3.87 | 60.19 ± 3.13 |

**完整模型复评**　另从保存的适配器读取权重，对全部 1,795 个测试判断重跑前向。[原始基座和微调组](results/test_direct.json)分别有 0、1 个决策与缓存评测不同，完整前向 F1 为 61.83% 和 79.28%。选定输入的八个阶段末次执行所记 PyTorch 峰值保留显存最大值为 7.85 GiB，未计入驱动、显示和其他程序。

**合成诊断**　每对只交换两个词，保留所有实体的文字和位置。预期四个候选全部翻转。下表汇总 [独立自造句](results/contrast.json)，与正式论文指标分开。两句全对要求该对的八道判断都答对。两个模板只能揭示特定失效模式。运行 `python contrast.py --example 0` 查看逐条连线。

| 交换内容 | 方法 | 两句预测相同 ↓ | 改变判断 | 该候选在两句都对 | 两句全对 |
| --- | --- | ---: | ---: | ---: | ---: |
| 前者与后者 | 百灵原始基座 | 0/8 | 12/32 | 12/32 | 0/8 |
| 前者与后者 | 逻辑回归 | 8/8 | 0/32 | 0/32 | 0/8 |
| 前者与后者 | 百灵 LoRA 全量 | 0/8 | 19/32 | 19/32 | 0/8 |
| 结果与设定 | 百灵原始基座 | 2/8 | 9/32 | 7/32 | 0/8 |
| 结果与设定 | 逻辑回归 | 8/8 | 0/32 | 0/32 | 0/8 |
| 结果与设定 | 百灵 LoRA 全量 | 6/8 | 2/32 | 2/32 | 0/8 |

这项额外检查暴露了一个局限。虽然前者与后者类中的两次都答对次数增加，角色类的配对判断反而下降。两种百灵和逻辑回归都没有整对全对的例子。真实测试中，微调模型数值精确率为 87.57%，召回率为 71.10%。逻辑回归分别为 81.43%、78.44%，纯数值 F1 仍较高。模型选择应结合错连与漏连的业务成本。

**示例与资产**　[基座输出](results/base_examples.jsonl) 与 [微调输出](results/tuned_examples.jsonl) 是完整前向的自造句结果。配套适配器单独打包为 Ling-MuLMS-Adapter.zip，主权重 SHA-256 为 `9b4db6151438147c169662374f1e64393e6d6ee7485a727636b0882cc258ad66`。[下载适配器](https://github.com/0iostream/ling-cookbook/releases/download/mulms-v1.0.0/Ling-MuLMS-Adapter.zip)，解压与校验见第 3 节。

<details>
<summary>查看 291 条完整验证句的结果</summary>

| 方法 | 三类微 F1 | 结果 F1 | 条件 F1 | 数值 F1 | 路径 F1 | 多对象数值全对 | 竞争错连率 ↓ | 归属全对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 最近性质 | — | — | — | 66.67% | — | — | 11.75% | 76.60% |
| 百灵原始基座 | 62.26% | 72.49% | 43.85% | 64.58% | 40.07% | 29.27% | 4.27% | 44.68% |
| 仅用训练集调阈值 | 66.13% | 71.08% | 58.61% | 68.88% | 45.24% | 29.27% | 10.04% | 51.06% |
| 逻辑回归 | 75.63% | 73.82% | 68.29% | 83.33% | 57.14% | 59.76% | 2.56% | 76.17% |
| 百灵 LoRA 全量 | 81.25% | 84.79% | 78.47% | 79.52% | 62.95% | 48.78% | 4.49% | 63.83% |
| 随机删等量 | 76.92% | 80.79% | 73.64% | 75.64% | 57.24% | 37.80% | 14.96% | 58.72% |
| 删除全部竞争对 | 77.01% | 81.85% | 75.00% | 74.02% | 55.56% | 39.02% | 23.29% | 55.74% |

</details>

## 1　准备独立环境

下述命令从当前目录执行。实验机器为 Windows 的 WSL2 Ubuntu 24.04 x86-64，Python 3.11，桌面版 RTX 5070 Ti 16 GB。单卡环境需能运行 CUDA 13 对应的 PyTorch、BF16、Triton 和 FLA。默认输入的整句特征约 10 GB，建议模型、依赖与缓存合计留出 45 GB 以上。已安装匹配版本时可跳过安装。在新环境里使用以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements-linux-py311-cu130.txt
python -m pip check
```

固定 PyTorch 2.13.0、Transformers 4.57.6、PEFT 0.18.1、bitsandbytes 0.49.2、FLA 0.4.2。依赖锁面向上述平台。不要覆盖日常训练环境或将 Windows 与 Linux 的 wheel 混装。

## 2　取得原始数据和模型

```bash
python corpus.py --download --raw raw --out data
bash run.sh cpu
python download.py --model Ling-3.0-tiny
bash run.sh prepare
```

- 只验证预处理和 CPU 基线时前两行足够。单独的 `python tests.py` 只需 Python 3.11 和 NumPy，无需显卡或下载语料。转换原始数据另需 PyArrow。
- 语料来自 [MuLMS 固定版本](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS/tree/bc1c97d63b194e1102ff2e80f1b1bd7379148d6a/MuLMS_Corpus)。如果已在别处下载这三个 Parquet 文件，可分别存成 `raw/train.parquet`、`raw/validation.parquet`、`raw/test.parquet`，直接运行 CPU 阶段。
- [原模型固定快照](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)共约 15.8 GB，按 [文件清单](model_files.json) 做 SHA-256 检查。模型采用官方自定义代码，加载时启用 `trust_remote_code`，请先核对固定快照。下载器支持分片续传，`--allow-mirror` 允许使用 ModelScope 上与清单逐字节一致的文件。已有本地模型时可设置 `export MODEL=/path/to/Ling-3.0-tiny` 并跳过下载。路径最后一级建议保留模型名称。
- WSL 无法联网时，两条下载命令可先在能访问公开源的 Windows Python 3.11+ 中运行。模型下载脚本只用标准库。数据转换需要 PyArrow。随后在 WSL 中从同一目录运行 `bash run.sh cpu` 和 `bash run.sh prepare`。后续命令全部本地执行。
- CPU 阶段写出 `data/` 与 `runs/`，准备阶段核验权重并生成提示缓存。输入和金标分开，只有训练及评分脚本读取答案。修改数据、建模代码、模型版本、提示或批处理后使用新的运行目录，避免混用缓存。

### 免显卡复算正式测试

取得公开语料并转换后，只需 NumPy 和 PyArrow 即可核对已发布的预测。第一条命令把 [二值预测](results/decisions.json) 按相同候选顺序还原，核对输入文件和候选顺序指纹，重算主表、切片、路径和论文配对差异。第二条独立使用原始 Parquet 编号复核三类计数。第三条把第一条入选测试句的各个候选和字符位置列出。下列命令不会训练、生成新预测或改动已发布成绩。

```bash
python replay.py --out runs/replay
python verify_results.py --split test --out runs/replay --methods base tuned direct_base direct_tuned calibrated logit random_drop no_competitors lodo lodo_logit
python replay.py --uid electrolysis_02:1487:1664
```

## 3　直接使用已经训练的适配器

将适配器目录设为 `ADAPTER`，其中应有 `adapter_config.json` 和 `adapter_model.safetensors`。默认目录为 `adapter/`。准备好模型即可跑合成示例。完整测试另需第二节生成的数据，无需训练或内部特征缓存。

```bash
curl -fL 'https://github.com/0iostream/ling-cookbook/releases/download/mulms-v1.0.0/Ling-MuLMS-Adapter.zip' -o Ling-MuLMS-Adapter.zip
echo 'b594e12d20168e4fed897042c59ac65c09722b38c1b63db7164d4fd101e6d93d  Ling-MuLMS-Adapter.zip' | sha256sum -c -
python -m zipfile -e Ling-MuLMS-Adapter.zip .
(cd adapter && sha256sum -c SHA256SUMS)
export ADAPTER=adapter
bash run.sh demo
bash run.sh evaluate
```

修改 `examples.jsonl` 就能尝试自己的英文材料句。也可通过以下命令明确指定输入、输出。原始分差和复核提示与实体位置一并输出。没有显卡时，最后一行可演示最近性质规则的局限。

```bash
python infer.py --model "${MODEL:-Ling-3.0-tiny}" --adapter "$ADAPTER" --input examples.jsonl --out direct/custom.jsonl
python infer.py --nearest --input examples.jsonl --out direct/nearest.jsonl
```

`direct/test_direct.json` 含完整前向的基座、适配器成绩和配对差异。使用 `--nearest` 仅运行位置规则，不加载模型。

## 4　从零复现全部训练

完成第二节后，在显卡空闲时按顺序执行。训练不需要先取得已有适配器。

```bash
bash run.sh extract
bash run.sh fit
bash run.sh domain-fit
bash run.sh seed-fit
bash run.sh test
bash run.sh domain-test
bash run.sh seed-test
bash run.sh compare
```

| 阶段 | 实际完成的工作 | 要检查的输出 |
| --- | --- | --- |
| extract | 冻结基座，提取训练和验证特征，给出未微调与训练集阈值校准基线 | `runs/validation_base.json`、`runs/thresholds.json` |
| fit | 24 条小样本检查，训练三组 LoRA 与等批量投影对照，验证、保存、重载、锁定 | `runs/frozen.json`、`runs/tuned/adapter/` |
| domain-fit | 额外训练七个排除指定领域的适配器 | `runs/domain_frozen.json` |
| seed-fit | 以种子 137 和 2026 重复三组训练并锁定权重 | `runs/replica_frozen.json` |
| test | 重验锁定指纹，运行 CPU 及模型测试对照，逐条回查原始实体 | `runs/test_audit.json`、`runs/test_tuned.json` |
| domain-test | 用排除测试领域监督的折模型和相同划分的逻辑回归评估 | `runs/domain_comparison.json` |
| seed-test | 统计三个种子的各项成绩及均值、样本标准差 | `runs/test_seeds.json` |
| compare | 不读前缀特征，独立重跑全测试并统计决策差异 | `direct/test_direct.json` |

只复现主结果可跳过成对的 domain 和 seed 阶段。实际推理的 `--adapter` 可指向 `runs/tuned/adapter`。若只想检查模型能否加载，可先用 `python experiment.py probe --model "${MODEL:-Ling-3.0-tiny}"` 跑一个验证批次。

### 可选实验　追踪一道训练题怎样影响一个 LoRA 参数

运行过默认的 `fit` 后，可执行下方命令。它从公开训练集选中一条含两个同名性质的样本，另建临时适配器，先关掉随机丢弃只学这一题，再按种子 42 的原顺序重放训练，核对选中轮次的适配器和原始批次日志。不会覆盖已保存权重。与核心实验分开，额外需要单卡和训练特征缓存。

```bash
python trace_step.py --model "${MODEL:-Ling-3.0-tiny}" --out diagnostics/train_example.json
```

读 `isolated[0]` 确认单题实验前后的概率、损失和梯度。再读 `replay.records[0]` 查看同题第一次参加正式批量训练时的梯度贡献、整批梯度和参数改变量。原始基座与可求导后缀的浮点运算可能略有差异，单步影响应在同一计算路径内比较。若更换硬件、发生过断点恢复或数值路径不同，重放不保证逐位一致。以 `full_replay_matches` 和最大差异记录为准。

### 额外复现开发阶段的比较

以下步骤从前面的默认结果继续。为避免覆盖不同输入的缓存，另用 `features_plain/` 与 `runs_plain/`。增加约 6 GB 空间。只需训练和验证，不做第二次测试。前两种输入都在同一模型和实体候选上比较。

```bash
export MODEL="${MODEL:-Ling-3.0-tiny}"
python encode.py --model "$MODEL" --prompt-mode plain --out features_plain --splits train validation
python experiment.py extract --model "$MODEL" --features features_plain --out runs_plain
python probe.py --features features_plain --out runs_plain/validation_probes.json
python experiment.py fit --model "$MODEL" --features features_plain --out runs_pilot --recipe pilot.json
python experiment.py fit --model "$MODEL" --features features_plain --out runs_plain
python select_prompt.py --plain runs_plain --context runs --out validation_modes.json
```

其中 pilot 只学习末层输出投影，批量为 128。其余 fit 命令在批量 32 下训练六个投影，并自动补跑同批量的单投影对照。两个输入各自的微调提升都应相对同输入的未微调模型计算。各项定义参见 [实验计划](refine-logs/EXPERIMENT_PLAN.md)。

显卡启动前会连续读取三次空闲显存和利用率。遇到 `GPU_BUSY` 不会加载模型，遇到 `GPU_YIELD` 表示当前进程检测到显存压力并退出。释放显卡后重跑同一阶段即可复用完整批次和训练断点。显存监测不能保证预知其他进程的突发分配。断点含本地优化器和随机数状态，仅使用自己生成的文件。数值误差、硬件和依赖版本均可能影响当前轮次，按验证和重载记录判断差异。

## 5　怎样复核一条结果

```bash
python metrics.py --split test --pred runs/test_tuned.jsonl --out runs/rescored.json --proof runs/proof.jsonl
python audit.py --split test
python verify_results.py --split test --methods base tuned
```

第一行只从保存的预测重算指标并输出每条被接受的证据。第二行重新读取原始数据，验证候选端点、标签和计分结果。若跑了留领域实验，请改用 `python audit.py --split test --methods base calibrated logit tuned random_drop no_competitors lodo lodo_logit` 一起审计。第三行使用单独实现，按 Parquet 中原有的实体编号重新构造金标，逐类对账命中、误报和漏报，不调用主转换器或评分器。每个候选的核验轨迹保存在本地 `runs/traces/`，不随代码发布。即使所有位置都存在，关系本身仍可能判断错误。

## 数据、署名与使用边界

数据作者为 Timo Pierre Schrader、Matteo Finco、Stefan Grünewald、Felix Hildebrand 与 Annemarie Friedrich。参阅 [MuLMS 论文](https://aclanthology.org/2023.wiesp-1.11/)、[数据集](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS) 和 [语料许可 CC BY-SA 4.0](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS/blob/bc1c97d63b194e1102ff2e80f1b1bd7379148d6a/LICENSE_CORPUS)。本项目选取三类关系，保留原划分，将实体标注转为候选对并生成问答。包中提供转换器、独立编写的合成例句、汇总结果和按固定候选顺序记录的二值预测。预测文件不含论文原文、语料答案、实体编号或特征。公开原始论文、衍生语料或模型资产前请核对对应的署名和许可。底座及其自定义代码来自 [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)。

## AI 使用说明

Codex 协助检查数据、设计对照、编写训练和评测代码、排查环境并整理文档。早期按文本匹配的评测会把同一句里不同位置的同名实体合并。通过复算实体 ID、加入错位反例和独立回查原始跨度，改为按出现位置计分。训练监督来自公开标注。自造句只用于演示、软件测试和独立的换词诊断，未用于训练或主测试。
