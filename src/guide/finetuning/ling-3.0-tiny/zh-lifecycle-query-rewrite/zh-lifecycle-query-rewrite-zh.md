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

# Ling-3.0-tiny 中文多轮检索查询改写

用户先问「Python 3.9 什么时候发布」，随后追问「那它什么时候停止维护」。独立检索需要补回版本，并保留这轮问的生命周期事件。加载本 Recipe 的 LoRA 后，示例输出为「Python 3.9 停止维护的时间」。

## 数据与划分

语料包含 215 条中文生命周期事实，由四个项目的公开版本表转换。每条事实保留项目、版本、事件、日期精度、计划状态及来源。例如 .NET 7 的停止支持日期与最新补丁日期各自对应一条相关证据。数据快照日期为 2026 年 12 月 3 日。[Python 版本表](https://devguide.python.org/versions/) · [Node.js 发布计划](https://github.com/nodejs/Release/blob/main/schedule.json) · [PostgreSQL 版本政策](https://www.postgresql.org/support/versioning/) · [.NET 支持政策](https://dotnet.microsoft.com/en-us/platform/support/policy/dotnet-core)

| 划分 | 项目 | 条数 |
|---|---|---:|
| 训练 | Python、Node.js | 480 |
| 验证 | Python、Node.js，版本与训练集不重叠 | 60 |
| 正式测试 | PostgreSQL、.NET，整项目留出 | 120 |

三个划分中的对话由脚本按模板构造，包含实体指代、时间约束和两者叠加。训练目标是一条独立查询。模型输入由上下文和最后一个追问组成，监督损失只覆盖目标查询及结束符。测试项目的对话用于最终评测，四个项目的事实统一进入固定语料。

## 下载复现资产

[数据集](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-lifecycle-data.zip) · [LoRA 权重](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-lifecycle-adapter.zip) · [CPU 评测包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/ling-issue11-evaluation.zip)

直接解压评测包即可用 CPU 复算。重跑 GPU 推理或训练时，进入本 Notebook 所在目录，把数据包的「data/」、权重包的「adapter/」及评测包的「results/」放在该目录下。

## CPU 复算

复现包内的 `data/` 包含语料、样本和哈希清单，`results/` 包含原始预测、Top 10 文档 ID 和逐条分数。用 Python 3.10 及以上版本在解压后的根目录运行。

```bash
python evaluate.py score --split test --data-dir data \
  --predictions results/test/predictions.jsonl --output replay/cpu
```

也可从归一化的事实语料重新构造数据。复现时得到的五份 JSONL 和清单逐字节一致。

```bash
python prepare_data.py --from-corpus data/corpus.jsonl \
  --manifest data/manifest.json --output replay/data
```

## 离线检索演示

用 CPU 将 16 条公开场景和已保存的 LoRA 改写生成单个 HTML。解压评测包的 `data/` 到 Notebook 所在目录，运行后用浏览器打开生成的文件。

```bash
python demo_lifecycle.py --data-dir data --html lifecycle-demo.html
```

打开第一条可查看 PostgreSQL 10 文档及官方停止支持日期 `2022-11-10`。第二条展示 `.NET 8` 和 `.NET 9` 指代无法确认的情况，页面保留模型原改写并提示补充版本。各条目列出候选文档的事件、日期精度、计划状态和官方链接。

用 `--case-id source-pg-hubs10` 可查看单条 JSON 输出。已有实时推理结果时，可用 `--dialogue` 和 `--query` 将原始对话和改写接入同一检索链路。

## GPU 推理和训练

实测使用单张 NVIDIA A40、Python 3.10.20 和 CUDA 11.8。训练约 80 分钟，PyTorch 报告的峰值已分配显存约 7.13 GiB。以下命令固定实测运行时。FLA 0.5.0 会提示当前 Triton 3.2.0 低于推荐值，训练和评测使用这一版本组合。底座是 ModelScope 的 BF16 快照，revision 为 `0a9ee734a409577fa0cff0ff48b48df008e7d8d4`。[官方底座](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.6.0'
python -m pip install -r requirements.txt
python -m pip install --no-deps 'fla-core==0.5.0'
python download_model.py --output models/Ling-3.0-tiny
export CUDA_VISIBLE_DEVICES="${RECIPE_GPU:?请先指定一张允许使用的 GPU}"
```

`adapter/` 包含验证集选定的 LoRA，权重 SHA-256 为 `4cf3b8460162bdd54cd824d740ec93303f16fa5414d9d3834fad1dac235681f6`。推理和 GPU 复评可直接加载它。

```bash
python evaluate.py rewrite --model models/Ling-3.0-tiny \
  --adapter adapter --dialogue example.json

python evaluate.py predict --split test --model models/Ling-3.0-tiny \
  --data-dir data --selection results/selection.json --adapter adapter \
  --output replay/gpu-test
```

要重训，从同一 BF16 快照加载 NF4 双重量化，注意力投影使用 rank 8、alpha 16 的 LoRA。完整配置见 `train.json`。

```bash
python train_qlora.py --config train.json --model models/Ling-3.0-tiny \
  --data-dir data --run-dir runs/train

python evaluate.py predict --split dev --model models/Ling-3.0-tiny \
  --data-dir data --train-run runs/train --output replay/dev
```

## 固定 BM25 对照

各组使用同一语料和 BM25（`k1=1.2`，`b=0.75`）。分词保留版本号，中文使用单字和相邻双字。基座与 LoRA 共用同一底座、NF4 量化、系统提示和贪心解码。同 token 长度的输入组成无填充批次。按验证集 nDCG@10 在第 40、120、240 步中选择检查点，平分时选较早一步。正式测试前锁定所选权重及其哈希。

验证集基座为 0.6613。候选检查点为 step-0040 0.8192, step-0120 0.8359, final 0.8359，选定 step-0120。

| 范围 | 原追问 | 基座改写 | 完整历史拼接 | 仅用户历史拼接 | QLoRA 改写 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 总体 (120) | 0.0661 | 0.4680 | 0.7578 | 0.8165 | 0.8825 |
| PostgreSQL (60) | 0.0000 | 0.4906 | 0.7932 | 0.8715 | 0.8786 |
| .NET (60) | 0.1321 | 0.4454 | 0.7225 | 0.7615 | 0.8863 |
| 实体指代 (40) | 0.0740 | 0.4113 | 0.6302 | 0.7447 | 0.8192 |
| 时间约束 (40) | 0.0809 | 0.4546 | 0.7631 | 0.7891 | 0.8282 |
| 实体与时间 (40) | 0.0433 | 0.5381 | 0.8802 | 0.9158 | 1.0000 |

用户历史拼接将所有用户发言与当前追问连接起来。QLoRA 比这一无模型基线总体高 0.0660，在 PostgreSQL 上高 0.0071，在 .NET 上高 0.1248。正式集有 104/120 条末轮追问与训练集逐字匹配，完整对话历史均无重复。复算时用仓库的评测脚本，在 CPU 命令中添加 `--history-baselines`。

正式测试中，QLoRA 相对基座的平均 nDCG@10 变化为 +0.4145。逐条比较有 72 条提升、45 条持平、3 条下降。

- **最大收益**（test-postgresql-time-019，0.0000 → 1.0000）。第一轮「我在整理 PostgreSQL 2030 年 的版本年表。」，追问「这个范围内哪些版本有预计停止维护的记录？」。基座生成「请提供具体的软件名称、版本号、时间范围和所问的生命周期事件，以便我为你生成可检索的查询。」，LoRA 生成「PostgreSQL 2030 年 预计停止维护的版本」。一条相关证据为「PostgreSQL 18 预计停止维护，计划时间 2030-11-14（2030 年 11 月）。 官方支持结束，停止接收常规维护更新。」，LoRA 检索首条为「PostgreSQL 18 预计停止维护，计划时间 2030-11-14（2030 年 11 月）。 官方支持结束，停止接收常规维护更新。」。
- **最大退步**（test-postgresql-entity-007，1.0000 → 0.0000）。第一轮「我正在核对 PostgreSQL 11 的版本公告。旁边还有 PostgreSQL 15，但它是另一张表。」，追问「这个版本官方什么时候停止支持？」。基座生成「PostgreSQL 11 的官方支持在 2023 年 1 月 31 日结束。」，LoRA 生成「PostgreSQL 11 停止维护的时间」。一条相关证据为「PostgreSQL 11 停止维护，日期 2023-11-09（2023 年 11 月）。 官方支持结束，停止接收常规维护更新。」，LoRA 检索首条为「PostgreSQL 15 预计停止维护，计划时间 2027-11-11（2027 年 11 月）。 官方支持结束，停止接收常规维护更新。」。

这个评测衡量两个留出项目上的迁移。对话使用模板，样本之间可能共享版本事实，分数适用于这一语料和任务设置。

## 对话历史基线与补充诊断

全历史拼接把此前用户、助手消息与追问直接交给 BM25。用户历史拼接只拼接此前用户消息与追问。这两组无需模型。补充诊断在正式评测后逐条编写，覆盖版本纠正、时间变更及近邻事件，每个留出项目 12 条。所有分数使用同一份固定语料，并沿用在开发集锁定的第 120 步权重和解码设置。

| 集合 | 原追问 | 全历史拼接 | 用户历史拼接 | 基座改写 | QLoRA 改写 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 正式测试（120） | 0.0661 | 0.7578 | 0.8165 | 0.4680 | 0.8825 |
| 补充诊断（24） | 0.1383 | 0.3792 | 0.4830 | 0.3244 | 0.4925 |
| 诊断中的实体切换和指代（8） | 0.2500 | 0.2755 | 0.4618 | 0.5237 | 0.2500 |
| 诊断中的事件辨别（8） | 0.1272 | 0.5327 | 0.6577 | 0.2827 | 0.6250 |
| 诊断中的时间调整（8） | 0.0376 | 0.3293 | 0.3293 | 0.1666 | 0.6024 |

在 120 条正式测试中，QLoRA 相对用户历史拼接提升 0.0660，逐条有 20 条提升、92 条持平、8 条下降。在补充诊断中，QLoRA 的时间调整得分为 0.6024，实体切换和指代为 0.2500。纠正旧版本和指定前者等输入仍容易出现实体错误。

例如 pg01 的末轮为「工单填错版本，是 PostgreSQL 14。帮我查它官方支持结束的那天。」，LoRA 生成「PostgreSQL 14 停止维护的时间」。

诊断用例文件的 SHA-256 为 `63eb4a93bf36f19147c8a7f6693cb86d031b59a78f77e7ea19527360d8641324`。使用当前 Recipe 目录中的 `evaluate.py`，将下载包的 `data/` 和 `results/` 放在此目录后，可以在 CPU 上分别复算两张结果。

```bash
python evaluate.py score --split test --data-dir data \
  --predictions results/test/predictions.jsonl --history-baselines

python evaluate.py score --split test --data-dir data \
  --diagnostic-cases diagnostic-cases.jsonl \
  --predictions diagnostic-predictions.jsonl --history-baselines
```

在 GPU 上重跑诊断时，给上面的 `predict --split test` 命令加上 `--diagnostic-cases diagnostic-cases.jsonl`，并指定新的输出目录。

## 多版本序次指代

新增 16 组对话，每组共用历史与生命周期事件，末轮分别指向两个位置。另有 16 条含显式改口、跨项目引用或相似用词的对照。48 条在生成前冻结，标注指向固定语料中的官方版本条目。基座和第 120 步 LoRA 在同一张 A40 上按原设定生成，沿用正式测试的 BM25。

可选的 `--version-order` 根据最近一轮用户列出的同项目版本定位明确的序次引用。只有 LoRA 输出单独提到了列表里的另一个版本时，才替换对应的版本文字。该步骤只处理两个或三个版本的明确顺序，并保留查询中的事件和时间信息。

| nDCG@10 | 基座改写 | 用户历史拼接 | QLoRA 改写 | QLoRA 加序次纠正 |
| --- | ---: | ---: | ---: | ---: |
| 位置配对 32 条 | 0.5340 | 0.4956 | 0.5617 | 0.6871 |
| 误触发对照 16 条 | 0.5730 | 0.4700 | 0.6332 | 0.6332 |
| 正式测试 120 条 | 0.4680 | 0.8165 | 0.8825 | 0.8825 |

位置配对中，目标版本识别从 25/32 增至 32/32，两条追问都正确的对话从 9/16 增至 16/16。按对话分组重采样，nDCG@10 增益为 0.1254，95% 区间为 [0.0317, 0.2277]。16 条误触发对照和正式 120 条的逐条查询均一致。这是定向编写的小样本，对更长对话与自然用户流量的表现仍需验证。7 条版本得到纠正，其中 2 条的目标文档仍未进入前 10，说明检索排名也限制最终效果。

对话 `ord-pg-c-1` 先列出 PostgreSQL 9.6 和 PostgreSQL 13，上一轮讨论 13。用户要求「请填第一行的首次发布日期」。序次纠正把查询中的 PostgreSQL 13 改成 PostgreSQL 9.6，相关文档由前 10 名之外升至第 1。

```bash
python evaluate_version_order.py --output version-order-results

python evaluate.py rewrite --model models/Ling-3.0-tiny \
  --adapter adapter --dialogue version-order-example.json --version-order
```

第一条命令使用本目录的预生成输出与正式评测包的 `data/`、`results/`，可直接在 CPU 上复算。第二条命令使用 GPU 对示例执行改写。

## 公开工单场景与版本排序

新评测包含 16 个可追溯的公开工单或问答场景，PostgreSQL 和 .NET 各 8 条，其中 9 条保留至少四条历史消息。将公开场景重构为中文对话后，使用固定语料中的官方版本条目标注，每条的场景链接和答案来源随数据提供。样例和排序逻辑在推理前冻结。公开场景覆盖支持时间、版本首发，以及上游维护与云服务延保的区分。

`retrieve_version.py` 在序次纠正后的查询得到唯一的用户版本证据时，将同一项目同一版本的文档排在前面。所有文档仍用固定语料的 BM25 评分，优先结果内部保留 BM25 顺序。面对多版本比较或缺少明确版本证据的查询，直接使用原排序。该方法作为应用层选项，正式三组比较沿用全语料 BM25。

| nDCG@10 | 基座改写 | 用户历史拼接 | QLoRA 加序次纠正 | 再加版本排序 |
| --- | ---: | ---: | ---: | ---: |
| 正式测试 (120) | 0.4680 | 0.8165 | 0.8825 | 0.9069 |
| 序次诊断 (48) | 0.5470 | 0.4871 | 0.6691 | 0.7185 |
| 公开工单场景 (16) | 0.3021 | 0.3969 | 0.3258 | 0.7098 |

正式集有 4 条排名提升，序次诊断有 3 条排名提升，两组均无下降。PostgreSQL 10 和 .NET 6 的停止维护文档均由前 10 之外升至第一。公开工单场景相对原排序有 7 条提高、0 条下降。对话内容是按公开素材重构的小规模评测，原帖和官方来源可单独核验。

```bash
python evaluate_grounded_retrieval.py --cases public-scenarios.jsonl \
  --protocol public-scenarios-protocol.json --predictions public-scenarios-predictions.jsonl

python evaluate_grounded_retrieval.py --predictions results/test/predictions.jsonl

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python predict_public_scenarios.py --model models/Ling-3.0-tiny --adapter adapter \
  --selection results/selection.json --output public-scenarios-rerun
```

前两条命令可在 CPU 上运行，使用公开评测包的 `data/` 与 `results/`。第三条在已选定的 CUDA 设备上以单条批量复跑公开场景。A40 上单条 461 输入 token 的 NF4 推理短测中，nvidia-smi 采样的进程峰值为 11,160 MiB，约 10.9 GiB。PyTorch 已分配峰值为 7,298 MiB，包含缓存的保留峰值为 10,836 MiB。以上采用 11 GiB PyTorch 分配器上限和可扩展内存段。

## 公开讨论的长上下文评测

从 10 个互不重复的公开讨论中选择 PostgreSQL 和 .NET 各 5 个场景。每个场景保留 6–12 条真实先前消息的顺序和来源锚点，以中文逐条简述。真实追问占 1 条，分数仅衡量对应的正式发布日期证据。其余 9 条是在真实讨论上设计的检索问题。两个类别均在推理前冻结。这批讨论与前述 16 个工单场景分别取自不同原帖。

同一问题分别使用完整历史和末两条历史，沿用公开 LoRA、固定 215 条语料及 BM25。完整历史的实际模型输入为 235–405 token，20 个窗口都在 512 token 预算内。表格为 nDCG@10。

| 输入 | 原追问 | 用户历史拼接 | 所有历史拼接 | 基座改写 | QLoRA 改写 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整上下文 | 0.0764 | 0.2276 | 0.2746 | 0.4951 | 0.2649 |
| 末两条历史 | – | – | – | 0.1262 | 0.1500 |

完整历史下，QLoRA 对基座的配对平均差为 -0.2303，逐条结果为 2 条提高、3 条持平、5 条下降。QLoRA 的完整历史与末两条之差为 +0.1149。单条真实追问中基座和 LoRA 分别为 1.0000 和 0.3155。9 条编辑追问的均值分别为 0.4390 和 0.2593。

样例「这些仓库的软件包上线时间不一致，最初讨论的运行时本身哪天正式发布的？只查微软 GA 日期。」的目标为 `net-8-release`。完整上下文排名为 1，只给最近两条时为 –。横线表示未进入前 10。[讨论来源](https://github.com/dotnet/core/issues/8904#issuecomment-1863357040)

样例「准备迁入的那个分支，上游支持计划到哪一天？」的目标为 `postgresql-17-eol`。完整上下文排名为 –，只给最近两条时为 3。横线表示未进入前 10。[讨论来源](https://github.com/lareferencia/lareferencia-platform/issues/101#issuecomment-6523580747)

从 CPU 评测包解压 `data/` 后，和本 Notebook 的脚本放在同一目录。第二条命令复算随附的真实模型输出，同时导出逐条排名。

    python evaluate_long_threads.py prepare --data-dir data --output long-input
    python evaluate_long_threads.py score --data-dir data \
      --predictions long-threads-predictions.jsonl --output long-replay

如需重新生成，用第一条命令输出的输入清单运行以下命令。实测按每批两个讨论拆分推理窗口，每次重载同一个基座和 LoRA，CUDA 的 PyTorch 分配上限为 11 GiB。分批推理可以按输入 ID 组织，预测合并后再复算。

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python predict_public_scenarios.py --model models/Ling-3.0-tiny --adapter adapter \
      --selection results/selection.json --data-dir data \
      --cases long-input/gpu-cases.jsonl --protocol long-input/gpu-protocol.json \
      --allocator-gib 11 --output long-gpu

### 可选的长上下文排序

长对话中，单条改写即使写对版本，固定 BM25 也可能错过对应文档。应用可以保留已有的版本规则，并且在基座和 LoRA 都指向同一版本、对话也有该版本证据时，将同版本官方条目放到前面。其余长对话使用基座改写检索。输出日期只取自官方候选文档。例如 Netdisco 讨论中，两种改写都指向 PostgreSQL 10。新排序将其停止维护文档升至第一，从官方记录读取 2022-11-10。[Netdisco 讨论](https://github.com/netdisco/netdisco/issues/1728#issuecomment-6515181835) · [PostgreSQL 版本政策](https://www.postgresql.org/support/versioning/)

评测脚本另报应用排序的 nDCG@10，为 0.7631。这套规则根据这 10 条诊断样例发现的问题制定，分数用于验证修补效果。此前 16 条较短的工单场景逐条保持既有排序。核对单个对话可运行 `retrieve_long_context.py`，并提供基座及 LoRA 改写和原对话。

真实追问只有一条。整体均值还受编辑追问的选择影响。

## 来源独立的成对问法复测

先冻结 6 个新的公开讨论，PostgreSQL 和 .NET 各 3 个，每个由 8–12 条真实历史消息组成。每个主题编写两个等价的中文追问，保持目标版本、生命周期事件和范围条件一致。评测按 6 个主题对汇总。这六个原帖没有出现在前述公开工单或长讨论诊断中。每条历史消息都有原帖锚点。

沿用已发布的长上下文排序、同一适配器、固定语料和 BM25。排序实现及依赖的摘要在推理前锁定。在每对两种问法中先取较低的 nDCG@10，再对各主题平均，以衡量同一需求换种问法时的稳定性。12 个输入为 332–446 token。

| 方法 | 每对较低 nDCG@10 的均值 | 逐问平均 nDCG@10 | 两问均命中 Top 10 |
| --- | ---: | ---: | ---: |
| 原追问 | 0.0718 | 0.0718 | 1/6 |
| 全部历史拼接 | 0.0000 | 0.0526 | 0/6 |
| 基座改写 | 0.0000 | 0.3048 | 0/6 |
| QLoRA 改写 | 0.0718 | 0.1455 | 1/6 |
| 已发布长上下文排序 | 0.3927 | 0.6130 | 3/6 |

相对完整历史基座，应用排序在每对较低得分上提高 3 对、持平 3 对、下降 0 对，平均差值为 +0.3927。

目标文档 `postgresql-14-eol` 在基座两种问法中排为第 –、9 位，应用排序后为第 1、1 位。横线表示前十之外。[讨论原帖](https://github.com/docker-library/postgres/issues/1100)

CPU 可以直接复算随附的基座和 LoRA 预测。准备命令生成与 `predict_public_scenarios.py` 兼容的输入和协议。基准另附排名输出格式，两种问法各自保存文档 ID 和分数。

    python evaluate_paraphrase_pairs.py prepare --data-dir data --output pair-input
    python evaluate_paraphrase_pairs.py score --data-dir data \
      --predictions paraphrase-pairs-predictions.jsonl --output pair-replay

这是 6 个真实讨论的中文编辑问法复测。它用于检验先前提出的排序能否迁移到新来源。样本规模和自然追问覆盖限制了结论范围。

## AI 使用说明

使用 Codex 协助细化实验设计、编写数据和训练评测脚本、构建 Recipe，并排查训练日志写入与批量解码问题。对话样本由代码从公开生命周期事实构造。验证和测试按预先划分的样本与固定相关性标签计算，表格由执行结果生成。 Codex 协助编写序次指代对照并实现纠正逻辑，真实推理和固定评测脚本生成指标。 Codex 协助将公开工单和问答重构为中文场景，并实现版本排序与复算。原始来源和标签依据随样本发布。 Codex 协助实现离线证据演示，并核对正例、歧义例及评测复算。 Codex 协助逐条简述公开讨论、设计检索探针和编写复算脚本。原消息锚点、目标出处及真实追问类型随数据发布。 Codex 协助简述独立原帖并编写等价问法，完整保留原帖锚点、评测标签及冻结协议。

## 跨项目长对话复测

从训练和正式测试均未使用的 Go 与 Kubernetes 各选 6 段公开讨论。每段对同一生命周期事件追问两个版本，各写两种中文问法。Codex 按原帖逐轮摘要并编辑中文追问，逐条保留来源。Go 停维日按官方支持策略和后续发布日期计算，Kubernetes 停维日采用上游支持表。全部 48 问均沿用锁定推理设置，各方法在同一份含 265 条记录的补充语料上使用 BM25。候选仅用 Python 和 Node.js 训练，从参评权重热启动 32 步。

| 方法 | 逐问平均 nDCG@10 | 每段最低 nDCG@10 的均值 |
| --- | ---: | ---: |
| 拼接用户历史 | 0.3270 | 0.1592 |
| 基座改写 | 0.3940 | 0.0526 |
| 参评 LoRA | 0.1747 | 0.0000 |
| 继续微调 32 步 | 0.3389 | 0.0833 |

候选未达到预设采用条件。正式评测使用开发集选定的 v1 权重。

预登记的应用对照将基座改写和用户历史两路 BM25 的前十按倒数排名等权融合。逐问均值为 0.4847，每段最低分均值为 0.1784。两种问法都命中前十的版本意图有 13/24 个，基座单路为 8/24。

[数据和来源](review-transfer/transfer-cases.jsonl) · [逐问输出](review-transfer/predictions.jsonl) · [采用门槛与结果](review-transfer/decision.json)

    PYTHONPATH=. python review-transfer/score_transfer.py --study review-transfer --predictions review-transfer/predictions.jsonl --output replay/transfer
