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

## 两条工单评论，应该查哪些版本？

同一工单里，一个人说升级后正常，另一个人说新版依旧闪退。直接取最后一个版本，遇到先报错后建议升级的情况就可能查错。我们把每条评论中有明确故障报告的版本分别写进检索式。两条都有报告就查两次，都缺少证据就请用户补充复现信息。

[下载离线复核包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-dialogue-20261214/ling-issue11-dialogue-20261214.zip)，解压后双击 **工单复核.html**，可以切换对照、标注依据，逐单查看原文、来源和错选。以下命令在解压目录执行，使用 Python 3.10+ 标准库。第一条重算全部 17 组结果，后两条各看一次纠正与误判。

    python -B -S verify_recipe.py
    python -B -S dialogue_query.py --id d149
    python -B -S dialogue_query.py --id d011

[工单 d149](https://github.com/Moriafly/SaltPlayerSource/issues/1178) 的标注为 **1.4.20**，微调输出 1.4.20，双问基座输出 1.4.20、1.7.0，规则与字符 SVM 组合输出 先澄清。[工单 d011](https://github.com/lkyero/GitHubDesktop_zh/issues/43) 中，微调输出 2.9.12，正确处理为 先澄清。另外用 `d131` 看两条都报错，用 `d017` 看需要澄清的情况。程序只构造检索链接。

### 一单里两条评论都要判对

测试集含 221 个此前未用于开发的工单，来自 206 个新仓库。两个版本的选择集合与标注完全相同才得分。若需要选一版，选两版、选错版或要求澄清都计错。所有行用同一批输入。后三列重算或切片，不能相加。

| 独立运行的方法 | 全部 221 | 盲评多数票 221 | 相邻 81 | 仅一版报错 82 |
| --- | ---: | ---: | ---: | ---: |
| 故障词与否定规则 | 151 | 152 | 54 | 51 |
| 字符 SVM | 144 | 148 | 56 | 45 |
| 规则与字符 SVM 组合 | 163 | 164 | 58 | 55 |
| 原生 Ling 只看单条 | 63 | 64 | 27 | 17 |
| 原生 Ling 引用目标并读上下文 | 92 | 95 | 40 | 32 |
| 原生 Ling 双问 | 77 | 79 | 33 | 21 |
| 只校准原生输出分数 | 136 | 138 | 60 | 38 |
| **微调 Ling 输出层** | **174** | **174** | **66** | **58** |

对原生 Ling 双问，微调独对 102 单，对照独对 5 单，净差 +43.89 个百分点，95% 区间为 +36.61 到 +50.92。对规则与字符 SVM 组合，微调独对 26 单，对照独对 15 单，净差 +4.98 个百分点，95% 区间为 −0.48 到 +10.8。按仓库整组有放回重采样 5,000 次。区间跨零时无法确认稳定优势。额外的对照见 `replay/summary.json` 中的 `dialogue`。

微调在仅第一条报错时命中 25/39，仅第二条报错 33/43，两条都报错 32/39，两条均缺乏明确报告 84/100。微调 Ling 输出层提议的检索中，132 个版本符合标注，30 个多选，另有 28 个漏选。规则与字符 SVM 组合提议的检索中，124 个版本符合标注，29 个多选，另有 36 个漏选。若按各方法自身的最低绝对分差把 22 单交给人读，余下 199 单中微调为 164 对、35 错，双问基座为 71 对、128 错，规则与字符 SVM 组合为 153 对、46 错。人工部分不计成功，未测实际人工耗时。

**单选任务另算。** 如果事先知道恰有一条报错，取分数较大的版本，微调命中 75/82，同提示原生 Ling 为 62/82，上一轮的原生故障与恢复双问为 62/82。其中明确一故障一恢复的 24 单，微调强制单选命中 23 单。旧 63 条原样复跑，原生 Ling 为 62/63，基于原 195 条重新训练的单选输出层为 62/63，旧 LoRA 方案为 60/63。这次复跑已知旧结果，不能作为新盲测。

**旧数据中的批次变化。** 将旧 63 条与新 221 条一起推理时，e027 的原生分差由原记录的 +0.058 变为 −0.180，判定翻转。另按原始 195 加 63 的输入顺序重放，得到原生 61/63，单选输出层 62/63。两次使用相同的单选权重。小样本的一条差异不足以证明稳定提升。可用下方单选命令把输入换成 `dialogue/original-order.jsonl`，输出到单独目录。用 `python -B -S order_check.py` 核对已发布的记录。

**仍会漏查。** 双问基座比微调少漏了 16 个报告，但多选了 142 个版本。仅第一条故障时，规则与 SVM 命中 27/39，优于微调。两条都报错时，双问基座命中 35/39，也高于微调。优先保证不漏报的场景要另行选择阈值。

### 如何核查抽样、标注和真实检索

从中文版本讨论中取同一 Issue 的两条公开评论，按时间保留原有先后，去引文、格式、账号和链接。每条只含一个可识别的点分版本号。版本可以表示运行环境，不要求组件相同。两条可能来自不同作者，81 组原帖相邻。保留明确故障、仍可复现和附和同一问题的版本。建议、单纯提问、环境说明及已恢复不入选。样本偏向短版本讨论，不能代表任意客服对话或真实故障发生率。

训练有 230 个工单、183 个仓库。新外测从另一批检索结果中排除训练仓库和前两轮标注仓库。先固定初始 AI 标注，另由三位隔离的同系列 AI 评审仅阅读两段原文，逐条投票。213 单三票完全一致，多数票与初始标注整单一致 215/221，逐条一致 436/442。保留全部分歧。这是对标签敏感性的检查，尚无独立人工金标，也无法排除预训练见过公开材料。

按样本编号的 SHA-256 排序取前 60 单，两版各执行一次 GitHub 检索。用报告故障的版本查，前五条找回来源工单 39/47 次，用其余版本查也能找回 58/73 次。同一工单可同时包含两个版本。因此能找回原帖只能验证检索链路，不代表选版正确或已定位根因。快照保留在 `dialogue/search.jsonl`，实时索引可能变化。

发布前通过 GitHub API 逐条重取 442 条公开评论，核对原文清洗结果、来源和时间，并保存原始正文的 SHA-256。离线校验检查摘要清单。自愿联网抽查一单可运行 `python -B -S dialogue_source.py --id d149`。公开帖的删除或修改、评论位置变化及 API 限流均可能导致实时复查失败。

### 怎样从未经适配的 Ling 复训

把版本号替换成同一占位符。针对每条评论先问原文是否报错，再给出两段上下文并引用目标评论，第二问反转 A/B 的意义。基座取同向分差的均值。校准只学两个缩放系数和偏置。微调另外学习两组 1,536 维输出投影，等价于对每问的 A/B 输出行作秩一修正，共 3,075 个参数。主干使用 NF4 和 BF16，未叠加旧 LoRA，也没有版本高低、关键词规则、仓库和人工标签输入。两种提示在同一训练集按仓库做五折，按序号指代评论为 176/230，改为引用原文为 188/230，据此用后者全量重训。选择和正则化细节见 `dialogue/protocol.txt`。

沿用下文 GPU 依赖，指定一张支持 BF16 的可用 GPU，基座放在 `models/Ling-3.0-tiny`。三条命令依次训练、对纯文本输入推理、处理任意新评论。实时模式读取随包发布的输出层。外测在一张 A40 上用时 285.83 秒，含加载，PyTorch 峰值预留 10834 MiB。不同 GPU 与批次可能有舍入差异。

    python fit_dialogue.py --model models/Ling-3.0-tiny --inputs dialogue/train-inputs.jsonl --labels dialogue/train-labels.jsonl --output fitted
    python fit_dialogue.py --model models/Ling-3.0-tiny --inputs dialogue/inputs.jsonl --weights fitted/dialogue-head.json --output predicted
    python dialogue_query.py --model models/Ling-3.0-tiny --repo example/app --turns "1.2.0 打不开" "升级到 1.2.1 正常了"

复算历史单选对照时，将以下模型路径指向同一个基座。两轮外测仅传输入和已固定输出层。将本次生成的分数按 id 与 `dialogue/` 下相应记录对照。CPU 总校验始终读取发布快照。

    python contrast_transfer.py --model models/Ling-3.0-tiny --inputs focus/inputs.jsonl --labels focus/labels.jsonl --output historical
    python contrast_transfer.py --model models/Ling-3.0-tiny --inputs dialogue/both.jsonl --weights historical/contrast-head.json --output historical

## 历史实验 · 已知一版故障一版恢复时的选版

[内核编译工单](https://github.com/hangc0276/Linux-Kernel-Learning/issues/1)在 2.6.24 遇到错误，2.6.26 没有该问题。按词与版本之间的距离匹配会选 2.6.26。模型选中 2.6.24，并生成 `repo:hangc0276/Linux-Kernel-Learning is:issue "2.6.24"`。另一个例子里，Kotlin 升级后恢复，模型却选了恢复后的版本。第三例中所有主要方法都错。点击检索前请核对原文。程序本身不发起搜索。

    python -B ticket_query.py --id e044
    python -B ticket_query.py --id e039
    python -B ticket_query.py --id e033
    python -B ticket_check.py

命令在复核包或配套目录内用 Python 3.10+ 标准库重算。前三条显示候选、对照、来源和标注。末条打印各方法在外部集的表现。判对只要求定位工单中被报告故障的版本号。未评估搜索结果、归因、修复效果或发布日期。输入应当是同一组件的两个版本，一版出现故障，另一版正常或已修复。若两个都失败、版本涉及不同软件，或信息不足，请先澄清。

| 同批真实工单上的版本命中数 | 开发集按仓库五折 | 独立仓库复测 |
| --- | ---: | ---: |
| 总选版本号较高者 | 161/195 | 46/63 |
| 故障词与恢复词就近匹配 | 178/195 | 57/63 |
| 字符分类器，同一批训练数据 | 152/195 | 48/63 |
| Ling 基座，相同两问 | 182/195 | 61/63 |
| 第 120 步 LoRA，相同两问 | 182/195 | 60/63 |
| LoRA 加新输出权重，不用版本顺序项 | 183/195 | 61/63 |
| **LoRA 加新输出权重，含版本顺序项，预定主方案** | **184/195** | **60/63** |

**相同提示下，原生 Ling 在外测比主方案多答对一条。** 双片段的 11 例中，始终选首次提及的版本、就近规则、基座和主方案都全部命中。主方案相对就近规则多出的三条来自首帖（47 对 44）。现有证据支持在这个样本上提升版本定位，不能把差异归因于微调本身，也不能推断跨轮问答领先。

外部集共 60 个训练外仓库。其中 50 条是首帖、2 条是评论、8 条是标题配回复、3 条是两条评论。只有后两类包含两个片段。命中较旧故障版本 16/17，较新版本 44/46。相对就近规则，主方案多答对 5 条、少答对 2 条、持平 56 条。按仓库重采样 3,000 次，净增条数的 95% 区间为 −2 至 8。看到了样本内优势，尚不足以确认稳定领先。新输出权重与双问 LoRA 总数相同，互有一胜。移除顺序项的 61 条属于消融，不据此改选主方案。

另将版本顺序、词距和字符得分在开发集折外预测上拟合成无 Ling 组合，外部命中 57/63。加双问 LoRA 得分或加新模型得分均命中 62/63。新模型组合相对原组合净增 5 条，未损失原有命中。该数字只描述组合。它与前面 19 个日期追问的自动回答率分开统计。

### 失败的第一轮与第二轮怎么复现

第一轮使用 130 条合成对照，冻结基座，只学习 A/B 两个输出行的秩一增量。在 195 条公开工单上，原生单问 174 条，更新后 172 条，就近规则 178 条。此后把这 195 条转为开发数据，按 168 个仓库做五折验证，并在全部开发样本上训练一份用于外测的参数。五折数字有事后设计因素。另取 63 条，按仓库和版本替换后的文本排重，预测前固定输入、标注与权重。首轮复算曾因合并记录时传入两个 id 报错，已保留原清单 `focus/before-replay.json`，`focus/freeze.json` 只更新了这一处修正后的复算脚本摘要。

第二轮沿用第 120 步 LoRA，分别问故障版和恢复版。将版本数字替换为 A、B，再交换代号，每条工单共四次前向计算。两问各取最后一个非填充位置的隐藏状态差，恢复版一问反向记分。用二元交叉熵拟合两组秩一输出增量与一个版本顺序系数，共 3,073 个参数。没有更新主干或原 LoRA，主方案不读规则得分。只加顺序系数的对照 `v1_bias` 在外测中命中 60/63。用开发集折外输出训练组合，外部标签不进入训练。

[开发来源](focus/labels.jsonl) · [外测输入](tickets/inputs.jsonl) · [外测标注及链接](tickets/labels.jsonl) · [协议](tickets/protocol.txt) · [权重](tickets/ticket-head.json) · [逐条输出](tickets/external.jsonl) · [基座对照](tickets/untuned.jsonl)。Codex 协助检索中文公开讨论、筛选短摘、标注和写复算代码。摘录经过链接、标记和空白清理，有些评论来自不同用户，可能省略中间轮次。标注来自单个 AI，未经第二位人工标注者验证。定向检索可能偏向易识别的反馈，不能据此推算生产流量或排除预训练重叠。

沿用下文的 GPU 环境，选定单张支持 BF16 的 CUDA 设备并按 UUID 设置 CUDA_VISIBLE_DEVICES。将基座放入 `models/Ling-3.0-tiny`，[原 LoRA](https://github.com/cai-56/ling-cookbook/releases/tag/ling-issue11-zh-lifecycle-v1) 解压到 `adapter/`。以下命令分别做五折与全量训练、无标签外测、同提示基座对照和单条在线计算。实测为 A40 上 NF4 主干、BF16 计算，开发集抽取特征约 196 秒，外测约 77 秒，均不含加载。新输出写入独立目录，复核包仍重放原始记录。复跑结果可按 id 与 `tickets/` 中同名文件比较，设备和批次可能影响浮点值。

    python fit_tickets.py --inputs focus/inputs.jsonl --labels focus/labels.jsonl --model models/Ling-3.0-tiny --adapter adapter --output refit
    python fit_tickets.py --inputs tickets/inputs.jsonl --weights refit/ticket-head.json --model models/Ling-3.0-tiny --adapter adapter --output retest
    python untuned_tickets.py --inputs focus/inputs.jsonl tickets/inputs.jsonl --model models/Ling-3.0-tiny --output raw-control
    python ticket_query.py --model models/Ling-3.0-tiny --adapter adapter --repo demo/editor --text "之前 3.6.2 打不开共享目录，刚才装了 3.7.1 可以正常进了"

首轮可在工作副本中按以下顺序重跑。CPU 组合重拟合使用 `python ticket_check.py --fit-fusion`，它读取当前目录下 `tickets/cross.jsonl` 并重写组合系数和字符得分。请在副本中实验，保留原始复核包。

    python focus_data.py
    python tune_focus.py --fit --inputs focus/train.jsonl --model models/Ling-3.0-tiny --adapter adapter --output synthetic
    python tune_focus.py --inputs focus/inputs.jsonl --weights synthetic --model models/Ling-3.0-tiny --adapter adapter --output synthetic-test

## 从一次查错版本开始

用户先提到 NumPy 1.23，随后指出锁文件里写的是 1.25。追问「锁文件里那个版本第一次出正式版是哪天？」时，微调模型却选了 1.23。下面先重放这次失败，再由用户确认目标。后一条命令返回 1.25 的快照日期和出处。人工确认不计入模型命中。

    python lifecycle_answer.py --id j1-6
    python lifecycle_answer.py --id j1-6 --confirm "NumPy 1.25" --event release

如果版本只见于助手消息，工具会另列未核实候选。以 `j3-6` 为例，先核对商家后台的版本，再查停维日期。新增的交互检查在后文需人工确认的 23 个追问里发现，20 个目标可由用户消息给出候选，3 个需借助助手上下文。该检查用答案核对选项是否包含目标，不能推断用户会选对。

    python lifecycle_answer.py --id j3-6
    python lifecycle_answer.py --id j3-6 --confirm "Next.js 13" --event eol

**一次复核全部主表。** 在本目录用 Python 3.10+ 执行下一条命令。只下载校验过 SHA-256 的旧评测包，仅读取四份数据，运行当前目录的脚本。已有离线整合包时去掉 `--fetch`，只有旧 ZIP 时改用 `--archive 路径/ling-issue11-evaluation.zip`。无需模型、GPU 或第三方库。

    python verify_recipe.py --fetch

[下载整合复核包](https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-dialogue-20261214/ling-issue11-dialogue-20261214.zip)，解压后直接运行 `python -B verify_recipe.py`。可校验 140 个文件及 17 组结果，包含历史基线、诊断、迁移和自动回答检查。失败时返回非零退出码。逐题记录与汇总在 `replay/`。面板有交集，请分组阅读。CPU 重排使用保存的生成结果，GPU 重新生成另见下文。

## 什么时候能少问用户一次？

**新工单。** 先看 [StarRocks 2.2 的追问](https://github.com/StarRocks/starrocks/issues/4095#issuecomment-1090098894)。提问时还查不到，事后可以核对 [2.2.0 的 GitHub 发布日](https://github.com/StarRocks/starrocks/releases/tag/2.2.0)。下面第三条示例只有预发布等记录，工具不给出正式日期。

    python release_window.py --id field-03 --as-of asked
    python release_window.py --id field-03
    python release_window.py --id field-09

在另一批 19 个仓库中，每个仓库保留一个中文追问、当前标题及一段更早的对话。13 个目标由提问或明确回复确定，6 个在索引中没有对应的正式标签。每个仓库最多取提问前 6 条、之后 16 条记录，共 331 条。先固定输入、标签、查询规则和推理代码，再用 A40 运行基座和第 120 步权重。样本来自人工筛选，不代表真实流量。没有把 6 个缺失项视为检索失败或成功。

| 发布记录查询 | 有答案且自动答对 / 13 | 错报 / 19 | 有答案但需确认 / 13 | 缺记录时返回日期 / 6 |
| --- | ---: | ---: | ---: | ---: |
| 原来的精确版本检查 | 1 | 0 | 12 | 0 |
| 新版，无模型 | 6 | 0 | 7 | 0 |
| 新版，拼接全历史、基座或微调，各自 | 6 | 0 | 7 | 0 |

新版只在问题明确指定版本，且可见记录中有唯一对应的正式标签时返回日期。例如 2.2 可对应 2.2.0，不能用 2.2.1 代替。仅凭改写给出的版本只会显示候选。按各自提问时间回放，19 条均未自动返回日期。这个改进来自版本查询规则。只比较 13 条有目标的原始 BM25，用户历史、基座、微调的 nDCG@10 分别为 0.3550、0.0485、0.2410。基座与微调全批生成耗时为 102.60 和 81.25 秒，不包括加载。查明确版本时可免去这一步。

**多版本对话。** 默认保留严格确认。可选 `--policy agree` 独立从用户发言提取版本、作用范围或升级方向与末问事件，只有检索首位与该证据一致时才自动返回有来源的日期。用 `--method rule` 可移除模型与检索，检查只靠这份证据的表现。

    python lifecycle_answer.py --id case-001 --policy agree
    python lifecycle_answer.py --id j1-6 --policy agree
    python lifecycle_answer.py --id case-171 --method rule
    python lifecycle_answer.py --id case-171 --policy agree

| 自动答对 / 自动答错 | 24 条 AI 拟题 | 192 条互换输入 |
| --- | ---: | ---: |
| 严格确认与微调 | 1 / 0 | 0 / 0 |
| 只用规则 | 5 / 0 | 58 / 2 |
| 用户历史与证据一致 | 2 / 0 | 28 / 1 |
| 基座与证据一致 | 1 / 0 | 27 / 0 |
| 微调与证据一致 | 4 / 0 | 55 / 0 |

其余均需确认。在 24 道拟题中仅靠规则多答对 1 题。在互换测试中，交叉检查拦住了规则的两次 Terraform 版本误指，也放弃了 3 次正确自动回复。该检查参考过这两组既有数据，属于事后诊断。观察到零错误不能保证上线后零错误。

[新工单协议](field/protocol.txt) · [对话来源](field/cases.jsonl) · [目标依据](field/labels.jsonl) · [运行记录](field/run.json)。复算明细见 `replay/field.jsonl`、`replay/reviewer-cases-coverage.jsonl` 和 `replay/paired-coverage.jsonl`。GPU 重生成使用 `predict_pairs.py`，输入改为 `field/inputs.jsonl`，并另设新输出目录。Codex 协助查找、整理公开摘录和实现规则，所有自然问题都保留原文链接。

## 先试一次：问题不动，只换历史里的版本

「投保页面那套框架头一回出正式版是哪天？」历史 A 说投保页面用 Angular 19，理赔后台用 Angular 17；历史 B 只交换两个版本。微调模型分别写出「Angular 19 首次发布的时间」和「Angular 17 在投保页面首次发布的时间」。两次首位都对。拼接用户历史也能找回两条记录，却两次都把 19 排在第一：本实现的 BM25 只看查询词项集合，交换词序不改变分数。

在本目录用 Python 3.10 以上版本运行，无需网络、GPU 或第三方库。用浏览器打开 `pairs.html`，切换方法或筛选「版本规则误伤」。逐题前十与失败保存在 `rankings.jsonl`。

    python verify_pairs.py --output replay/pairs
    python pair_report.py --output pairs.html
    python evidence_search.py --output replay/public

正式测试有 104/120 条末问与训练逐字相同。为另测指代能力，固定已发布的第 120 步权重，增加 24 个训练外项目、96 种未见末问，每问配两种六条消息的构造历史。每个项目选取 2025 年前发布且截至 2026-12-07 已结束支持的数字版本，按发布日期从晚到早取第 1、3 个。每个位置问一次首发、一次停维。索引包含这些项目中 518 条已结束的版本周期，首发和停维各一条文档。原始输出与标签分存，推理不读语料或标签。不用这批题选权重。

| 方法 | 192 问 nDCG@10 | 单问首位 | 两侧均首位 / 96 对 | 两侧均进前十 / 96 对 |
| --- | ---: | ---: | ---: | ---: |
| 原追问 | 0.0063 | 0 | 0 | 2 |
| 拼接用户历史 | 0.7965 | 94 | 0 | 96 |
| 基座改写 | 0.3826 | 66 | 24 | 34 |
| 微调 v1 | **0.9253** | **170** | **80** | 92 |
| 拼接用户历史 + 版本规则 | 0.8761 | 132 | 39 | 96 |
| 基座 + 版本规则 | 0.5867 | 103 | 44 | 54 |
| 微调 v1 + 版本规则 | 0.9292 | 171 | 82 | 93 |

以项目为单位做 10,000 次配对重采样。纯 v1 相对拼接用户历史平均提高 0.1288，95% 区间 [0.0928, 0.1603]；相对基座提高 0.5427，区间 [0.4595, 0.6254]。v1 在 21 个项目超过历史拼接，在 MariaDB、MySQL、nginx 落后。直接复述位置名的 48 对中命中 45 对，间接描述为 35/48。这是同一结构下的合成对照，不是 192 次独立用户访问。

`context_rank.py` 是可选的应用层。它从用户短句中找与追问连续重合的三个汉字，能唯一对应已知版本时才优先该版本，也支持直接点名。触发 82 问，修正 3 问、损失 2 问。`case-171` 和 `case-175` 中「环境用」误指灾备环境，导致正确的压测版本从第一降到第三。相对纯 v1 的差值为 +0.0038，区间 [−0.0118, 0.0206]。因此不默认启用，也不归为训练收益。

[数据来源与文件校验值](paired/manifest.json) · [真实推理记录](paired/run.json) · [逐问标签](paired/labels.jsonl)。日期按 [endoflife.date 固定快照](https://github.com/endoflife-date/endoflife.date/tree/594edcc7185ddea78b1ac4c46a9836eaa2cb2996/products) 的 `releaseDate` 和 `eol` 转写成中文记录，保留各项目政策链接，未逐条与上游复核，不用作当前维护承诺。[来源许可](https://github.com/endoflife-date/endoflife.date/blob/594edcc7185ddea78b1ac4c46a9836eaa2cb2996/LICENSE)

若要重新生成，先按后文准备模型、发布资产和单卡环境，再从当前目录运行。`generated-pairs` 必须是新目录。只核对末问重合率时，在第一条 CPU 命令后加 `--train data/train.jsonl` 即可。

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python predict_pairs.py --inputs paired/inputs.jsonl --model models/Ling-3.0-tiny \
      --selection results/selection.json --adapter adapter --output generated-pairs
    python verify_pairs.py --predictions generated-pairs --train data/train.jsonl

## 对话改写能否找对日期

**独立拟题。** 三位 AI 评审看过公开教程，各自为 8 个指定项目写题，互相看不到对方的题和本轮预测。每题有 4 或 6 条历史消息，末问均未在训练中逐字出现。24 个项目沿用互换实验的事实库，目标记录中 23 条不同，保留重复的 Grafana 11.4。题目是模拟对话。题目、答案和规则在本地先固定，随后才在 A40 上用同一个基座及第 120 步权重运行。首位必须同时对上项目、版本、事件和日期。

| 方法 | 首位正确 / 24 | 同项目错版本 | nDCG@10 |
| --- | ---: | ---: | ---: |
| 用户历史 | 10 | 11 | 0.7279 |
| 全部历史 | 11 | 11 | **0.7808** |
| 最近显式版本与事件词 | 7 | 8 | 0.3382 |
| 基座 | 8 | 4 | 0.3980 |
| 微调 v1 | **17** | 7 | 0.7734 |

按项目配对重采样 10,000 次。v1 首位命中率相对基座提高 37.5 个百分点，95% 区间 [12.5, 58.3]。相对用户历史提高 29.2 个百分点，区间 [8.3, 50.0]。相对全历史提高 25.0 个百分点，区间 [0, 50.0]。nDCG@10 相对全历史低 0.0074，区间跨零。不能断言优于全部廉价方案。生成总耗时除以输入数，基座 5.25 秒、v1 3.16 秒。包含等长分批和首次生成开销，不含加载，不能当作线上延迟。

事先定义的检查要求改写中的唯一版本能在用户话语里找到，且文档事件匹配。v1 自动给出 9 条记录，其中 3 条选错版本。事后增加多版本确认后，24 题中仅自动返回 1 条且正确，另 23 条需要确认或补充信息。它牺牲了自动覆盖率。交互使用 `--dialogue` 传入本地 JSON，并用 `--query` 提供改写或 `--method history` 拼接用户历史。候选列表会组合文本中出现的名称和数字，请核对组合后再确认。返回的是快照记录，具体支持合同仍需核对项目政策。

**真实追问摘录。** 另选 20 个仓库的公开中文工单。保留仓库名、截短的当前标题、提问前的回复片段和去除引用、称呼及多余空白的追问。角色是对话映射，标题可能被更新。按原问题或后续明确回复确定 17 个主要目标，另 3 个依靠推断。检索 1,254 条 GitHub Releases 的历史记录，只核对所指标签的 UTC 发布日。没有用后来的回复生成查询。不能从该记录推断修复是否有效或当时应当预测的日期。

| 17 个有明确证据的目标 | 首位正确 | 同项目错版本 | nDCG@10 |
| --- | ---: | ---: | ---: |
| 用户历史 | 2 | 13 | 0.1823 |
| 基座 | 1 | 1 | 0.0588 |
| 微调 v1 | 2 | 13 | 0.1823 |

逐项目比较，v1 对用户历史 17 次持平。对基座 5 胜 11 平 1 负，平均差 0.1235，95% 区间 [−0.0757, 0.3263]。基座另有 14 条错仓库和 1 条无结果。基座、v1 平均生成耗时分别为 4.42、3.92 秒。单独使用仓库和提问后首个非预览版，可找对 10 条。再优先匹配问题给出的版本时，全历史、基座、v1 与不用改写的候选命中均为 14/17。仅 6 条有足够证据直接确认，全部正确。在提问时点仅 1 条可确认。加入 3 条推断样本，全历史与 v1 加规则均为 17/20。此场景建议直接用版本查询。

    python release_lookup.py --id t06 --as-of asked
    python release_lookup.py --id t06

PaddleOCR 3.0.2 在提问时尚未发布，第一条命令无记录，回看快照则能核对到 2025-06-18。CLI 仅支持给定索引内的发布记录，不处理未来日期或核实具体修复。

[评审题协议](reviewer-cases/protocol.txt) · [评审题运行记录](reviewer-cases/run.json) · [工单协议](release-lookup/protocol.txt) · [提问原文定位](release-lookup/cases.jsonl) · [目标依据](release-lookup/labels.jsonl) · [工单运行记录](release-lookup/run.json)。本地摘要文件记录生成前的输入版本，没有第三方时间戳。与前文 GPU 命令相同，将输入换成 `reviewer-cases/inputs.jsonl` 或 `release-lookup/inputs.jsonl` 并分别指定空的新输出目录即可重新生成。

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

原始评测 ZIP 中脚本仅覆盖初版。统一复算请运行上文的 `verify_recipe.py`。若要执行后文单项命令，请在本 Notebook 所在目录放入原评测包的 `data/` 和 `results/`，不要覆盖当前脚本。重跑 GPU 推理时另放入权重包的 `adapter/`。

## CPU 复算

复现包内的 `data/` 包含语料、样本和哈希清单，`results/` 包含原始预测、Top 10 文档 ID 和逐条分数。用 Python 3.10 及以上版本在当前教程目录运行。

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

三位 AI 评审独立编写新增的 24 条挑战题。Codex 协助检索公开工单、选择片段、整理标签和实现时间截断检查。

Codex 协助设计实验、编写训练与评测代码、排查日志和批量解码、制作离线演示与本教程。模板对话、序次指代、版本互换及部分中文追问由 Codex 辅助构造；公开讨论由其按原帖顺序摘要，不能当作未经编辑的原生对话。改写来自实际模型运行，排名和表格用保存的预测及固定相关性标签复算。应用排序与微调结果分开报告。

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

### 从一次错检看应用修补

`go-x-tools-compile:1.25:1` 追问 2025 年的正式发布日期。v1 写出了 Go 1.25，原 BM25 首位却是 `nodejs-10-lts`。`evidence_search.py` 先列出对话双方提到的已知项目与版本，优先匹配末问可识别的事件和单一年月，再考虑是否与改写版本一致，最后用用户历史和改写的倒数名次融合排序。这一问的首位变为 `go-1.25-release`。日期来自文档，不从模型答案提取。输出是候选列表，提及不等于事实核验。

| 同一批 48 问，事后诊断 | 平均 nDCG@10 | 每段最低分均值 | 四问都进前十的讨论 |
| --- | ---: | ---: | ---: |
| 既有基座与历史融合 | 0.4847 | 0.1784 | 5/12 |
| 版本、事件与年月证据，不调用模型 | 0.6274 | **0.4129** | **9/12** |
| 同一证据 + 基座 | 0.6736 | 0.4020 | 8/12 |
| 同一证据 + v1 | **0.6827** | 0.3693 | 8/12 |

该规则在看过失败样例后开发，不能替代上面的原始比较。v1 配证据的均值高于无模型证据排序，但按 12 个讨论重采样的差值区间 [−0.0242, 0.1392] 跨零；以整段稳定性为先时，无模型方案反而更好。若助手提错版本或时间范围不明确，仍需核对原文。

    python evidence_search.py --output replay/public
    python evidence_search.py --dialogue example.json --corpus data/corpus.jsonl \
      --query "Python 3.9 停止维护的时间"
