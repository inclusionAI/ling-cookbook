# MemoryCritic v1 数据说明

[中文教程](memorycritic-zh.ipynb) · [English](memorycritic.ipynb) · [原始数据](https://github.com/snap-research/locomo) · [原论文](https://aclanthology.org/2024.acl-long.747/) · [署名与改动](critic/NOTICE.txt)

[在 Hugging Face 浏览数据](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1) · [下载训练、验证和测试分区](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1/resolve/c0b5c6a6a7e0a580b91d8cbf019e7a6ae4145fb6/memorycritic-sft.zip)

## 一行样本表示什么

一行样本对应一次判断。给定用户问题和已选记忆，这条候选还能补充回答所需的信息吗？

以[中文教程](memorycritic-zh.ipynb)中的问题「**Dave 最喜欢哪几类车？**」为例。测试集第 179 行和第 227 行的候选都是 Dave 逛车展的同一条记忆，只有 `selected_memories` 不同。下面是第 179 行的 `user` 消息解码并缩进后的内容。

```json
{
  "query": "Which types of cars does Dave like the most?",
  "selected_memories": [
    {
      "time": "5:22 pm on 11 August, 2023",
      "text": "Dave sees customizing cars as a way to show his style and compares it to customizing a work of art on wheels."
    }
  ],
  "candidate_memory": {
    "time": "4:15 pm on 20 April, 2023",
    "text": "Dave is interested in classic cars and auto engineering, as he went to a car show last weekend and finds the restoration process amazing."
  }
}
```

| 测试集行号 | 已选记忆（中文意译） | 参考输出 | 判断依据 |
| --- | --- | --- | --- |
| 179 | Dave 觉得改装汽车能展现自己的风格。 | `{"decision":"ADD"}` | 已选记忆只提到了改装爱好，候选首次点明他喜欢老爷车。 |
| 227 | Dave 喜欢老爷车的设计和工程技术，梦想有一天能从事相关工作。 | `{"decision":"SKIP"}` | 已选记忆已经提到老爷车。逛车展是新经历，却没有补充他喜欢的其他车型。 |

实际文件采用 UTF-8 JSONL，每行包含一个 `messages` 数组。第一条是固定的中文 `system` 指令，第二条是 `user` 输入，内容为上例所示结构的紧凑 JSON **字符串**，第三条是 `assistant` 的参考输出。训练只监督第三条回复和结束符，推理时仅输入前两条消息。会话时间用于解释相对日期，不能直接当作事件发生时间。

## 如何构建

1. [retrieve.py](retrieve.py) 读取 LoCoMo 的 observation 摘要。每个问题只在自身对话中检索。用固定版本的 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) 编码问题与记忆文本，对归一化向量做点积，稳定排序取前 10 条。答案和证据字段不参与检索。
2. [facts.tsv](critic/facts.tsv) 记录每个问题的作答要点、支持它们的记忆编号及明确无增益的候选。编号按固定源文件的 observation 遍历顺序从 1 开始。题号的末段是原始 qa 数组的下标，从 0 开始。只为已标注的候选生成判断，未标注的召回项不自动判负。
3. [build_critic.py](build_critic.py) 为候选组合 0、1 或 2 条已有记忆。设候选支持的事实为 C，已有记忆覆盖的事实并集为 S。只要差集 C ∖ S 非空，就标 ADD。这里只考虑对当前问题有用的事实。
4. 固定数据构造种子 `20261218`。训练分区额外使用 [contexts.tsv](critic/contexts.tsv) 中 42 组受控改写，每组保留同一原始候选，分别提供遗漏关键事实和覆盖关键事实的已有记忆。这 84 行已计入训练集。验证和测试仅使用原始摘要。

### 标签与分析类别

| 分析类别 | 判断依据 | 决策 | 训练 | 验证 | 测试 |
| --- | --- | --- | ---: | ---: | ---: |
| `irrelevant` | 候选没有明确作答要点 | SKIP | 421 | 108 | 195 |
| `redundant` | 候选有用，但所有要点都已覆盖 | SKIP | 120 | 30 | 36 |
| `partial_overlap` | 部分要点已覆盖，仍有新增要点 | ADD | 13 | 11 | 5 |
| `complement` | 已有其他作答要点，候选补充不重叠的要点 | ADD | 90 | 29 | 55 |
| `new` | 已有记忆未覆盖任何有效要点，候选提供新要点 | ADD | 338 | 61 | 100 |

这五类只用于审计和误差分析。模型只需要预测 ADD 或 SKIP。即使已有记忆列表非空，只要里面全是干扰项，候选也可能属于 `new`。

## 划分和对照

| 分区 | 对话 ID | 原问题数 | ADD | SKIP | 总行数 | 翻转对 | 稳定对 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 26、30、41 | 87 | 441 | 541 | 982 | 120 | 245 |
| validation | 44 | 18 | 101 | 138 | 239 | 30 | 59 |
| test | 48、50 | 35 | 160 | 231 | 391 | 36 | 103 |
| 合计 | 6 段 | 140 | 702 | 910 | 1,612 | 186 | 407 |

按完整对话划分，避免同题的不同上下文跨分区。翻转对照固定问题、候选和已选条数，替换一条记忆后标签应变化。稳定对照增加一条无关记忆，标签应不变。同一行可参与多个对照，593 对不会增加总行数。

## 复建与审计

建议在本目录使用独立的 Python 3.11 或 3.12 环境。以下依赖用于本地 CPU 检索，Kaggle 训练环境由各 Notebook 单独配置。

```bash
python -m pip install -r requirements.txt
python retrieve.py --critic --download
python build_critic.py
python verify_critic.py
```

首次运行需联网。已有原始 JSON 和分词器、模型缓存时，第二步可改为 `python retrieve.py --critic --offline`。下载的原始文件必须通过 [retrieve.py](retrieve.py) 的 SHA-256 检查。重建会更新 `data/critic/` 下的生成文件，保留其他版本时请使用独立目录。

校验应报告 `PASS: 1612 unique inputs, 593 verified pairs`。生成物分为三组。

- `data/critic/memorycritic-sft.zip` 包含三份分区 JSONL 和 `NOTICE.txt`。01、02 只从中使用各自所需的训练或验证数据。
- `data/critic/audit.jsonl`、`pairs.jsonl`、`stats.json` 和 `preview.html` 用于复核。按配对的 left、right 关联审计表的 id，再用 split 和从 1 开始的 line 定位原始行。
- `data/cache/critic_retrieval.json` 保留候选编号和余弦分数。构建 03 的评测包时仍需这份缓存。

## 局限与许可

这是从 [LoCoMo](https://github.com/snap-research/locomo) 派生的候选决策数据。原作者为 Adyasha Maharana、Dong-Ho Lee、Sergey Tulyakov、Mohit Bansal、Francesco Barbieri 和 Yuwei Fang。请保留 [原始许可](https://github.com/snap-research/locomo/blob/main/LICENSE.txt)、[CC BY-NC 4.0 条款](https://creativecommons.org/licenses/by-nc/4.0/) 和[改动声明](critic/NOTICE.txt)，限非商业用途。

事实表由 AI 辅助构建，尚未经过独立人工复标。脚本能验证标签与事实表一致，无法识别遗漏的事实或所有多跳关系。样本经过筛选，结论限于这组候选和短上下文。
