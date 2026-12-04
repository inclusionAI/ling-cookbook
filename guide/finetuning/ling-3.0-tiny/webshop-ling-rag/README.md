# WebShop RAG · 电商检索增强生成与模型微调项目

WebShop RAG 是一个基于 779 件 WebShop 商品的电商检索增强生成（RAG）与模型微调项目。项目在 Kaggle 上用 4-bit QLoRA 微调 Ling-3.0-tiny，训练模型把自然语言问题转成结构化任务计划。在线流程按计划筛选商品并用 BM25 排序，再由 Kaggle 上的模型根据目录证据核选商品、生成回答。Windows 问答台是体验入口，可以按预算、尺码、颜色等条件提问，也可以按上一轮的商品序号追问。

[![模型 · Ling-3.0-tiny](https://img.shields.io/badge/Model-Ling--3.0--tiny-3C4A78)](https://huggingface.co/inclusionAI/Ling-3.0-tiny)
[![训练 · QLoRA](https://img.shields.io/badge/Training-QLoRA-6750A4)](RECIPE.md)
[![推理 API · FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](training/serve.py)

[打开 Kaggle 一键推理](https://www.kaggle.com/code/aaronyue77/webshop-ling-inference) · [下载项目源码 ZIP](https://github.com/AaronYue77/webshop-ling-rag/archive/c63b866137e24ab501b002b88f7cee14da87ddc2.zip)

[快速开始](#快速开始) · [Cookbook Notebook](webshop-ling-rag-zh.ipynb) · [问答示例](#问答示例) · [系统架构](#系统架构) · [实测结果](#实测结果) · [训练与评测](RECIPE.md) · [交付清单](DELIVERY.md)

[![已连接 Kaggle LoRA 的 WebShop 问答台，展示左侧对话记录、完整女士鞋问答、四款商品卡和底部输入框](docs/webshop-workbench.png)](docs/webshop-workbench.png)

## 快速开始

### 1. 打开 Windows 问答台

下载并解压源码 ZIP 后，双击 `启动问答.cmd`。

问答台会在浏览器打开，可以浏览商品、继续之前的对话，也可右键导出单条对话。提问前需要连接 Kaggle。对话记录的位置见[日志说明](LOGS.md)。

### 2. 连接 Kaggle 模型

打开问答台后，点击页面右上角的「连接 Kaggle」，再展开「点击查看详细图文说明」，按步骤连接推理模型。

<table>
  <tr>
    <td valign="top"><img src="docs/webshop-kaggle-connection.png" width="512" alt="问答台中「连接 Kaggle」按钮和「点击查看详细图文说明」入口"></td>
    <td valign="top"><img src="docs/webshop-kaggle-connection-steps.png" width="286" alt="展开后的 Kaggle 图文说明，展示复制 Notebook、启用 GPU 和 Internet、点击 Run All"></td>
  </tr>
</table>

### 3. 复现训练与评测

使用[训练与评测指南](RECIPE.md)复现 QLoRA 训练和规划对照。

本地回归可在项目根目录运行。

```bash
node --test tests/rag.test.cjs
python -m unittest discover -s tests -p "test_*.py"
```

## 问答示例

> 我想给女朋友买一双 8.5 码的女士鞋，预算 50 美元以内。请给我图片、历史价格和推荐理由，并列出颜色与尺码信息。

示例按女士鞋、US 8.5 码和单件预算不超过 50 美元筛选。以下是目录中对应的四条记录。筛选条件和核对任务以标签直接显示在回答上方。逐款推荐理由写在回答框，图片卡旁可查看颜色和尺码。

| 商品 ASIN | 目录快照价 | 选项表尺码 |
|---|---:|---|
| `B09S3TWKSC` | $6.99 | 8.5 |
| `B09RPRRNVP` | $15.99 | 8.5 |
| `B09QL82H1L` | $23.29 | 8.5 |
| `B09QKJHF4Q` | $37.99 | 8.5 |

目录只保存了未标明采集日期的价格快照，因此页面会说明缺少历史价格序列。按表中顺序追问「第一款和第三款差多少钱？」，第一款的目录快照价低 16.30 美元。也可以追问颜色、材质、尺码标价或配件兼容性。

## 系统架构

```mermaid
flowchart TD
  subgraph DATA["数据准备"]
    SOURCE["WebShop · 779 件商品"] --> CATALOG["标准化商品目录"]
    CATALOG --> SFT["问题 + 对话上下文 → 标准任务计划"]
  end

  subgraph OFFLINE["Kaggle · 训练与评测"]
    SPLIT["按 ASIN 家族与近重复分组切分"]
    SPLIT -->|训练 1246 题 · 验证 156 题| TRAIN["Ling-3.0-tiny · 4-bit QLoRA"]
    TRAIN --> ADAPTER["正式 LoRA 适配器"]
    EVALSET["包含 156 道题的测试集及配对改写"] --> EVAL["同条件比较底座与 LoRA"]
    ADAPTER --> EVAL
    EVAL --> REPORT["聚合指标与逐题结果"]
  end

  subgraph ONLINE["Windows 问答台与 Kaggle · 在线推理"]
    USER["用户问题与上一轮商品序号"] --> UI["Windows 浏览器问答台"]
    UI -->|通过 Kaggle Jupyter 会话| API["协议 4 · FastAPI"]
    API -->|规划与回答| LING["Kaggle GPU · Ling LoRA"]
    API -->|返回结构化计划| SEARCH["浏览器目录 · 筛选与 BM25"]
    SEARCH -->|候选和目录证据| API
    API -->|正文与核选商品| VIEW["条件与任务标签 → 正文与理由 → 图片 → 目录来源"]
  end

  SFT --> SPLIT
  CATALOG --> SEARCH
  ADAPTER --> LING

  style DATA fill:none,stroke:#8b949e,stroke-dasharray:4 3
  style OFFLINE fill:none,stroke:#8b949e,stroke-dasharray:4 3
  style ONLINE fill:none,stroke:#8b949e,stroke-dasharray:4 3
```

[详细问答执行图](docs/ARCHITECTURE.md#问答执行) · [输入与回答格式](docs/ANSWER-FORMAT.md)

## 实测结果

下表展示[包含 156 道题的测试集](data/evaluation/webshop-new-156.jsonl)上的评测结果。Ling-3.0-tiny 基座与 `v1.0.0` LoRA 使用相同的生成设置。每道题另有一种配对改写，用来衡量问法变化对任务规划的影响。

| 指标 | 基座 | LoRA |
|---|---:|---:|
| 合法计划率 | 71.15% | 94.23% |
| 任务宏 Precision | 27.45% | 73.40% |
| 任务宏 Recall | 27.19% | 71.31% |
| 任务宏 F1 | 25.40% | 70.41% |
| 任务微 F1 | 32.32% | 72.85% |
| 计划校验与关键约束通过率 | 57.69% | 84.62% |
| 问题改写过后的任务宏 F1 | 30.86% | 68.81% |
| 正文格式通过率 | 98.72% | 99.36% |
| 参考规划 token 损失（越低越好） | 0.20694 | 0.10135 |

**合法计划率** 是 156 道原问法中，模型输出能够解析为 JSON 对象并通过规划字段、类型和取值校验的题目占比。

**计划校验与关键约束通过率** 按全部 156 道原问法计算。每道题先检查计划是否通过校验。题目指定了关键字段时，还要求这些字段全部与参考计划一致。题目未指定关键字段时，计划通过校验即计为通过。

**任务宏 F1** 先计算每道题的任务 F1，再对全部题目的 F1 取平均。计划未通过校验的题目按 0 分计入。

**任务微 F1** 先汇总所有题目中识别正确、误报和漏报的任务数，再统一计算 F1。

**参考规划 token 损失** 是 156 道原问法中 13,667 个参考计划 token 的平均负对数概率。数值越低，模型给标准计划分配的概率越高。自由生成的表现见表中的任务 F1 和「计划校验与关键约束通过率」。

[逐题评分](docs/results/test/per-question.md#逐题评分) · [逐题模型输出](docs/results/test/per-question.md#逐题模型输出) · [汇总指标](docs/results/test/comparison.json) · [完整题目](docs/formal-test-questions.md) · [评测输入 JSONL](data/evaluation/webshop-new-156.jsonl)

## 仓库目录

| 目录 | 入口 |
|---|---|
| [web/](web/) | Windows 页面、目录索引、任务规划与检索 |
| [training/](training/) | 4-bit QLoRA、对照评测、FastAPI 和训练配置 |
| [kaggle/](kaggle/) | 训练、评测和推理 Notebook |
| [data/sft/](data/sft/) | ASIN 分组、结构化计划样本与数据清单 |
| [docs/](docs/) | 架构、评测与运行说明 |
| [tests/](tests/) · [scripts/](scripts/) | 回归测试、数据处理、Notebook 与单页生成 |

[WebShop 数据来源](https://github.com/princeton-nlp/WebShop)
