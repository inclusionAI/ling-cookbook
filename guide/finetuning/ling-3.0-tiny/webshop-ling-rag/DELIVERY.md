# WebShop RAG 交付清单

本目录是 [Issue #11](https://github.com/inclusionAI/ling-cookbook/issues/11) 的 WebShop RAG Recipe。可从 [Cookbook Notebook](webshop-ling-rag-zh.ipynb) 进入训练和评测步骤。项目文件对应 [WebShop RAG 发布源版本](https://github.com/AaronYue77/webshop-ling-rag/tree/c63b866137e24ab501b002b88f7cee14da87ddc2)。

## 1. 说明文档

| 交付项 | 文件或入口 | 内容 |
|---|---|---|
| 项目说明 | [README.md](README.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 电商问答场景、问答示例、系统架构、运行步骤和评测对照。 |
| 复现指南与 AI 使用记录 | [RECIPE.md](RECIPE.md) · [AI 辅助记录](RECIPE.md#ai-%E8%BE%85%E5%8A%A9%E8%AE%B0%E5%BD%95) | 环境、训练与评测命令、推理请求样例、权重来源和 AI 辅助记录。 |
| 输入与回答格式 | [输入与回答格式](docs/ANSWER-FORMAT.md) | 结构化规划、目录证据与回答格式。 |

## 2. 训练配置文件

| 交付项 | 文件或入口 | 内容 |
|---|---|---|
| 训练配置及依赖 | [config.json](training/config.json) · [requirements.txt](training/requirements.txt) | 基座、LoRA 参数、训练设置及 Python 依赖。 |
| 训练代码 | [train.py](training/train.py) · [common.py](training/common.py) · [训练与评测 Notebook](kaggle/webshop-ling-rag.ipynb) | 4-bit NF4 QLoRA、模型装载与训练。 |

## 3. 推理样例代码

| 交付项 | 文件或入口 | 内容 |
|---|---|---|
| 推理代码与样例 | [serve.py](training/serve.py) · [API 请求样例](RECIPE.md#%E6%8E%A8%E7%90%86%E6%A0%B7%E4%BE%8B) · [推理 Notebook](kaggle/webshop-ling-inference.ipynb) | FastAPI 推理、规划与回答接口及 Kaggle 启动。 |

## 4. 评测方案，结果及代码

| 交付项 | 文件或入口 | 内容 |
|---|---|---|
| 测试集评测 | [评测方案](RECIPE.md#%E8%AF%84%E6%B5%8B%E6%96%B9%E6%A1%88) · [原问法及改写](docs/formal-test-questions.md) · [逐题评测结果与模型输出](docs/results/test/per-question.md) · [汇总指标](docs/results/test/comparison.json) · [规划评测脚本](training/evaluate.py) | 在包含 156 道题的测试集上对照基座与 LoRA，支持重跑原问法和改写问法的规划对照。 |
| 回归检查 | [回归测试](tests/) · [运行命令](RECIPE.md#回归测试) | JavaScript 和 Python 本地测试。 |

### 评测总结果

下表展示[包含 156 道题的测试集](data/evaluation/webshop-new-156.jsonl)上的评测结果。Ling-3.0-tiny 基座与 `v1.0.0` LoRA 使用相同的生成设置。每道题另有一种配对改写，每个模型共评测 312 种输入。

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

## 5. 权重与数据链接

| 交付项 | 内容 |
|---|---|
| LoRA 适配器 | [适配器下载](https://github.com/AaronYue77/webshop-ling-rag/releases/tag/v1.0.0) · [权重](https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/adapter_model.safetensors) · [适配器配置](https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/adapter_config.json) · [运行配置](https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/webshop-config.json) |
| 训练集（1,246 题） | [训练数据](data/sft/train.jsonl) |
| 验证集（156 题） | [验证数据](data/sft/validation.jsonl) |
| 测试集（包含 156 道题） | [测试数据](data/evaluation/webshop-new-156.jsonl)，每道题附配对改写 |

| 交付项 | 文件或入口 | 内容 |
|---|---|---|
| 数据清单与分组 | [数据清单](data/sft/manifest.json) · [ASIN 分组](data/sft/asin-splits.json) | SFT 的样本数、商品分组与划分记录。 |
| 数据构造 | [目录整理](scripts/prepare-catalog.cjs) · [样本生成](scripts/prepare-dataset.cjs) · [目录审计](data/catalog-audit.json) | 商品目录整理、问答样本生成和数据检查。 |

正式权重 `adapter_model.safetensors` 的 SHA-256 为 `a12308ed323e764e3a14fb3437a9371e8d839394cfa27f134e9db65c2e86b8c9`。

## 6. 演示方案链接

| 交付项 | 文件或入口 | 内容 |
|---|---|---|
| Windows 问答台 | [下载项目 ZIP](https://github.com/AaronYue77/webshop-ling-rag/archive/c63b866137e24ab501b002b88f7cee14da87ddc2.zip) · [启动与连接指南](README.md#快速开始) | 下载并解压 ZIP，再双击 `启动问答.cmd`。 |
