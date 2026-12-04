# WebShop 训练与评测指南

本页记录 Ling-3.0-tiny LoRA 的训练设置、评测命令和适配器来源。Windows 问答台使用方法见[快速开始](README.md#快速开始)。

## 运行环境与训练配置

正式运行使用 Kaggle T4 × 2 实例中的一张 GPU，采用 Transformers、PEFT 与 bitsandbytes 的 4-bit NF4 QLoRA。底座为 `inclusionAI/Ling-3.0-tiny`，固定版本见下方命令。LoRA rank 8、alpha 16、dropout 0.05，学习率 0.00015，梯度累积 16 步，序列长度 1152，训练一轮。依赖和注意力投影层清单见[依赖文件](training/requirements.txt)与[训练配置](training/config.json)。

训练使用 1,246 道训练题。验证集包含 156 道题，正式训练时从中固定抽取 24 道用于监测损失。

**Kaggle 训练**。导入[训练 Notebook](kaggle/webshop-ling-rag.ipynb)，启用 GPU 和 Internet。源码由 Notebook 下载并自动解压定位。先运行 `smoke`，再切换到 `train`。也可通过 `SOURCE_INPUT` 指定已挂载的源码 ZIP 或目录。

## 训练与规划评测命令

在 Linux CUDA 环境或 Kaggle Notebook 中从项目根目录执行。下方 `--split test` 使用包含 156 道题的测试集，对比基座与指定 LoRA 在原问法及改写问法上的规划表现。

~~~bash
python -m pip install -r training/requirements.txt
export CUDA_VISIBLE_DEVICES=0
export WEBSHOP_MODEL_REVISION=9a98e35fe1c9ee255f78dd64771c7ae15a799481
python training/train.py --smoke --output runs/smoke
python training/train.py --output runs/webshop
python training/evaluate.py --adapter runs/webshop/adapter --split test --output runs/webshop/test
~~~

`WEBSHOP_MODEL_REVISION` 固定为正式训练所用版本。更换模型版本、适配器或数据后，请为评测指定新的输出目录。

## 评测方案

使用同一个包含 156 道题的测试集比较 Ling-3.0-tiny 基座与 `v1.0.0` LoRA。每道题包含原问法和一种配对改写，共 312 种输入。两种模型使用相同的对话上下文和生成设置，分别生成任务计划。测试集文件的 SHA-256 与汇总指标中的 `data_sha256` 一致，可用于核对评测数据版本。

对原问法，先检查生成的计划是否符合要求的结构，再与参考计划对照，统计合法计划率、任务宏 Precision、Recall、F1、任务微 F1 和计划校验与关键约束通过率。该指标按全部 156 道原问法计算。题目指定了关键字段时，计划须通过校验，且这些字段均与参考计划一致。题目未指定关键字段时，计划通过校验即计为通过。对改写问法，单独统计任务宏 F1，观察换一种说法后模型能否识别相同的任务。

任务宏 Precision、Recall 和 F1 都先按题计算，再对各项逐题分数取平均。计划未通过校验的题目按 0 分计入。任务微 F1 先汇总所有题目中识别正确、误报和漏报的任务数，再统一计算 F1。

上面的 `training/evaluate.py` 命令用于复跑规划评测。复评 `v1.0.0` 时，将 `--adapter` 指向下载的正式适配器目录。逐题报告还记录了两种模型在使用相同目录证据时的正文格式通过率，以及 156 道原问法的参考规划 token 损失。

[测试集 JSONL](data/evaluation/webshop-new-156.jsonl) · [完整题目与逐题结果](docs/results/test/per-question.md) · [汇总指标](docs/results/test/comparison.json)

## 推理样例

连接后，Ling 在 Kaggle 上先理解问题并生成计划。问答台召回候选并提供目录证据，Ling 按原问题核选商品并生成连贯的回答。[输入与回答格式](docs/ANSWER-FORMAT.md)

设置环境变量 WEBSHOP_SERVICE_TOKEN 为至少 24 位的 ASCII 令牌。从[交付清单](DELIVERY.md#5-权重与数据链接)下载三个适配器文件到同一目录，例如 `runs/webshop/adapter`，再启动服务。

~~~bash
python training/serve.py --adapter runs/webshop/adapter --port 8008
~~~

另开一个终端，使用服务启动时设置的同一令牌执行下面的请求。

~~~bash
curl --fail-with-body http://127.0.0.1:8008/health \
  -H "Authorization: Bearer $WEBSHOP_SERVICE_TOKEN"

curl --fail-with-body http://127.0.0.1:8008/v1/plan \
  -H "Authorization: Bearer $WEBSHOP_SERVICE_TOKEN" \
  -H 'Content-Type: application/json' \
  --data-raw '{"question":"找 50 美元以内的 8.5 码女士鞋，给图片、历史价格和颜色。","context":{"previousResults":[]}}'
~~~

预期计划包含 search、女士鞋、US 8.5、预算上限 50，以及图片、目录价、历史价格、尺码和颜色任务。输入和输出字段由 [`web/policy.js`](web/policy.js) 定义。

## 权重、数据与评测

LoRA 权重、两个配置文件、SHA-256 和三个数据集的下载入口见[交付清单](DELIVERY.md#5-权重与数据链接)。

正式训练运行一轮、78 个优化步骤，平均训练损失为 0.0290。[Kaggle 正式训练产物](https://www.kaggle.com/code/aaronyue77/webshop-ling-rag/output?scriptVersionId=372062430)

## 数据准备

SFT 样本按 ASIN 家族和近重复商品分组。

重建商品目录时，先将 WebShop 原始导出放到 `data/webshop-779.json`，运行 `node scripts/prepare-catalog.cjs`。重建问答样本运行 `node scripts/prepare-dataset.cjs`。

## 回归测试

在项目目录运行下列命令，检查计划解析、商品检索、回答校验和发布测试集。

~~~bash
node --test tests/rag.test.cjs
python -m unittest discover -s tests -p 'test_*.py'
~~~

## AI 辅助记录

**协助编程和调试。** 我让 ChatGPT 把「从美妆个护里挑两件 25 美元以内的商品，给我图片，并分别说说适合什么用途。」这样的复合请求拆成任务规划、检索和回答三个步骤，再让它协助编写代码与回归测试。调试时，Ling 曾把提示词里的示例写进正文。删掉示例后重新测试，又遇到逐款推荐理由没有通过校验的情况。这个例子让我把检查重点放在每条理由能否从对应商品的目录记录中找到依据，以及目录缺少历史价格时，回答能否明确说明缺项等情况。


**凉鞋追问的排查。** 我先让微调后的模型推荐 4 款女鞋，模型给出了一份符合要求的清单。然后我追问清单里第二双有哪些颜色、鞋底是什么材质。LoRA 识别出了「颜色」和「材质」两项任务，却把追问当成了一次新搜索。这样的话，检索会重新找商品，回答就可能引用另一双鞋的颜色和鞋底材质。我把对话记录和模型生成的计划交给 ChatGPT，请它对照上一轮清单和参考计划逐项检查。结果发现模型将动作设成了 search，并把商品序号 refs 留空。正确的计划应该是使用 detail，并用 refs: [2] 指向上一轮清单里的第 2 款。

基于这个差异，我让 ChatGPT 帮我补充规划提示词，用两个例子明确判断方式。「第二双有哪些颜色」是在查已展示的商品，应使用 detail 并保留原序号；「再找一双类似第二双的凉鞋」是在找新商品，应使用 search。复测时，我计划固定同一份 4 款女鞋清单，用「第二双」「清单第 2 款」「刚才排第二的那双」等不同说法设计 5 道同类问题，每道都询问颜色和鞋底材质。最后逐题检查动作是否为 detail、商品序号是否为 [2]、任务是否同时包含 color 和 material，再核对最终回答引用的是否确实是原清单的第 2 款。
