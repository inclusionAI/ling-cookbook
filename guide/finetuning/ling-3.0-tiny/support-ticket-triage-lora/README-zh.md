<p align="right">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

# Ling-3.0-tiny 电商售后工单分派助手（单卡 QLoRA）

把用户留言转换成一张可直接入库/路由的结构化售后工单：`intent`、`urgency`、`order_id`、`category`、`route`、`need_human` 六个字段严格按 JSON 输出，适合客服工单初审、分派队列和人工升级策略。

本 Recipe 提供**完全可复现的数据构建、QLoRA 训练、基线/适配器推理与离线评分脚本**。数据为确定性合成中文语料，不依赖私有数据；验证/测试集与训练集在**措辞模板**和**商品词表**上均不相交，用来检验模型是否真正学会抽取和业务规则，而不是背句子。

> **验证范围**：作者提交环境没有 CUDA GPU，因此本目录**未执行完整 QLoRA 训练，也不报告任何未实测的准确率数字**。数据构建、标签一致性、离线评分脚本均在 CPU 上通过了 11 项单元测试（见“本地验证”）。在单卡 ≥ 24GB GPU 上运行下方命令后，`eval/evaluate.py` 会自动生成 `results/base-report.json`、`results/adapter-report.json` 和 `results/comparison.json`，请以实测结果为准。

---

## 1. 场景与任务定义

输入：一条电商客服用户留言（可包含订单号、干扰旧订单号、商品名称、紧急程度和转人工要求）。
输出：严格满足下面 schema 的 JSON 对象（字段顺序固定，仅此 6 个键）：

```json
{"intent":"退货","urgency":"中","order_id":"ORD-2026-123456","category":"服饰","route":"售后组","need_human":false}
```

### 字段与标签规则

| 字段 | 取值 | 规则 |
| :--- | :--- | :--- |
| `intent` | `退款` / `退货` / `换货` / `物流查询` / `发票` / `账户` / `投诉` / `咨询` | 8 类售后意图 |
| `urgency` | `低` / `中` / `高` | 高：今天必须/马上/急用/明天之前等强时效；中：尽快/这周内/有点着急；低：不着急/有空处理 |
| `order_id` | 规范化 `ORD-YYYY-NNNNNN` 或 `null` | 只保留**本次诉求**的订单号；出现“旧订单/之前那单”干扰时选当前订单；未提供时为 `null` |
| `category` | `服饰` / `数码` / `家电` / `美妆` / `食品` / `家居` / `其他` | 从商品语义判断，测试集商品词表未在训练集出现 |
| `route` | `售后组` / `物流组` / `财务组` / `账户组` / `投诉升级组` / `售前组` | 硬性路由：投诉→投诉升级组；退款/退货/换货→售后组；物流查询→物流组；发票→财务组；账户→账户组；咨询→售前组 |
| `need_human` | `true` / `false` | `urgency=="高"` 或 `intent=="投诉"` 或用户明确要求人工为 `true`，否则 `false` |

### 数据设计

- 规模：`train=1200`、`validation=150`、`test=150`，标签按 8 类意图 × 3 档紧急度 × 7 类目轮转，分布均衡。
- 去泄漏：三个 split 的核心措辞模板完全不重叠；商品词表也完全不重叠（例如训练集有“蓝牙降噪耳机”，测试集是“蓝牙音箱/固态硬盘”）。
- 真实难点：
  - 约 21% 样本用“旧订单干扰”句式给出两个订单号，需抽取当前订单；
  - 约 15% 样本没有订单号，需输出 `null`；
  - 约 20% 样本附带转人工要求，即使 `urgency` 为低/中也要输出 `need_human=true`；
  - 订单号出现位置不固定，测试集使用未见过的句式。
- `data/manifest.json` 记录各文件 SHA-256；训练脚本启动前会校验，避免数据被无意改动。

---

## 2. 目录结构

```text
support-ticket-triage-lora/
├── README.md / README-zh.md      # 说明文档
├── requirements.txt              # 与仓库已验证 Ling-3.0-tiny QLoRA 环境对齐的依赖
├── train_lora.py                 # Transformers + PEFT + bitsandbytes QLoRA SFT
├── infer.py                      # 基线与 LoRA 贪心推理（输出 JSONL）
├── data/
│   ├── build_dataset.py          # 确定性合成数据生成器（纯标准库）
│   ├── train.jsonl / validation.jsonl / test.jsonl
│   └── manifest.json             # 统计与文件 SHA-256
├── eval/
│   └── evaluate.py               # 离线评分、分意图统计、基线/适配器对比
├── scripts/
│   ├── train.sh                  # 单卡 QLoRA 训练入口
│   └── eval.sh                   # 基线 + 适配器推理并生成报告
└── tests/
    └── test_pipeline.py          # CPU 单元测试（数据、标签规则、评分器）
```

---

## 3. 环境与模型准备

- 硬件：单卡 NVIDIA GPU，显存 ≥ 24GB（参考配置为 RTX 4090 24GB / A10 24GB，4-bit QLoRA + 梯度检查点；已在同仓库 `traceable-dialogue-memory` 中验证同款 Ling-3.0-tiny Transformers + PEFT 栈）。
- 软件：Python 3.12（3.10+ 亦可），CUDA 12.6 驱动环境。
- 模型：`inclusionAI/Ling-3.0-tiny`。推荐提前下载到本地并固定 revision：

```bash
# 任选其一（需要已安装 huggingface_hub 或 modelscope）
huggingface-cli download inclusionAI/Ling-3.0-tiny --local-dir models/Ling-3.0-tiny
# modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir models/Ling-3.0-tiny

pip install -r requirements.txt
```

> 也可通过 `LING_MODEL_DIR=/path/to/Ling-3.0-tiny` 或 `--model-dir` 指定本地权重目录。若用 bf16 全精度 LoRA（`--precision bf16`），显存需求更高，请按实际 GPU 调整。

---

## 4. 快速开始

### 0)（可选）重新生成数据

仓库已包含生成好的数据文件，可直接使用；如需复现或修改模板：

```bash
python data/build_dataset.py --output-dir data
```

### 1) 训练 4-bit QLoRA

```bash
bash scripts/train.sh
# 等价于：
# python train_lora.py --model-dir models/Ling-3.0-tiny --data-dir data \
#   --output-dir runs/support-ticket-qlora --precision nf4 --rank 8 --alpha 16 \
#   --dropout 0.05 --lr 1e-4 --epochs 3 --batch-size 1 --grad-accum 8 \
#   --max-length 1024 --save-steps 100 --seed 42
```

默认配置：LoRA rank 8 / alpha 16，仅注入注意力投影（与 Ling-3.0-tiny 架构对齐），`assistant` 目标 JSON 单独计算 loss、prompt 部分 mask 为 `-100`，EOS 计入 loss；`eager` attention，BF16 计算，4-bit NF4 双量化基座。1200 条训练样本、batch 1 × 梯度累积 8 时为 150 optimizer step/epoch，默认 3 epochs = 450 steps。每隔 100 步保存一次 adapter，最终输出 `runs/support-ticket-qlora/adapter-final`。

### 2) 基线 / 适配器推理

```bash
# 基座模型（零样本）
python infer.py --model-dir models/Ling-3.0-tiny --precision nf4 \
  --data data/test.jsonl --output results/base-predictions.jsonl

# LoRA 适配器
python infer.py --model-dir models/Ling-3.0-tiny --precision nf4 \
  --adapter runs/support-ticket-qlora/adapter-final \
  --data data/test.jsonl --output results/lora-predictions.jsonl
```

说明：推理默认 `use_cache=False`（全前缀解码）并采用贪心解码，与同仓库 `traceable-dialogue-memory` 对固定版本 Ling checkpoint 增量解码的回归结论一致；如你的环境已确认 KV cache 无偏差，可加 `--use-cache` 提速。

### 3) 离线评分与对比

```bash
bash scripts/eval.sh
# 或手动：
python eval/evaluate.py --data data/test.jsonl \
  --base results/base-predictions.jsonl \
  --adapter results/lora-predictions.jsonl \
  --output-dir results
```

评分指标：
- `valid_json_rate`：输出可解析为以 `{` 开头的 JSON 对象（允许整体被 ```json 代码块包裹，不允许额外尾随文本）；
- `schema_valid_rate`：6 个键齐全且无多余键，枚举/类型全部合法；
- `exact_match_rate`：6 个字段与金标完全一致；
- `field_accuracy`：逐字段准确率（`order_id` 比较前会规范化 `ORD-YYYY-NNNNNN`，`null` 与预测 `null` 匹配）；
- `by_intent`：按意图拆分 exact match / schema 合法率；
- `comparison.json`：自动计算适配器相对基线的提升，并给出验收开关：
  - `exact_match_improves`：适配器 exact match 高于基座；
  - `schema_valid_at_least_threshold`：适配器 schema 合法率 ≥ 99%（阈值可在 `compare_reports` 调整）；
  - `order_id_accuracy_not_regressed`、`need_human_accuracy_not_regressed`：关键字段不退化。

### 4) 预期验收参考

- 基座模型在严格 JSON schema + 未见措辞 + 干扰订单号场景下通常会出现 schema 不合法或字段错误，适合作为 zero-shot baseline；
- 适配器应在 `test.jsonl` 上显著提升 `exact_match_rate` 与 `schema_valid_rate`，且 `order_id` 与 `need_human` 不退化；
- 由于 `order_id` 需在双订单干扰下选择、`category` 需泛化到未见商品，测试集同时提供细粒度错误分析（`results/adapter-report.json` 的 `per_case`）。

---

## 5. 当前验证状态

| 检查项 | 状态 | 说明 |
| :--- | :--- | :--- |
| 确定性数据构建 | ✅ 已本地验证 | 纯标准库，同 seed 输出字节级一致；`tests/test_pipeline.py` 覆盖 |
| 标签规则一致性（route/need_human/order_id） | ✅ 已本地验证 | 1200 + 150 + 150 行逐条断言 |
| split 模板/商品词表不相交 | ✅ 已本地验证 | 训练/验证/测试两两交集为空 |
| 评分器（合法 JSON、Markdown 围栏、字段错误、非法 schema） | ✅ 已本地验证 | 含端到端预测报告测试 |
| `train_lora.py` / `infer.py` 语法检查 | ✅ 已本地验证 | `python -m py_compile` |
| 单卡 GPU 完整训练与基座/LoRA 对比指标 | ⏳ 待在 GPU 上执行 | 作者提交环境无 CUDA；运行 `scripts/train.sh` + `scripts/eval.sh` 后把 `results/comparison.json` 的结果填入下表 |

**GPU 复现后请回填（不要填写未实测数字）：**

| 配置 | test n | valid_json | schema_valid | exact_match | order_id acc | need_human acc | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 基座模型（zero-shot） | 150 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | 未微调 |
| + QLoRA（3 epochs） | 150 | 待实测 | 待实测 | 待实测 | 待实测 | 待实测 | rank 8 / alpha 16 |

本地验证命令：

```bash
python -m unittest discover -s tests -p "test_*.py" -v
# 或：python tests/test_pipeline.py
python -m py_compile train_lora.py infer.py data/build_dataset.py eval/evaluate.py
```

---

## 6. 局限与后续方向

- 训练数据为规则化合成语料，存在一定模板痕迹；真实上线前应加入脱敏的真实客服工单做域适配，并重新划分训练/测试集。
- 当前只训练注意力投影 LoRA；如需进一步贴合业务，可尝试扩展到 MLP 投影、增加负样本（模糊意图/拼写错误/多诉求混合）。
- 评测目前为字段级精确匹配；后续可增加按业务代价加权的评分（例如 `order_id` 错配或 `need_human` 漏判的代价更高）以及人工抽检。
- 推理为贪心解码；生产环境可结合 JSON Schema 约束解码进一步保证格式合法。

---

## 7. AI 使用策略报告

- **使用的工具/方式**：AI 编码助手参与需求拆解、合成数据模板编写、评分脚本与单元测试生成，以及文档初稿整理。
- **人工核对与验证**：所有标签规则由脚本显式生成并在测试中逐条断言；数据生成器确定性校验、评分器边界用例（空输出、非 JSON、多余字段、Markdown 围栏、订单号规范化）均在本地 CPU 上实际运行通过；代码经过语法编译检查。
- **AI 建议中被拒绝/修正的部分**：
  - 拒绝“编造 LoRA 训练后的准确率数字/伪造评测日志”的建议，本目录明确标注未在 GPU 上实测；
  - 拒绝复制已有 `word-memory-lora` 的代码与场景，改为独立的售后工单分派任务；
  - 拒绝用简单关键词正则直接给标签而不保留自然措辞多样性，确保模型必须从语义（而非固定某一句）学习意图和紧急度。
- **未验证部分**：完整 QLoRA 训练与真实指标需要 GPU 环境；当前仅保证数据、规则、评分器与脚本可复现，GPU 运行结果需由维护者/后续贡献者如实补充。
