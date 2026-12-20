# SQL 慢查询诊断 Agent 组件（Ling-3.0-tiny LoRA 微调）

> LoRA Adapter：https://huggingface.co/jack-wang-ai/ling-sql-slow-query-diagnosis
> 数据集：https://huggingface.co/datasets/jack-wang-ai/ling-sql-slow-query-diagnosis-dataset

## 项目简介

给 Ling-3.0-tiny 做 LoRA 微调，让它成为一个可被 Agent 调用的 SQL 慢查询诊断组件：输入简化的 MySQL DDL、SQL 语句和 EXPLAIN 字段，输出严格 JSON 格式的诊断结果（问题类别、严重程度、根因、索引建议、改写 SQL），不带任何解释性散文，方便上层程序直接解析。

## 输入 / 输出契约

输入（user 消息，固定三段）：

```text
DDL:
<CREATE TABLE...>
SQL:
<SELECT...>
EXPLAIN:
id=1 | select_type=SIMPLE | table=... | type=... | possible_keys=... | key=... | rows=... | Extra=...
```

输出（assistant 消息，严格 JSON，固定 6 个字段）：

```json
{"is_slow_query": true, "category": "missing_index", "severity": "high", "root_cause": "...", "recommended_index": "ALTER TABLE... ADD INDEX...;", "rewrite_sql": null}
```

## 类别体系（11 类）

| 类别 | 含义 | 条数 |
|---|---|---:|
| missing_index | 过滤列无索引，全表扫描 | 110 |
| implicit_type_conversion | 类型不匹配导致索引失效 | 110 |
| function_on_indexed_col | 索引列上套函数 | 110 |
| deep_pagination | 大 offset 深分页 | 110 |
| leading_wildcard_like | 前导通配符 LIKE | 110 |
| leftmost_prefix_violation | 违背联合索引最左前缀 | 110 |
| or_index_invalidation | OR 条件一侧无索引 | 110 |
| filesort_temp_table | 排序无索引可用，Using filesort | 110 |
| select_star_back_table | SELECT * 非覆盖索引回表 | 110 |
| subquery_or_in_inefficiency | 低效 IN 子查询 | 110 |
| healthy | 健康查询，拒识不乱报警 | 200 |

healthy 类是刻意设计的拒识类：索引命中、行数可控的查询必须判为无需优化，用来抑制模型过度诊断，评测时单独统计其误报率。

## 数据集

- 共 1300 条合成数据，`scripts/generate_dataset.py` 以固定种子 42 程序化生成，可复现。
- 切分：train 860 / val 220 / test 220（慢查询每类 74/18/18，healthy 120/40/40）。
- 6 套 Schema 家族按切分隔离、表名零重叠，防模板泄漏：训练用 ecommerce/social/finance/logistics，验证用 content，测试用 device_logs（训练中从未见过）。
- 生成时做了自动化质检：JSON 合法且 6 字段齐全、每类配比精确、三集合表名零交集、改写 SQL 字面量与原 SQL 一致、TINYINT 取值在合理范围。
- `data/sample_eval.jsonl` 为 test 中每类 1 条的格式样例；完整数据下载：https://huggingface.co/datasets/jack-wang-ai/ling-sql-slow-query-diagnosis-dataset

**如实披露**：数据为合成数据，EXPLAIN 字段由脚本按规则模拟，未连接真实 MySQL 验证优化器行为；与生产慢查询日志存在分布差异。本 Recipe 验证的是「结构化诊断任务可通过 LoRA 微调稳定习得」，不是生产级诊断准确率。

## 训练配置

见 `configs/train_lora_bf16.yaml`，要点：

- 基座：`inclusionAI/Ling-3.0-tiny`，BF16，`trust_remote_code=True`，`attn_implementation="eager"`
- LoRA：r=8，alpha=16，dropout=0.05；target_modules 为实测的 8 个注意力投影层（q/k/v/o/q_a/q_b/kv_b/dense），刻意避开 2968 个 MoE 专家层（gate/up/down_proj）
- completion-only loss（prompt 部分 labels 置 -100），梯度检查点，batch 2 × 累积 8（等效 batch 16），lr 1.5e-4，cosine，3 epochs（162 步），max_seq_length 1024，seed 42
- 硬件：NVIDIA GeForce RTX 4090 24GB（云端按量实例，镜像 cuda128_torch280_py312）；训练耗时约 78 分钟，可训练参数 2,703,360（0.034%），最终 train loss 0.0026，mean token accuracy 1.0

## 复现步骤

```bash
# 0. 安装依赖（Python 3.11/3.12，NVIDIA GPU 24GB 起）
pip install -r requirements.txt

# 1. 生成数据（本地即可）
python scripts/generate_dataset.py

# 2. 核对模型层名（上机后）
python scripts/inspect_modules.py --model inclusionAI/Ling-3.0-tiny

# 3. 冒烟训练（2 步）
python scripts/train_lora.py --config configs/train_lora_bf16.yaml --max_steps 2 --output_dir outputs/smoke

# 4. 正式训练
python scripts/train_lora.py --config configs/train_lora_bf16.yaml --output_dir outputs/lora

# 5. 基线与微调后推理（同一 test 集、同一上限）
python scripts/infer.py --mode baseline --max_new_tokens 256
python scripts/infer.py --mode lora --adapter outputs/lora --max_new_tokens 256

# 6. 评测对比
python scripts/eval.py --out outputs/eval_results.md
```

LoRA Adapter 下载：https://huggingface.co/jack-wang-ai/ling-sql-slow-query-diagnosis

## 评测方法

基线与微调模型在同一 test 集（220 条，未见 Schema 家族）上以相同 prompt、贪心解码（temperature 0）推理，`scripts/eval.py` 计算：

- JSON 严格解析率（合法且 6 键齐全）
- 11 类 Accuracy 与 Macro F1（解析失败按错误计入，不丢弃）
- 索引建议命中率（只统计 gold 有 recommended_index 的样本，比对索引列名）
- healthy 误报率

## 评测结果

test 集 220 条（device_logs 家族，训练中未见），baseline 与 LoRA 同 prompt、贪心解码、max_new_tokens=256。模型输出 JSON 后可能续写，评测统一提取第一个完整 JSON 对象再解析，两边口径一致；推理脚本内置 JSON 闭合停止条件。

| 指标 | Baseline | LoRA |
|---|---:|---:|
| JSON 解析率 | 100.00% | 100.00% |
| 11 类 Accuracy | 14.09% | 100.00% |
| 11 类 Macro F1 | 7.72% | 100.00% |
| 索引建议命中率 | 18.52% | 97.22% |
| healthy 误报率 | 10.00% | 0.00% |

类别判定在未见 Schema 家族上全部正确；索引建议命中率 97.22%，未命中的部分是当前主要误差来源。

## 已知限制

- 合成数据与模拟 EXPLAIN，与真实生产分布有差距；类别判定依赖 EXPLAIN 信号，信号缺失或异常时可靠性下降。
- 只覆盖单表与简单子查询场景，未处理复杂 JOIN、统计信息过期、锁等待等慢查询成因。
- 模型输出 JSON 后不自动停止（EOS 未对齐），推理需配合 JSON 闭合停止条件，`scripts/infer.py` 已内置。

## AI 使用策略说明

本项目在 AI Agent 辅助下完成，分工如下，关键判断均由本人确认：

- 选题与任务筛选：AI 检索 68 个任务的认领状态并给出候选排序，本人按后端 + Agent + 深度学习方向选定 Ling 微调与 SQL 诊断选题。
- 数据契约与类别体系：AI 提出 11 类与拒识类设计，本人确认后定稿；生成器代码由 AI 起草、本人逐段运行验收，报错修复由本地 Agent 执行并汇报，本人复核配比与零泄漏结果。
- 训练脚本与配置：AI 起草，本人验收 mock 评测与手算一致后才上机。
- 算力路线：先在 AMD Radeon Cloud W7900D 上冒烟，BF16 推理可通但 FLA 的 KDA 训练内核与 ROCm 不兼容，遂切换到 NVIDIA 显卡完成 BF16 LoRA 训练。
- 所有评测数字均为实测，未做挑选或修饰；合成数据性质已在上文披露。
