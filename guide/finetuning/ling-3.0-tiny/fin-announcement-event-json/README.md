# Ling-3.0-tiny 金融公告事件 JSON 抽取 QLoRA Recipe

把上市公司公告文本抽取为固定 Schema 的 JSON：事件类型、公司、影响方向、关键数字与原文证据。基座模型为 `inclusionAI/Ling-3.0-tiny`，使用 4-bit QLoRA 在单张 T4 上完成微调，推理关闭 thinking、贪心解码、只输出 JSON。

> 本 Recipe 对应开源轻训营 Issue #11 的 Ling-3.0-tiny 微调方向。数据为合成公告文本，不包含真实公司公告原文，不构成投资建议。

## 任务与 Schema

事件类型共 10 类：`业绩`、`分红`、`股权`、`合同`、`回购`、`增减持`、`并购`、`风险`、`其他`、`none`。

输出字段：

```json
{
  "event_type": "回购",
  "company": "示例科技股份有限公司",
  "impact": "positive",
  "key_numbers": ["不超过人民币2亿元", "不超过25元/股"],
  "evidence": "公司拟以不超过人民币2亿元回购股份，回购价格不超过25元/股"
}
```

`impact` 取值：`positive` / `negative` / `neutral`。`evidence` 必须能在公告原文中逐字找到，`key_numbers` 只保留与事件直接相关的金额、比例、价格、数量等数字表达。

## 数据

- 合成数据共 1600 条，10 类均衡；训练集分层抽样 500 条（50 条/类），测试集分层抽样 100 条（10 条/类）。
- 每条样本为公告文本与目标 JSON 的配对，格式见 [`data/sample.jsonl`](data/sample.jsonl)，划分与字段说明见 [`data/README.md`](data/README.md)。
- 训练时只对 assistant 的 JSON 部分计算 loss（completion-only），`max_length=1024`。

## 训练配置

| 项目 | 配置 |
|---|---|
| 基座模型 | inclusionAI/Ling-3.0-tiny |
| 方法 | QLoRA（NF4 4-bit + LoRA） |
| LoRA | r=16，alpha=32，dropout=0.05，target=all-linear |
| 训练数据 | train500（分层 50 条/类） |
| Epoch / 步数 | 2 epoch，126 步 |
| Batch size | 8 |
| 学习率 | 1e-4，OneCycle |
| 最大长度 | 1024 |
| 硬件 | Kaggle T4 x2 会话（训练使用单卡） |
| 训练时长 | 3148 s |
| Adapter 大小 | 16,534,296 字节（约 15.8 MiB，不随 Git 提交） |

复现实验的 Kaggle Notebook：<https://www.kaggle.com/code/llgfhfg/notebook230d8428e6>

## 推理与评测口径

- `enable_thinking=False`，`do_sample=False`（贪心），`max_new_tokens=512`，批大小 8。
- 基线与微调模型使用完全相同的 prompt、测试集与解码参数。
- 指标：JSON 合法率、event/company/impact 准确率、impact macro-F1、key_numbers F1、evidence 原文命中率、整条字段完全匹配率（field exact）。

## 结果（test100，分层 10 条/类）

| 指标 | Baseline | QLoRA FT | 变化 |
|---|---:|---:|---:|
| json_valid | 1.00 | 1.00 | 0.00 |
| event_accuracy | 0.79 | 0.89 | +0.10 |
| company_accuracy | 0.97 | 1.00 | +0.03 |
| impact_accuracy | 0.73 | 0.92 | +0.19 |
| impact_macro_f1 | 0.7813 | 0.9150 | +0.1337 |
| key_numbers_f1 | 0.02 | 0.98 | +0.96 |
| evidence_hit | 0.92 | 1.00 | +0.08 |
| field_exact | 0.00 | 0.77 | +0.77 |
| 生成时长（100 条） | 469 s | 608 s | +139 s |

微调后 per-event 准确率：`none` / `业绩` / `分红` / `合同` / `回购` / `并购` 均为 1.0，`股权` 0.9，`风险` 0.8，`增减持` 0.7，`其他` 0.5。最弱的是语义边界最模糊的 `其他` 与 `增减持`，后续可通过扩充这两类的边界样本、增加训练数据量改善。

机器可读结果见 [`results/results.json`](results/results.json)，解读见 [`results/README.md`](results/README.md)。

## 目录结构

```text
fin-announcement-event-json/
├── README.md
├── AI_POLICY.md
├── requirements.txt
├── notebook/
│   └── fin_announcement_event_json.ipynb
├── train/
│   ├── config.json
│   └── train_qlora.py
├── eval/
│   └── eval_json.py
├── data/
│   ├── README.md
│   └── sample.jsonl
└── results/
    ├── README.md
    └── results.json
```

## 快速开始

```bash
pip install -r requirements.txt
# 准备 train500.jsonl / test100.jsonl（格式见 data/README.md）
python train/train_qlora.py --train-file data/train500.jsonl --output-dir outputs/adapter_500_2ep
python eval/eval_json.py --adapter outputs/adapter_500_2ep --test-file data/test100.jsonl --output results/ft100.json
# 基线（不加载 adapter）
python eval/eval_json.py --test-file data/test100.jsonl --output results/baseline100.json
```

也可以直接打开 [`notebook/fin_announcement_event_json.ipynb`](notebook/fin_announcement_event_json.ipynb) 顺序运行。

## 经验与注意事项

1. **关 thinking 再比**：Ling-3.0-tiny 默认带 thinking，结构化抽取时应显式 `enable_thinking=False` 并在 prompt 中要求只输出 JSON，否则生成时长和解析失败率都会显著上升。
2. **completion-only loss**：只对 JSON 答案算 loss，避免模型把算力花在复述公告原文上；`key_numbers_f1` 从 0.02 提升到 0.98 主要来自这一对齐。
3. **evidence 必须可核查**：要求证据逐字来自原文，评测时做子串命中检查，能有效抑制编造数字。
4. **小数据先分层**：500 条训练、100 条测试都按事件类型分层，避免长尾类别在指标里被平均掉；per-event 表能直接指出弱类。
5. **bitsandbytes 可用性缓存**：若先 import transformers 后才安装 bitsandbytes，`is_bitsandbytes_available()` 可能仍为 False 并在 4-bit 加载时报错；安装后重启内核再加载模型。
6. **Adapter 不进 Git**：adapter 约 15.8 MiB，建议放 Kaggle Version / Hugging Face / Release，仓库只保留脚本、配置与结果。

## 局限

- 数据为合成公告，与真实公告的语言分布仍有差距；真实场景需用脱敏后的真实标注数据再验证。
- `其他` 类定义天然模糊，准确率最低；生产使用时建议对低置信样本转人工复核。
- 本 Recipe 只验证了 500 条 / 2 epoch 的小规模设置，扩大数据量与 epoch 的收益尚未在本 PR 中验证。
