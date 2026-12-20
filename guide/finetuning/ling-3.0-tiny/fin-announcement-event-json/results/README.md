# 结果解读（train500 / test100）

机器可读数据见 [`results.json`](results.json)。基线与 QLoRA 微调使用相同 prompt 与解码：`enable_thinking=False`、贪心、`max_new_tokens=512`、批大小 8。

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

训练：500 条分层（50 条/类）、2 epoch、126 步、batch 8、lr 1e-4 OneCycle，Kaggle T4 单卡 3148 s，adapter 16,534,296 字节。

## 解读

- 基线本身 JSON 合法率已达 1.00，说明关 thinking + 强约束 prompt 足以保证格式；微调的主要收益在**字段内容**而非格式。
- `key_numbers_f1` 从 0.02 到 0.98：基线几乎不按要求回填数字数组，completion-only 微调后模型学会逐项抄录原文数字。
- `field_exact` 从 0 到 0.77：100 条里 77 条全部字段与标注完全一致。
- per-event：`none`、`业绩`、`分红`、`合同`、`回购`、`并购` 均为 1.0；`股权` 0.9、`风险` 0.8、`增减持` 0.7、`其他` 0.5。弱类集中在定义边界模糊的类别。
- 代价：微调模型生成更长、更完整的 JSON，100 条生成时长从 469 s 增至 608 s。

## 局限

合成数据与真实公告分布仍有差距；本结果只代表 500 条 / 2 epoch 小规模设置，不外推到真实公告准确率。
