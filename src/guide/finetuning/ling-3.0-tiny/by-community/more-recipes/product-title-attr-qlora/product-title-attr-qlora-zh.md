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

- 感谢 [@startover666](https://github.com/startover666) 提供此微调用例。

Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://opensource.org/licenses/MIT

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

+++

# 中文商品标题属性抽取：单卡 T4 QLoRA 微调 Ling-3.0-tiny（附开放品牌泛化边界分析）

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI"><img src="https://img.shields.io/badge/Hugging_Face-inclusionAI-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" /></a>
  </td>
  <td>
    <a target="_blank" href="https://www.modelscope.cn/organization/inclusionAI"><img src="https://img.shields.io/badge/ModelScope-inclusionAI-624AFF?style=flat-square&logo=modelscope" alt="ModelScope" /></a>
  </td>
</table>

<br><br>

+++

## 1. 这个任务会做什么

在电商商品库治理中，第三方商家上架的中文商品标题通常把品类、品牌、型号、容量尺码与大量促销噪音词（如「百亿补贴」「顺丰速发」「七夕礼盒装」）揉在一段无分隔短文本里，且规格单位写法混乱（例如 `16+512G`、`250mlx12盒`、`1.5P`）。属性抽取模型需要按品类 Schema 提取对应属性槽位、剥离营销词，并将容量、功率、尺寸统一规范化为标准单位（如 `16GB`、`512GB`、`1.5匹`）。

本参考教程在单张免费 Kaggle / Colab NVIDIA T4（16 GB）上对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行 4-bit NF4 QLoRA 微调，并配套提供了同词表合成测试集与真实开放电商陌生品牌测试集的双分布对照：

- 模型在关闭思考模式（`enable_thinking=False`）下直接输出紧凑单行 JSON，在作者 400 条合成测试集上，Schema 合规率从基座的 82.75% 提升至 100.00%，单字段微平均 F1 从 65.70% 升至 98.85%，整条记录全部属性一致率从 4.75% 升至 91.25%。
- 在 55 题双分布独立云端复测中，25 道同词表合成题的整条记录全部属性一致率从 44.0% 提升至 96.0%（属性微 F1 从 88.2% 升至 99.7%）；而在随仓新增的 30 道真实淘宝京东未见品牌商品标题（[`data/test_open_brand_ood_30.jsonl`](data/test_open_brand_ood_30.jsonl)）上，虽然陌生品牌识别准确率仍从 83.3% 提升至 93.3%、属性微 F1 从 74.4% 升至 79.8%，但整条记录全部属性一致率回落至 20.0%（基座 13.3%），直观揭示了固定字典模板合成数据在面对真实长尾色号与复合包装规格时的泛化边界。

![Ling-3.0-tiny 中文商品标题属性抽取同词表与开放品牌双分布评测对比](../../../../../../resources/assets/product-title-attr-qlora/evaluation-before-after-zh.png)

+++

## 2. 注意事项（合成词表评估陷阱与架构补丁说明）

- 警惕「仅按完整元组去重的封闭词表合成测试」高估真实线上表现：[`data/build_dataset.py`](data/build_dataset.py) 虽然保证了训练、验证、测试三折的完整属性组合元组哈希互不重复，但每个品类仅从 15 至 22 个固定品牌词和 15 个基础颜色词（如「白色」「黑色」「豆沙色」）中采样拼接。一旦遇到真实电商标题中的营销色号（如 `#1966无法复刻红棕`）或跨槽位复合套装规格，固定字典训练出的模型容易截断长尾色号。评估抽取类微调时，务必像本教程 [`data/test_open_brand_ood_30.jsonl`](data/test_open_brand_ood_30.jsonl) 一样准备一组词表零交集的真实标题盲测集。
- 合入清洗时我们已在 [`train/train_qlora.py`](train/train_qlora.py)、[`eval/evaluate_attr.py`](eval/evaluate_attr.py) 与 [`infer.py`](infer.py) 的 `AutoModelForCausalLM.from_pretrained` 中统一补齐了 `attn_implementation="eager"`，防止无填充单条推理时 MLA 层掩码退化；若在无 Triton 支持的老架构 T4 镜像上运行训练，可进一步引入同级目录 [`../cve-triage-qlora/torch_kda.py`](../cve-triage-qlora/torch_kda.py) 作为纯 PyTorch KDA 回退算子。

+++

## 3. 模型与微调框架介绍

本教程使用 `Transformers + PEFT + bitsandbytes` 在 4-bit NF4 双重量化基座上训练轻量适配器：

- 指定 `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`，在 `Ling-3.0-tiny` 上实际挂载于全部 18 层 KDA 线性注意力层（共 72 个模块，`r=8, lora_alpha=16, lora_dropout=0.05`），可训练参数 2,064,384（约 2.06M，权重文件 8.08 MB），6 层 MLA 与全部 128 路 MoE 专家保持冻结。
- 训练序列将系统提示词与商品标题前缀的 `labels` 全部置为 `-100`，仅对助手输出的 JSON 字符串与 `<|role_end|>` 结束符计算损失。

公开权重与数据资产汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 QLoRA 权重仓（8.08 MB） | [startover666/ling-3.0-tiny-product-title-attr-qlora-adapter](https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter) |
| 合成数据构建器与统计摘要 | [`data/build_dataset.py`](data/build_dataset.py)、[`data/dataset_stats.json`](data/dataset_stats.json) |
| 双分布对照测试集 | [`data/test.jsonl`](data/test.jsonl)（400 条同词表合成）、[`data/test_open_brand_ood_30.jsonl`](data/test_open_brand_ood_30.jsonl)（30 条真实陌生品牌） |

+++

## 4. 设备要求

| 项目 | 作者原始训练与推理配置 |
| :--- | :--- |
| 训练显卡 | 单张免费 Kaggle / Colab NVIDIA Tesla T4（16 GB 显存，4-bit NF4，峰值显存约 13.22 GB；2,000 条样本训练 3 轮在 T4 上约需 8.3 小时，在单张 L4 / RTX 4090 上约 35 分钟） |
| 推理显卡 | 任意 ≥ 8 GB 显存的 NVIDIA 显卡，4-bit NF4 加载占约 4.6 GB 显存 |
| 软件环境 | Python 3.10+、PyTorch 2.4+、`transformers>=4.57.6`、`peft>=0.18.1`、`bitsandbytes>=0.45.0`（见 [`requirements.txt`](requirements.txt)） |

+++

## 5. 任务分析

### 单位规范化收益与真实长尾色号边界对照

常规数码商品标题中，微调模型能可靠剥离「官方正品」「长续航」等促销噪音并将简写 `16+512G` 规范化为标准单位：

```text
Input Title:
【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机

Base Output (leaves shorthand G unnormalized):
{"品类":"手机","品牌":"小米","型号":"Redmi K80","运行内存":"16G","存储容量":"512G","颜色":"白色"}

Fine-Tuned QLoRA Output (unit-normalized):
{"品类":"手机","品牌":"小米","型号":"Redmi K80","运行内存":"16GB","存储容量":"512GB","颜色":"白色"}
```

而在真实开放美妆标题 `YSL圣罗兰小金条细管口红 #1966无法复刻红棕 哑光显白 2.2g 七夕礼盒装` 上，微调模型能够准确抽取出训练从未见过的品牌 `YSL圣罗兰`、质地 `哑光` 与净含量 `2.2g`，但因合成模板中的颜色词仅包含基础色名，模型将色号槽位截断为 `"红棕"` 而漏掉了 `#1966` 编号。

### 配套源码目录结构

```text
product-title-attr-qlora/
├── product-title-attr-qlora-zh.ipynb   # Chinese compiled notebook
├── product-title-attr-qlora.ipynb      # English compiled notebook
├── requirements.txt                    # Python package dependencies
├── infer.py                            # 5-category demo & custom title GPU CLI
├── data/
│   ├── build_dataset.py                # Deterministic multi-category synthetic title builder
│   ├── dataset_stats.json              # Category & split counts
│   ├── val.jsonl                       # 250 validation records
│   ├── test.jsonl                      # 400 in-vocabulary synthetic test records
│   └── test_open_brand_ood_30.jsonl    # 30 real e-commerce titles with unseen brands & shades
├── train/
│   └── train_qlora.py                  # Single-GPU 4-bit NF4 completion-only QLoRA trainer
├── eval/
│   └── evaluate_attr.py                # Schema, attribute Micro-F1 & record exact-match scorer
└── results/
    └── eval_results.json               # Archived 400-case Base vs QLoRA evaluation output
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/more-recipes/product-title-attr-qlora/` 目录下执行。

### 步骤 1：在 CPU 上确定性重建 2,000 条训练集并查看归档指标

为保持仓库精简，`data/train.jsonl` 由脚本现场生成，在任意 CPU 环境运行 `data/build_dataset.py` 即可在 1 秒内重建：

```{code-cell} ipython3
%%bash
# Deterministically rebuild data/train.jsonl (2,000 samples) on CPU
python3 data/build_dataset.py
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_results.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "more-recipes" / "product-title-attr-qlora"
    if cand.exists():
        root = cand

res = json.loads((root / "results" / "eval_results.json").read_text(encoding="utf-8"))
for key in ("base_metrics", "qlora_metrics", "base", "qlora"):
    if key in res and isinstance(res[key], dict):
        m = res[key].get("overall", res[key])
        if "micro_f1" in str(m):
            print(key, {k: m[k] for k in list(m)[:6]})
```

### 步骤 2：在单张 GPU 上启动 4-bit QLoRA 微调

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU instance: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Launch single-GPU 4-bit QLoRA training (use --batch-size 4 --grad-accum 4 on 24GB L4/4090)
# python3 train/train_qlora.py --train-file data/train.jsonl --val-file data/val.jsonl --output-dir runs/ling/adapter
```

### 步骤 3：拉取公开适配器同时评测同词表测试集与 30 题真实陌生品牌集

```{code-cell} ipython3
%%bash
# Clone the published 8.08 MB QLoRA adapter and run both in-vocab and real unseen-brand evaluations
# git clone --depth 1 https://github.com/startover666/ling-3.0-tiny-product-title-attr-qlora-adapter.git ./published_adapter
# python3 infer.py --adapter ./published_adapter
# python3 eval/evaluate_attr.py --adapter ./published_adapter --test-file data/test_open_brand_ood_30.jsonl
```

+++

## 7. 典型结果

### 55 题双分布独立云端复测结果（同词表合成 25 题 vs 真实未见品牌 30 题）

| 评测子集与指标 | 微调前基座（4-bit NF4） | 微调后（QLoRA r=8） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 同词表合成集（25 题）：整条记录全部属性一致率 | 44.0% | 96.0% | +52.0 pp |
| 同词表合成集（25 题）：单属性微平均 F1 | 88.2% | 99.7% | +11.5 pp |
| 真实未见品牌集（30 题）：严格 Schema 合规率 | 90.0% | 100.0% | +10.0 pp |
| 真实未见品牌集（30 题）：陌生品牌名抽取准确率 | 83.3% | 93.3% | +10.0 pp |
| 真实未见品牌集（30 题）：单属性微平均 F1 | 74.4% | 79.8% | +5.4 pp |
| 真实未见品牌集（30 题）：整条记录全部属性一致率 | 13.3% | 20.0% | +6.7 pp |

+++

## 8. 常见问题与进阶方向

### 缩短 T4 训练耗时与提升真实电商泛化的具体方案

1. 将单卡 T4 训练耗时从 8.3 小时压缩至 1.5 小时以内
   - 原脚本将 `--max-length` 设为了 `896` 且未使用按需 `lm_head` 切片投影；由于商品标题加单行 JSON 总长普遍在 `380` tokens 以内，将 `--max-length` 降至 `448` 并复用 [`../../python-traceback-diagnosis/scripts/common.py`](../../python-traceback-diagnosis/scripts/common.py) 中的 `patch_ling3_fast_lm_head`，即可大幅减少 15.7 万词表投影显存与计算开销。
2. 提升开放长尾属性泛化率的数据改进配方
   - 不要仅用固定小字典做笛卡尔积拼接：从真实电商公用语料（如 MUGE / OpenBG500 商品标题）采样 1,000 至 2,000 条包含 `#色号+营销名`、`多件组合装（250ml*12盒*2箱）`、中英混排型号的真实标题，经大模型初标加规则单位校验构建训练集，并严格按「品牌零交集」切分验证集与测试集。
