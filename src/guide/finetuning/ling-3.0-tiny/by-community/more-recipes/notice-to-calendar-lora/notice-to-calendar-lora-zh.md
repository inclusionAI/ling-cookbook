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

- 感谢 [@123456789532](https://github.com/123456789532) 提供此微调用例。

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

# 中文群通知转日程 JSON 抽取：结合确定性日历表在 Colab 微调 Ling-3.0-tiny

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

在校园班级群、教务通知群或部门工作群中，活动安排常夹杂在口语开场白、临时改期说明和放假停课通知里（例如「原定本周四下午的编译原理答疑改到下周二 15:30-17:00」或「受台风影响原定周五晚迎新晚会暂停举办」）。如果完全依赖大模型做日历推算，小参数模型很容易在跨月、跨年或相对星期换算时算错 1 天或 7 天；而纯正则规则又难以区分「改期后的新时间」与「活动取消无需建日程」。

本参考教程在关闭思考模式（`enable_thinking=False`）下，基于单张 Google Colab NVIDIA L4（22 GB 显存）对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行原生 BF16 LoRA 微调，演示了一种「确定性代码查表 + 微调语义消歧」的工程分工方案：

- 由宿主脚本 [`common.py`](common.py) 根据通知发送时间 `reference_time` 确定性生成未来 14 天的「星期别名 -> ISO 日期」速查表附入提示词，把易错的日历心算转化为确定性查表，再由微调模型负责判断是否为有效日程、覆盖被作废的旧时间并抽取 7 字段标准 JSON。
- 对活动取消、日期待定、放假通知、赛后喜报等包含具体日期却不应写入日历的通知，稳定输出全空槽位的非日程结果，并在 [`time_check.py`](time_check.py) 中提供后置日期交叉核验。
- 在作者 150 条复核测试集与 26 条脱敏真实校园群通知盲测集上，日程正例起止时间双精确匹配率分别从零样本基座的 29.1% / 31.6%（3-shot 基座 59.1% / 57.9%）提升至 96.9% / 84.2%。在 56 题独立云端复测（26 条真实校园群通知 + 6 条留出 + 24 条跨年改期与取消负例）中，39 条正例起止时间双精确匹配率从基座的 46.2% 升至 87.2%（14 条新建跨年与改期正例达 100.0%），17 条非日程排除准确率从 82.4% 升至 94.1%。

![Ling-3.0-tiny 中文群通知转日程 JSON 抽取微调前后评测对比](../../../../../../resources/assets/notice-to-calendar-lora/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 作为社区参考教程（`more-recipes`），需要客观看到自由口语文本字段的指标边界：在 26 条真实校园口语群通知上，虽然起止时间与日程真假判定大幅提升，但像 `title` 与 `action_required` 这类开放文本槽位存在合法的截取粒度差异（例如标注为「编译原理答疑」与输出「编译原理课程答疑」），因此 7 字段字面完全一致率为 34.6%，更适合用字段级字符综合得分（基座 69.4% 提升至微调后 82.6%）衡量整体抽取质量。
- 推理时必须保持 `CALENDAR_STYLE="table"`（[`common.py`](common.py) 默认值），与发布的 `v1.1` LoRA 适配器训练输入格式一致；若关闭日历速查表，跨月与跨年相对星期的换算错误率会明显回升。
- [`time_check.py`](time_check.py) 仅对单日期明确通知做轻量一致性校验；遇到「每周三例会」「第 17 周周六」等周期性或教学周历表达时不会强行改写，接入生产日历系统前需绑定学校或企业自身的周历映射表。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数 7.9B、激活参数 1.3B（18 层 KDA 线性注意力 + 6 层 MLA 潜注意力 + 23 层 128 专家 MoE）。作者在 [`model_utils.py`](model_utils.py) 与 [`train/train_lora.py`](train/train_lora.py) 中完成了严谨的架构适配：

- 独立定位了 `Ling-3.0-tiny` 在默认 `sdpa` 全 1 注意力掩码下 MLA 层退化为双向注意力的现象，在加载模型时强制开启 `attn_implementation="eager"`，并在训练前自动运行 `assert_causal()` 扰动后缀 token 检验前缀 Logits 严格不变。
- 冻结全部 128 路路由专家与门控，在全部 18 层 KDA 与 6 层 MLA 共 102 个注意力投影模块上挂载原生 BF16 LoRA（`r=16, lora_alpha=32`，可训练参数 5,609,472，约 5.61M，权重包 19.79 MB），仅对助手 JSON 回复区间计算交叉熵损失。
- 训练与验证数据采用「规则骨架确定性计算金标日期 + 大模型多样化口语改写 + 实体零泄漏自动拦截（[`data/checks.py`](data/checks.py)）」流程构建，且训练/验证集与测试集的基准日期区间完全隔离。

公开模型与随仓数据资产如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 LoRA 权重包（19.79 MB） | [GitHub Release `v1.1` (`notice-to-calendar-lora`)](https://github.com/123456789532/notice-to-calendar-lora/releases/tag/v1.1) |
| 随仓训练与多维评测集 | [`data/train.jsonl`](data/train.jsonl)、[`data/test.jsonl`](data/test.jsonl)（150 条）、[`data/test_real.jsonl`](data/test_real.jsonl)（26 条真实校园群通知） |
| 因果掩码与损失对齐自检 | [`model_utils.py`](model_utils.py)、[`train/check_loss.py`](train/check_loss.py) |

+++

## 4. 设备要求

| 项目 | 作者原始训练与评测配置 |
| :--- | :--- |
| 训练显卡 | 单张 Google Colab NVIDIA L4（22.5 GB 显存，原生 BF16 LoRA，训练 195 步耗时约 2.3 小时） |
| 轻量推理显卡 | 单张免费 Colab T4（15 GB，4-bit NF4 加载约占 4.8 GB 显存）或 24 GB 显卡原生 BF16 推理（约占 15.6 GB 显存） |
| 软件环境 | Python 3.10+、PyTorch 2.4+、`transformers>=4.57.6`、`peft>=0.18.1`、`flash-linear-attention==0.4.2`（见 [`requirements.txt`](requirements.txt)） |

+++

## 5. 任务分析

### 附带 14 天日期速查表的跨年改期抽取示例

当基准发送时间为 `2026-12-28 10:00 (周一)` 时，[`common.py`](common.py) 会自动在用户输入顶部附上未来两周的确定性日期映射，再拼接群通知原文：

```text
Reference Time: 2026-12-28 10:00 (Monday)
Deterministic 14-Day Lookup Table:
  Mon this week / Today = 2026-12-28
  ...
  Thu this week = 2026-12-31
  ...
  Tue next week = 2027-01-05

Notice Text:
各位同学，原定本周四 14:00 的编译原理答疑改到下周二 15:30-17:00，地点换到曹光彪东楼 204，请大家带上实验报告。
```

在未经微调时，即使同样附带了这张 14 天速查表，基座模型在这个任务上仍经常提取出已被作废的原定时间 `2026-12-31 14:00` 或漏算结束时间。微调后的 LoRA 模型准确识别改期覆盖关系并查表跨年输出：

```json
{
  "is_event": true,
  "title": "编译原理答疑",
  "event_type": "academic",
  "start_time": "2027-01-05 15:30",
  "end_time": "2027-01-05 17:00",
  "location": "曹光彪东楼 204",
  "action_required": "带上实验报告"
}
```

### 配套源码目录结构

```text
notice-to-calendar-lora/
├── notice-to-calendar-lora-zh.ipynb   # Chinese compiled notebook
├── notice-to-calendar-lora.ipynb      # English compiled notebook
├── requirements.txt                   # Python dependencies
├── common.py                          # Schema, prompt builder & deterministic 14-day table generator
├── model_utils.py                     # Eager attention loader & assert_causal() verification probe
├── time_check.py                      # Post-inference conservative date consistency checker
├── infer.py                           # Built-in 6-scenario demo & custom notice CLI
├── data/
│   ├── time_rules.py                  # Deterministic relative-date & clock-time solver
│   ├── slots.py                       # Campus/office scenario slots & negative templates
│   ├── build_skeletons.py             # Disjoint anchor-date skeleton generator
│   ├── checks.py                      # Hallucinated venue/date leakage filter for paraphrases
│   ├── train.jsonl                    # Primary SFT training split
│   ├── train_extra.jsonl              # Targeted hard-negative & boundary supplement split
│   ├── val.jsonl                      # Validation split
│   ├── test.jsonl                     # 150-case human-reviewed benchmark split
│   ├── test_dates.jsonl               # Date-expression stress-test split
│   └── test_real.jsonl                # 26 anonymized real campus group notices
├── train/
│   ├── check_loss.py                  # Causal mask & completion-loss shift preflight check
│   └── train_lora.py                  # Native BF16 attention-only LoRA trainer
├── eval/
│   ├── run_inference.py               # Zero-shot Base, 3-shot Base, and LoRA batch runner
│   └── evaluate.py                    # Strict JSON, time exact match & field-score evaluator
└── results/
    ├── train_config.json              # Saved L4 training configuration
    ├── eval_summary.json              # Full Base (0-shot / 3-shot) vs LoRA evaluation metrics
    └── error_analysis.txt             # Categorized residual error breakdown
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/more-recipes/notice-to-calendar-lora/` 目录下执行。

### 步骤 1：在纯 CPU 环境运行评测器自检与数据完整性审计

无需 GPU 即可先运行 `eval/evaluate.py --self-test` 与 `data/audit.py`，验证 7 字段打分逻辑、14 天日期速查表生成以及数据集跨折零重叠约束：

```{code-cell} ipython3
%%bash
# Run zero-GPU evaluator unit self-tests and dataset split audit on CPU
python3 eval/evaluate.py --self-test
python3 data/audit.py
```

### 步骤 2：在 Colab L4（BF16）上运行因果掩码预检并启动 LoRA 微调

在 GPU 环境安装依赖后，先用 `train/check_loss.py` 验证 `eager` 注意力因果性与标签对齐，再启动 `train/train_lora.py`：

```{code-cell} ipython3
%%bash
# Optional on a fresh Colab GPU runtime: install dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Preflight check for eager causal attention and completion-only token alignment
# python3 train/check_loss.py

# Launch native BF16 LoRA training on a 22GB+ GPU (e.g., Colab L4)
# python3 train/train_lora.py --output-dir outputs/lora_v1_1
```

### 步骤 3：下载公开 v1.1 权重运行多场景推理演示与离线指标查看

`infer.py` 支持自动拉取或指定本地解压后的 `v1.1` 适配器目录，一次性对比相对日期、截止时间、跨年改期与活动取消等 6 类内置通知的抽取结果：

```{code-cell} ipython3
%%bash
# Download published v1.1 LoRA adapter and run the 6-case notice extraction demo on GPU
# curl -fL -o notice-lora-v1.1.tar.gz \
#   https://github.com/123456789532/notice-to-calendar-lora/releases/download/v1.1/adapter-v1.1.tar.gz
# mkdir -p adapter_v1_1 && tar -xzf notice-lora-v1.1.tar.gz -C adapter_v1_1
# python3 infer.py --adapter ./adapter_v1_1
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "eval_summary.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "more-recipes" / "notice-to-calendar-lora"
    if cand.exists():
        root = cand

summary = json.loads((root / "results" / "eval_summary.json").read_text(encoding="utf-8"))["modes"]
for mode in ("base_zeroshot", "base_fewshot", "lora"):
    if mode in summary:
        t = summary[mode]["test"]
        r = summary[mode]["test_real"]
        print(
            f"{mode:15s} | Test(150) Time-Both-EM: {t['time_both_em']:.1%} "
            f"| Real(26) Time-Both-EM: {r['time_both_em']:.1%}, Neg-Reject: {r['negative_rejection_rate']:.1%}"
        )
```

+++

## 7. 典型结果

### 56 题独立云端复测结果（26 真实校园群通知 + 6 留出 + 24 跨年改期与负例）

在独立 Colab T4 环境加载公开 `v1.1` 权重，在微调前后统一提供相同的 14 天日期速查表进行公平对比：

| 评测指标 | 微调前基座（含 14 天日期表） | 微调后（LoRA v1.1） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 严格 7 字段 JSON Schema 校验通过率（56 题） | 96.4% | 100.0% | +3.6 pp |
| 日程正例起止时间双精确匹配率（全量 39 条正例） | 46.2% | 87.2% | +41.0 pp |
| 全新改期、跨年与时长推算正例时间全对率（14 条） | 50.0% | 100.0% | +50.0 pp |
| 放假、取消、喜报等非日程排除准确率（17 条负例） | 82.4% | 94.1% | +11.7 pp |
| 26 条真实校园口语群通知 7 字段综合字符得分 | 69.4% | 82.6% | +13.2 pp |

### 作者三路基线对照结果（150 条测试集 + 26 条真实校园通知盲测集）

| 评测集与指标 | 零样本基座 | 3-Shot 基座 | 微调后 LoRA（v1.1） |
| :--- | :---: | :---: | :---: |
| 150 条复核测试集：起止时间双精确匹配率 | 29.1% | 59.1% | 96.9% |
| 150 条复核测试集：非日程负样本排除率 | 91.3% | 91.3% | 100.0% |
| 26 条真实校园群通知：起止时间双精确匹配率 | 31.6% | 57.9% | 84.2% |
| 26 条真实校园群通知：非日程负样本排除率 | 57.1% | 42.9% | 100.0% |

+++

## 8. 常见问题与进阶方向

### 15 GB 免费 Colab T4 适配方案

1. 在免费 T4（15 GB）上运行推理与 QLoRA 训练
   - 公开的 `v1.1` BF16 LoRA 适配器可直接挂载在 4-bit NF4 量化的 `Ling-3.0-tiny` 基座上推理（显存占用约 4.8 GB，56 题复测即在此配置下完成）。
   - 若在单张 T4 上从头训练，可在 `model_utils.py` 中启用 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)` 并配合梯度检查点，峰值显存可压至 9 GB 以内。

### 常见报错排查与进阶方向

- 超过两周的远期相对时间（如「下下周三」）：当前 `common.py` 默认生成 14 天速查表；若业务通知常跨 3 至 4 周，可将速查表窗口扩展为 28 天而无需重训模型。
- 单条长通知内包含多场并列子活动：当前 Schema 定义为单事件抽取；面对竞赛日程表或学术会议多议程通知，建议将输出结构扩展为 `events: list[Event]` 数组并用真实多议程通知扩充微调样本。
