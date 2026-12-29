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

- 感谢 [@0iostream](https://github.com/0iostream) 提供此微调用例。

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

# 高速关系判别模型（材料科学测量链接）：末层轻量 QLoRA 单前向微调 Ling-3.0-tiny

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

在英文材料科学文献结构化抽取中，单句里常常同时出现多组测量方法（`Measurement`）、物理属性（`Property`）与带单位的实验读数（`Value`），例如在同一句话中既记录了基底环境温度 `450 K`，又用 `respectively` 并列给出了屈服强度 `410 MPa` 与抗拉强度 `565 MPa`。当实体位置已知、需要判定任意两个实体之间是否成立有向测量关系（`propertyValue`、`measuresProperty`、`conditionProperty`）时，若采用逐条生成 JSON 字符串的自回归范式，每次判断都要经历几十步解码，既拖慢批量文献处理吞吐，又容易在同句多数值竞争时张冠李戴。

本教程展示了一种极低开销、零自回归解码的「单前向判别模型（Decision Model）」微调范式，在关闭思考模式（`enable_thinking=False`）下对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 做末层轻量 QLoRA 微调：

- 将句内每个类型合法的候选实体对构造为单步二元探针，不调用 `model.generate()`，仅执行一次前向传播读取下一词元位置上选项 `'A'`（存在该有向关系）与 `'B'`（不存在该关系）的原始 Logit 差值 `delta = logit('A') - logit('B')`，当 `delta > 0` 时判定连边。
- 彻底冻结 4-bit 量化基座的前 23 层（层 0 至层 22），仅在最后一层（第 23 层 MLA 潜注意力层）的 6 个注意力投影上挂载 `r=8` 的 LoRA，可训练参数仅 135,808（约 13.6 万，权重文件仅 0.52 MB）；训练前可一次性提取前 23 层隐藏态缓存，使单轮 10,504 次判断的训练只需更新末层注意力加线性头。
- 在按论文严格隔离的公开材料科学基准 [MuLMS](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS) 留出测试集（7 篇论文、241 句、1,795 次二元判断）上，三类有向关系整体严格微平均 F1 从基座的 61.83%（阈值校准后 64.03%）提升至 79.28%（3 随机种子均值 79.68%，缓存与完整前向仅差 2/1,795 次判定）。在 36 句共 177 次判定的独立云端复测（含 124 次官方测试集判定与 53 次全新 `respectively` 多属性交叉及条件/结果消歧判定）中，整体边 F1 从 71.6% 升至 88.1%，新建多属性合成句边 F1 从 78.4% 升至 98.0%。

![Ling-3.0-tiny 材料科学测量关系单前向判别模型微调前后评测对比](../../../../../resources/assets/mulms-measurement-linking/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 本教程聚焦于「已知句内实体字符跨度与实体类别后的有向关系链接（Relation Linking）」，不包含前置命名实体识别（NER）与跨句指代消解；接入完整文献抽取流水线时，上游实体边界漏召回会直接影响端到端三元组召回率。
- 在同句距离很近、句法模式固定的纯数值配对子任务（`propertyValue`）上，作者同步评测的纯 CPU 词袋加相对距离特征逻辑回归基线（`logit`）已经能达到 79.91% F1（略高于末层 LoRA 的 78.48%）；末层 LoRA 的主要增益集中在需要理解远距离语义角色与实验从句的 `measuresProperty` 与 `conditionProperty`（三类综合微 F1 79.28% 对比逻辑回归 73.23%）。实际选型时应始终保留轻量特征基线作客观对照。
- 磁盘缓存训练利用了「前 23 层完全冻结、仅第 23 层带可训练参数」的结构特性；若你后续将 LoRA 扩展到中间层（如第 12 至 22 层），则不能再复用静态第 23 层输入缓存，需改回完整模型前向传播。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 的第 23 层（最后一层）为 MLA 潜注意力 + MoE 层。[`attention.py`](attention.py)、[`extract.py`](extract.py) 与 [`train.py`](train.py) 利用这一层结构实现了紧凑的单位置二元交叉熵微调：

- 仅在第 23 层 MLA 注意力的 6 个线性投影（`q_a_proj` `1536->256`、`q_b_proj` `256->3072`、`kv_a_proj_with_mqa` `1536->576`、`kv_b_proj` `512->4096`、`g_proj` `1536->16`、`dense` `2048->1536`）挂载 `r=8, alpha=16` 的 LoRA。参数量精确等于 `8 * [(1536+256) + (256+3072) + (1536+576) + (512+4096) + (1536+16) + (2048+1536)] = 135,808`，不触碰任何 MoE 路由专家或门控。
- 损失函数直接对末尾预测位上的 `delta = logit('A') - logit('B')` 计算带同句候选数平方根倒数加权的二元逻辑斯谛交叉熵，并在训练完成后通过 `evaluate_adapter.py` 将保存的 `0.52 MB` 适配器重新挂回完整 24 层模型做端到端一致性核验（1,795 次测试判定中完整前向与缓存评测一致率达 99.89%）。
- 语料全部来自公开真实材料科学论文集 `timo-pierre-schrader/MuLMS`（50 篇涵盖超级电容器、燃料电池、太阳能电池、固态电池等 7 个子领域的论文），按文档严格切分为 36 篇训练（10,504 次判断）、7 篇验证（去重后 290 句）与 7 篇测试（241 句、1,795 次判断）。

公开模型、数据集与复现配置汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 末层 LoRA 权重包（0.52 MB） | [GitHub Release `mulms-v1.0.0`](https://github.com/0iostream/ling-cookbook/releases/tag/mulms-v1.0.0) |
| 原始公开材料科学论文数据集 | [timo-pierre-schrader/MuLMS (Hugging Face Datasets)](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS) |
| 训练配方与全部离线核验结果 | [`recipe.json`](recipe.json)、[`results/`](results/)、[`verify_results.py`](verify_results.py) |

+++

## 4. 设备要求

| 项目 | 作者原始实验配置 |
| :--- | :--- |
| 训练与特征提取显卡 | 单张 NVIDIA RTX 5070 Ti（16 GB 显存，4-bit NF4 冻结前 23 层；提取阶段峰值显存 7.85 GiB，末层训练阶段峰值显存仅 6.24 GiB） |
| 推理显卡与云端兼容 | 单张免费 Colab / Kaggle T4（15 GB）或任意 ≥ 8 GB 显存的消费级 NVIDIA 显卡均可直接运行完整 24 层单前向打分 |
| 磁盘与耗时参考 | 前 23 层隐藏态缓存约占 10 GB 本地磁盘；末层 LoRA 训练单轮仅需数分钟，纯 CPU 离线复核全部统计结果仅需 2 秒 |
| 软件环境 | Python 3.11+、PyTorch 2.6+、`transformers==4.57.6`、`peft==0.18.1`、`bitsandbytes>=0.45.0`（完整锁定版本见 [`requirements-linux-py311-cu130.txt`](requirements-linux-py311-cu130.txt)） |

+++

## 5. 任务分析

### 单步 A/B Logit 差值判定示例

以下面包含 `respectively` 顺序配对的句子为例，句中标出了 2 个属性与 2 个测量值，共产生 4 个 `propertyValue` 候选对：

```text
Sentence:
The length and width of the electrode strip were 18 mm and 4 mm, respectively.

Marked Entities (0-based character spans):
[0] Property [4, 10):  "length"
[1] Property [15, 20): "width"
[2] Value    [49, 54): "18 mm"
[3] Value    [59, 63): "4 mm"
```

如果按字符距离最近原则连边，会把 `width` 错连给紧挨着的 `18 mm`（困难负例）。对第 3 个候选探针 `propertyValue(width -> 18 mm)`，模型只做一次前向传播比较 `'A'` 与 `'B'` 的 Logit：

- 未微调基座在相近单位与短距离吸引下给出 `logit('A') - logit('B') > 0`（误连错报）；
- 微调后的末层 LoRA 结合 `respectively` 的位置对应关系给出显著负分差 `delta < 0`（拒绝 `18 mm`），并在第 4 个探针 `propertyValue(width -> 4 mm)` 上给出显著正分差 `delta > 0`。

### 配套源码目录结构

```text
mulms-measurement-linking/
├── mulms-measurement-linking-zh.ipynb  # Chinese compiled notebook
├── mulms-measurement-linking.ipynb     # English compiled notebook
├── requirements-linux-py311-cu130.txt  # Locked GPU software environment
├── recipe.json                         # Hyperparameters (Layer-23 MLA r=8, lr=4.5e-4, batch=32)
├── run.sh                              # Staged offline CPU & GPU pipeline runner
├── corpus.py                           # MuLMS BRAT/Parquet parser & binary probe constructor
├── download.py                         # SHA-256-verified base model downloader
├── ling.py                             # Pinned Ling-3.0-tiny loader (eager attention, 4-bit NF4)
├── attention.py                        # Layer-23 MLA LoRA module & single-query forward pass
├── extract.py                          # Frozen Layer 0..22 prefix state extractor
├── train.py                            # Sqrt-weighted binary logit-margin trainer
├── evaluate_adapter.py                 # Full 24-layer direct forward verification against cache
├── baselines.py                        # Nearest-distance & regularized logistic regression baselines
├── infer.py                            # Single-forward relation linking CLI on JSONL sentences
├── tests.py                            # Zero-GPU unit tests for spans, metrics, and loss math
└── results/                            # Complete reproducible audit logs, ablations & examples
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/mulms-measurement-linking/` 目录下执行。

### 步骤 1：在纯 CPU 上校验参数量公式、单前向分差示例与完整测试集严格 F1

无需 GPU 或下载权重，直接运行单元测试 `tests.py`，并用 Python 标准库核对 `results/` 中保存的末层 LoRA 参数量（135,808）、`respectively` 示例句分差以及 7 篇测试论文上 4 种方法的严格微平均 F1：

```{code-cell} ipython3
%%bash
# Run zero-GPU unit tests covering entity span indexing, binary cross-entropy, and strict edge F1
python3 tests.py
```

```{code-cell} ipython3
import json
import math
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "test_tuned.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "mulms-measurement-linking"
    if cand.exists():
        root = cand

# 1. Verify exact Layer-23 MLA LoRA parameter count: sum of r * (in_features + out_features)
dims = [(1536, 256), (256, 3072), (1536, 576), (512, 4096), (1536, 16), (2048, 1536)]
history = json.loads((root / "results" / "history.json").read_text(encoding="utf-8"))["tuned"]
rank = history["config"]["rank"]
trainable_params = sum(rank * (m + n) for m, n in dims)
assert trainable_params == history["trainable"] == 135808
print(f"Verified Layer-23 MLA r={rank} trainable parameters: {trainable_params:,} (~0.52 MB)")

# 2. Recompute strict micro-F1 across all 1,795 test decisions (7 held-out papers)
for tag in ("base", "calibrated", "logit", "tuned"):
    m = json.loads((root / "results" / f"test_{tag}.json").read_text(encoding="utf-8"))["metrics"]
    a = m["all"]
    f1 = 2 * a["tp"] / (2 * a["tp"] + a["fp"] + a["fn"])
    assert math.isclose(f1, a["f1"], abs_tol=1e-7)
    print(
        f"{tag:12s} | Overall Edge F1: {f1:.2%} "
        f"| propertyValue: {m['propertyValue']['f1']:.2%} "
        f"| measuresProperty: {m['measuresProperty']['f1']:.2%} "
        f"| conditionProperty: {m['conditionProperty']['f1']:.2%}"
    )
```

### 步骤 2：在单张 16 GB GPU 上提取前 23 层缓存并训练末层 QLoRA

准备好 MuLMS 原始语料与 `Ling-3.0-tiny` 基座权重后，按 `run.sh` 阶段依次完成数据编码、前 23 层状态提取与末层 LoRA 训练：

```{code-cell} ipython3
%%bash
# Optional on a GPU workstation: download base model, extract frozen Layer 0..22 states, and fit Layer-23 LoRA
# python3 download.py --model Ling-3.0-tiny
# bash run.sh prepare
# bash run.sh extract
# bash run.sh fit
```

### 步骤 3：下载公开 0.52 MB 适配器运行完整 24 层单前向推理与一致性复核

从 GitHub Release 下载 `mulms-v1.0.0` 适配器权重后，直接挂回完整 24 层 `Ling-3.0-tiny` 运行 `infer.py` 或 `evaluate_adapter.py`，无需依赖训练期缓存即可对新句子做高速单前向关系抽取：

```{code-cell} ipython3
%%bash
# Download the 0.52 MB Layer-23 LoRA adapter and run full 24-layer single-forward inference on GPU
# curl -fL -o mulms-adapter.tar.gz \
#   https://github.com/0iostream/ling-cookbook/releases/download/mulms-v1.0.0/mulms-layer23-lora-v1.0.0.tar.gz
# mkdir -p adapter && tar -xzf mulms-adapter.tar.gz -C adapter
# python3 infer.py --model inclusionAI/Ling-3.0-tiny --adapter ./adapter --input examples.jsonl --out runs/pred.jsonl
```

+++

## 7. 典型结果

### 36 句 177 次判定独立云端复测结果（官方测试抽样 + 全新多属性交叉合成句）

在独立 Colab T4 环境加载公开 `0.52 MB` 末层权重，直接运行完整 24 层单前向 `logit('A') - logit('B')` 打分（零解码），测试 124 次官方留出论文判定与 53 次专门构造的多属性 `respectively` 顺序对应及实验条件/实测结果消歧判定：

| 评测指标 | 微调前基座（单前向 A/B 分差） | 微调后（第 23 层 MLA QLoRA） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 全量 177 次有向关系判定边 F1（36 句） | 71.6% | 88.1% | +16.5 pp |
| 官方 MuLMS 留出测试集抽样边 F1（124 次判定） | 68.8% | 83.8% | +15.0 pp |
| 全新多属性 `respectively` 与条件消歧边 F1（53 次判定） | 78.4% | 98.0% | +19.6 pp |
| 全量二元判定精确率 Precision（177 次判定） | 66.7% | 89.2% | +22.5 pp |
| 全量二元判定召回率 Recall（177 次判定） | 77.3% | 87.1% | +9.8 pp |

### 作者全量 MuLMS 测试集对比与同值竞争负例消融（7 篇论文，1,795 次判断）

| 方法（7 篇测试论文，644 条金标有向边） | 整体严格微 F1 | `propertyValue` F1 | `conditionProperty` F1 | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| 未微调基座 `Ling-3.0-tiny`（默认 0 阈值） | 61.83% | 69.28% | 45.10% | 同句多数值交叉误连率高 |
| 未微调基座 + 验证集最优分差阈值校准 | 64.03% | 71.15% | 48.04% | 仅平移偏置无法消除顺序错配 |
| 纯 CPU 词袋 + 相对布局逻辑回归基线（`logit`） | 73.23% | 79.91% | 55.47% | 强局部特征基线，远距离条件从句偏弱 |
| 第 23 层 MLA QLoRA（完整 24 层直接前向 `direct`） | 79.28% | 78.48% | 68.97% | 仅 0.52 MB 权重，与缓存评测一致率 99.89% |

在同值竞争负例消融实验（3 随机种子）中，保留全部同值竞争负例训练时竞争错连率为 `14.18% ± 0.96%`；若在保持训练样本总量不变的前提下专门删去同值竞争负例（`no_competitors`），竞争错连率会恶化翻倍至 `36.42% ± 1.65%`（随机删等量普通负例仅升至 `15.35%`），验证了句内竞争负例对抑制张冠李戴的关键作用。

+++

## 8. 常见问题与进阶方向

### 轻量级设备适配与多候选共享前缀加速

1. 在 8 GB 消费级显卡或免费 T4 上直接运行高吞吐推理
   - 由于适配器仅有 135,808 个参数（0.52 MB）且完全无需 `generate()` 自回归解码，4-bit NF4 加载基座后单张 8 GB 显卡即可批量并发计算 `logit('A') - logit('B')`，吞吐量比生成 JSON 字符串高出一个数量级以上。
2. 同句多候选共享前缀 KV 缓存与跨层扩展
   - 同一句话的多个候选对共享相同的句子文本前缀，线上批量推理可将原句放在前部共享 KV Cache，仅对末尾不同候选端点探针做短序列并行打分。
   - 若在更复杂的跨句关系抽取中单层容量触顶，可将相同单步 A/B Logit 交叉熵训练目标扩展到顶部 4 至 8 层（此时关闭静态磁盘缓存，改用常规 4-bit QLoRA 前向反传即可）。

### 常见报错排查

- 候选词元 `'A'` / `'B'` ID 取错导致分差失效：不同分词器中带前导空格的 `' A'` 与无空格 `'A'` 对应不同 token ID；请统一复用 `ling.py` 与 `scoring.py` 中与官方聊天模板 `add_generation_prompt=True` 对齐的词元校验函数。
- 完整前向与缓存分数偏差偏大：确认加载基座时开启了 `attn_implementation="eager"` 并固定相同的 4-bit NF4 双重量化配置。
