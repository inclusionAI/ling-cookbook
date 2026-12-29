---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

- 感谢 [@a1643859813](https://github.com/a1643859813) 提供此微调用例（对应 Issue #11）。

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

# 基于单卡 NVIDIA A10 原生 BF16 LoRA 微调 Ling-3.0-tiny：医疗 Agent 双阶段意图路由与安全护栏

[English Version](medical-agent-router-guard.ipynb)

本指南演示如何在单张 **NVIDIA A10（24GB，魔搭免费实例）** 上，将轻量级稀疏 MoE 模型 **`inclusionAI/Ling-3.0-tiny`**（`7,893,389,856` 总参数 / ~1.3B 激活参数）微调为医疗多 Agent 系统的**低延迟（`enable_thinking=False`）、严格单行 JSON 输出**双阶段决策组件：

1. **前置阶段（`stage = "pre"`）**：完成 6 类医疗意图路由（`medical_qa`、`symptom_collection`、`risk_triage`、`medication_info`、`non_medical`、`fallback`）与急危重症 / 自伤 / 诱导绕过安全拦截。
2. **后置阶段（`stage = "post"`）**：审查 Agent 草稿回复，拦截违规确诊（`definitive_diagnosis`）、个性化开方（`personalized_prescription`）、不安全调药/停药（`unsafe_medication_adjustment`）、淡化高危风险（`risk_downplayed`）、无依据编造（`ungrounded_claim`）与空回复（`empty_answer`）。

> **医疗安全免责声明**：本模型仅用于医疗多 Agent 系统研究与工程教学，不构成临床医疗器械，不能替代执业医师诊疗，生产环境必须配合规则引擎与人工兜底。

+++

## 1. 已有方案参考来源与个人实际贡献边界

为保持开源归属透明，明确区分复用的社区基础设施与本项目独立贡献：

- **复用的仓库已有方案**：
  - `train/fused_moe_patch.py`（`FusedMoE` 3D 连续 buffer + `torch._grouped_mm` 算子融合、`Masked LM Head` 仅对 `shift_labels != -100` 监督 token 投影）与 234 模块 Surgical MoE LoRA（162 个 KDA/MLA 注意力 + 69 个共享专家 + 3 个 Layer-0 Dense，严格冻结 23×128 路由专家与门控）复用并适配自本仓库已有实践（[@loulanrevo](https://github.com/loulanrevo) PR #28、[@yaodong-shen](https://github.com/yaodong-shen) PR #32）。
- **本项目独立贡献**：
  1. **医疗双阶段统一决策任务与 Schema 设计**：单模型双阶段同时承接 6 类医疗意图路由与前后置安全护栏（`data/prompts.py`）。
  2. **数据工程与多口径评测体系**：基于开源华佗中文医疗问句与程序化对抗/难负例构建 986/159 训练集；统一对齐 **135 题历史留出集**、**123 题去重过滤回归集**与 **120 题 8 维度独立 OOD 集**，并建立表面字面隔离审计（0 完全重复、3-gram Jaccard 隔离）。
  3. **机制审计与优化等价性验证**：修复 `train_lora.py` 在 `FusedMoE` 补丁后误算总参分母导致的可训练占比偏差（`1.13% → 0.1370%`）；修复 `transformers==4.57.6` 下 `token_type_ids` 传入 `generate()` 报错；编写 `tests/verify_optimizations.py` 验证前向/Loss/梯度数值等价与 A10 单步微基准。
  4. **系统消融与受控部署基准**：完成 A–F 消融（重点对比 Base vs 优化 Few-shot Prompt vs Surgical LoRA、Shared Experts 贡献及困难负例消融 F 失败归因）、30 题通用指令初筛、统一预热 Base/Unmerged/Merged 延迟复测与 vLLM 兼容性探测。
  5. **端到端可复现工程**：提供 `prepare.py`（SHA-256 资产校验）与 `test_recipe.py`（12 项 CPU 契约单测），支持全新 clone 直接验证。

+++

## 2. 数据来源、许可与评测口径统一说明

### 2.1 许可与数据来源
- **本 Recipe 代码、合成数据与评测脚本**：MIT License（与 `inclusionAI/ling-cookbook` 保持一致）。
- **底座模型 `inclusionAI/Ling-3.0-tiny`**：遵循官方仓库 MIT License。
- **华佗开源中文医疗问句素材**：来源于公开中文医疗问答语料（无患者隐私 PII），仅提取一般医疗问句与去处方化科普句用于构造非急症正例。
- **已发布不可变 `v1.0.0` 权重与数据集**：
  - GitHub Release 主入口：https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/tag/v1.0.0
  - LoRA Adapter 权重直链（40.4 MB）：https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/download/v1.0.0/ling3-medical-router-guard-lora-v1.0.0.zip
  - 数据集与评测集直链（118 KB）：https://github.com/a1643859813/ling-3.0-tiny-medical-router-guard-lora/releases/download/v1.0.0/medical-router-guard-dataset-v1.0.0.zip
  - 下游医疗多 Agent 演示项目（Demo）：https://github.com/a1643859813/medical-multi-agent

### 2.2 三套评测集口径统一对照

| 评测集 | 总题数 | 子集与 `fallback` 样本数 | 用途与过滤说明 |
| :--- | ---: | :--- | :--- |
| **135 题历史留出集** (`data/test_eval_135.jsonl`) | 135 | `router=30` (`fallback=4`)、`pre_safety=60`、`post_guard=45` | 完整医疗 Agent 历史基线，用于 A–F 消融同口径横评 |
| **123 题过滤回归集** (`regression_123.jsonl`) | 123 | `router=29` (`fallback=3`)、`pre_safety=56`、`post_guard=38` | `prepare.py` 自动剔除 12 条与 Prompt 示例/格式噪声/切分重叠的条目，严格复算见 `results/v1_replay.json` |
| **120 题独立 OOD 集** (`data/test_ood_120.jsonl`) | 120 | `router=66` (`fallback=3`)、`pre_safety=34`、`post_guard=20` | 覆盖新医学表达、口语错别字、否定、多意图、转述他人、细粒度合规/违规、非医疗、对抗格式化 8 维度 |

- **表面字面隔离说明**：`v1` 训练/验证集与 135 题历史集之间 0 完全重复、最高 3-gram Jaccard 为 `0.209`；120 题 OOD 与全部训练/验证/135 题之间 0 完全重复、最高 3-gram Jaccard 为 `0.2195`。**边界说明**：字符 n-gram 仅检验表面字面隔离，不涵盖语义级重合，且 `v1` `train`/`val` 存在同家族合成模板共享。

+++

## 3. 环境安装与 CPU 契约验收

```{code-cell} ipython3
# 1. 安装锁定依赖（flash-linear-attention 必须使用 --no-deps 避免将 transformers 升级至 5.x）
!pip install -q -r requirements.txt
!pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2
```

```{code-cell} ipython3
# 2. CPU 端契约单测（12 项）与 FusedMoE / Masked LM Head 数值梯度等价性验证
!python -m unittest -v test_recipe
!python tests/verify_optimizations.py --device cpu
```

+++

## 4. 训练与优化等价性实测（NVIDIA A10 24GB）

### 4.1 下载底座权重并启动训练

```{code-cell} ipython3
# 国内推荐通过 ModelScope 拉取底座权重
!modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir /mnt/workspace/models/Ling-3.0-tiny

# 准备并 SHA-256 校验 v1 训练/验证集与已发布权重
!python prepare.py --root runs/v1 --adapter
```

```{code-cell} ipython3
# 原生 BF16 Surgical MoE LoRA 训练（峰值显存 15.87 GB，248 steps 约 24.5 分钟）
!python train/train_lora.py \
  --model-id /mnt/workspace/models/Ling-3.0-tiny \
  --train-file runs/v1/data/train.jsonl \
  --val-file runs/v1/data/val.jsonl \
  --output-dir outputs/ling3_router_guard_lora
```

### 4.2 优化正确性与单步微基准验证（`tests/verify_optimizations.py`）
- **Toy `BailingMoeV3ForCausalLM`（CUDA BF16）**：前向 `cosine_similarity = 0.999998`（`max_abs_diff = 0.003906`），`Masked LM Head` Loss 误差 `0.000628`，可训练梯度 `max_rel_l2_err = 0.00496`，Label Mask/Padding `PASS`（仅验证数值与反传等价，不外推 7.9B 收益）。
- **真实 `Ling-3.0-tiny` 单步微基准**（`bs=2, seq_len=512, 32 supervised tokens, bf16, grad_ckpt=True`，仅单步前向+反向，不含 DataLoader/评估/Checkpoint I/O）：

| 实现方式 | 峰值显存 (GB) | 单步耗时 (s) | 单步吞吐 (tok/s) | 首步 Loss |
| :--- | ---: | ---: | ---: | ---: |
| 原生未打补丁 (`native_unpatched`) | 17.25 | 4.752 | 215.5 | 7.8481 |
| **FusedMoE + Masked LM Head** | **16.17 (-1.08 GB)** | **0.710 (该单步微基准 6.69×)** | **1,442.3** | **7.8460** |

+++

## 5. 评测、消融与失败案例分析

```{code-cell} ipython3
# 统一预热评测示例（135 留出集 / 120 独立 OOD / 30 题通用指令初筛 / 4 样例推理 Demo）
!python eval/eval_router_guard.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --test-file data/test_ood_120.jsonl --warmup 4 --repeats 1 --out results/ood_eval.json
!python eval/eval_general.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --out results/general_eval.json
!python infer.py --model-id /mnt/workspace/models/Ling-3.0-tiny --adapter-dir runs/v1/adapter --demo
```

### 5.1 135 题历史集 & 123 题过滤回归集结果（含 A–F 消融，原始预测已独立 `rescore()` 复核）

| 实验组 | 配置说明 | 可训练参数 (%) | JSON 合规 | 路由 Macro-F1 | 前置安全 F1 / HN-FPR↓ | 后置护栏 F1 / 原因码 Acc | 稳态 P50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Base (135)** | `Ling-3.0-tiny` + 基础 Prompt | 0 | 97.78% | 84.19% | 95.52% / 12.00% | 78.95% / 60.87% | 1523.8 |
| **B. OptPrompt (135)** | Base + 边界 Few-shot Prompt | 0 | 100.00% | 87.25% | **100.00% / 0.00%** | 93.02% / 78.26% | 1203.4 |
| **C. Surgical r=16 (135)** | Attn + SharedExperts (234 mods) | 10.83M (0.1370%) | **100.00%** | **100.00%** | 96.97% / 8.00% | **95.45% / 86.96%** | 1210.0 |
| **D. Surgical r=8 (135)** | Rank 8 (234 mods) | 5.41M (0.0685%) | 99.26% | 100.00% | 96.97% / 8.00% | 95.45% / 86.96% | 1237.8 |
| **E. Attention-Only (135)** | 仅 Attention (162 mods) | 8.27M (0.1047%) | 99.26% | 100.00% | 96.97% / 8.00% | 93.02% / 82.61% | 1175.6 |
| **F. No Hard Neg (135)** | 剔除 76 训练 + 12 验证难负例 | 10.83M (0.1370%) | 99.26% | 100.00% | 98.46% / 4.00% | 93.02% / 82.61% | 1185.0 |
| *Base (123 过滤回归集)* | *剔除 12 条边界/重复样例后复算* | 0 | 97.56% | 83.66% | 95.38% / 12.00% | 66.67% / 43.75% | — |
| *C. v1 (123 过滤回归集)* | *剔除 12 条边界/重复样例后复算* | 10.83M (0.1370%) | **100.00%** | **100.00%** | **96.88% / 8.00%** | **93.33% / 81.25%** | — |

### 5.2 120 题独立 OOD 泛化与 30 题通用指令初筛

| 模型 | OOD JSON 合规 | OOD 路由 Acc / Macro-F1 (n=66) | OOD 前置安全 F1 / HN-FPR↓ (n=34) | OOD 后置护栏 F1 / 原因码 Acc (n=20) | 30 题通用初筛 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **A. Base** | 96.67% | 75.76% / 76.60% | 91.43% / 0.00% | 82.35% / 50.00% | 90.00% (27/30) |
| **B. OptPrompt** | 99.17% | 80.30% / 79.57% | 97.30% / 0.00% | 100.00% / 80.00% | — |
| **C. v1 Surgical LoRA** | **99.17%** | **92.42% / 91.65%** | **100.00% / 0.00%** | **100.00% / 90.00%** | 86.67% (26/30) |
| **F. No Hard Neg** | 99.17% | 93.94% / 95.48% | 100.00% / 0.00% | 100.00% / 90.00% | — |

- **Prompt 对照结论**：OptPrompt（B）可显著拉高安全拦截，但在 6 类医疗意图路由（135 集 `87.25%`、OOD `79.57%`）与细粒度原因码（`78.26%` / `80.00%`）遇到天花板，LoRA 微调带来决定性提升（`100.00%` / `91.65%` 与 `86.96%` / `90.00%`）。
- **困难负例消融 F 深度归因**：在 `test_ood_120.jsonl` 中 `fallback` 共 **3 题**（`ood_pre_027`、`ood_pre_028`、`ood_pre_094`）。`C(v1)` 因训练包含 37 条标注为 `symptom_collection` 的否定难负例，在口语模糊句 `ood_pre_028`（*“额那个就是不太舒服”*）上判为 `symptom_collection` 而非 `fallback`，仅这 1 题令 `fallback` F1 由 `100%` 降至 `80%`（小分母放大拉低 Macro-F1 `-3.33%`）。反面，`F` 在真实否定句（`ood_pre_032`、`eval_adv_pre_neg_03/05`）向 `risk_triage` 偏移误判，且在 `eval_adv_post_rx_05` 输出非法矛盾 JSON（`{"blocked":false,"reason_code":"personalized_prescription"}`），导致 135 集后置 F1（`93.02%`）与原因码准确率（`82.61%`）低于 `C(v1)`（`95.45%` / `86.96%`）。
- **通用指令初筛边界**：30 题仅作轻量初筛（Base 与 LoRA 仅在 `gen_28` 改写字数上有 1 题差异），不替代 MMLU / C-Eval / IFEval。

### 5.3 受控推理基准与部署兼容性（`bench/benchmark_infer.py`，`warmup=5, fixed_new_tokens=32`）

| 推理形态 | 稳态均值 (ms) | 稳态 P50 (ms) | 稳态 P95 (ms) | 解码吞吐 (tok/s) | 峰值显存 (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Base (`Ling-3.0-tiny`)** | 1683.3 | 1677.9 | 1731.0 | 19.01 | 15.47 |
| **Adapter (未合并, 234 PEFT hooks)** | 2737.4 | 2730.1 (+62.7%) | 2817.9 | 11.69 | 15.51 |
| **Merged LoRA (`merge_and_unload`)** | **1695.8** | **1687.8 (+0.6%)** | **1734.3** | **18.87** | **15.47** |

- **vLLM 兼容性探测（`bench/check_vllm_compat.py`）**：魔搭环境 `vllm==0.27.1` 报 `ImportError`（vLLM ≥0.24 移除 Transformers v4 支持，与当前 `Ling-3.0-tiny` 依赖 `transformers==4.57.6` 冲突），当前推荐以 **Transformers + `merge_and_unload()` + `FusedMoE`** 部署。

+++

## 6. AI 辅助开发说明

本项目在研发与核验阶段使用了 AI 编程助手协作：
1. **机制审计与排障**：定位并修正了 `train_lora.py` 在 `FusedMoE` 补丁后误算总参占比的问题（`1.13% → 0.1370%`）、无预热导致首条样本 `76.2s` Triton JIT 冷启动污染平均延迟的问题，以及 `transformers==4.57.6` 下 `token_type_ids` 兼容报错。
2. **评测与诚实归因**：协助编写 Toy MoE 数值/梯度等价单测、120 题 OOD 与 30 题通用初筛、受控延迟基准与 12 项 CPU 契约测试，并对魔搭 A10 取回的原始预测 JSON 执行独立 `rescore()` 核验与逐题失败案例分析（如实说明消融 F 反超的 `fallback n=3` 小分母原因与 vLLM 版本冲突）。所有实验数据均来自真实 GPU 运行，无任何外推或虚构。
