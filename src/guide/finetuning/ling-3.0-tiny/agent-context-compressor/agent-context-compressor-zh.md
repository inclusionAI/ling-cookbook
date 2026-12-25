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

- 感谢 [@Asterldz](https://github.com/Asterldz) 提供此微调用例。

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

# Agent 超长上下文无损纯指针压缩组件（Ling-Compress）：原生 BF16 LoRA SFT + Recall-RLVR GRPO 微调 Ling-3.0-tiny

<table align="left">
  <td>
    <a target="_blank" href="https://www.ant-ling.com/"><img src="https://img.shields.io/badge/Official_Website-ant--ling.com-6366f1?style=flat-square" alt="Website" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/inclusionAI/ling-cookbook"><img src="https://img.shields.io/badge/GitHub-Ling_Cookbook-181717?style=flat-square&logo=github" alt="GitHub" /></a>
  </td>
  <td>
    <a target="_blank" href="https://github.com/Asterldz/ling-compress"><img src="https://img.shields.io/badge/Project_Repo-Asterldz%2Fling--compress-2563eb?style=flat-square&logo=github" alt="Project Repo" /></a>
  </td>
  <td>
    <a target="_blank" href="https://huggingface.co/inclusionAI/Ling-3.0-tiny"><img src="https://img.shields.io/badge/Base_Model-Ling--3.0--tiny-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Base Model" /></a>
  </td>
</table>

<br><br>

+++

## 1. 这个任务会做什么

在生产级 AI Agent 系统中，工具调用（代码检索与报错堆栈、K8s / CI / 账单 / IAM JSON API 返回、长网页与 RAG 片段）往往单轮就会带回 **4K–16K tokens** 的高噪声上下文。直接喂给云端主模型既推高 API 费用与首字延迟，也容易让下游模型在干扰项中产生幻觉；而传统摘要式压缩又常常篡改代码缩进、行号、字段名与数值精度。

本用例在关闭思考模式（`enable_thinking=False`）以控制低延迟的前提下，对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行 **两阶段原生 BF16 后训练（Stage-1 Pure-Pointer LoRA SFT → Stage-2 Recall-RLVR GRPO）**，将其特化为**无损纯指针上下文压缩 Sidecar**：

- **100% 字节无损回填（Verbatim Byte-Exact）**：预处理确定性切块并分配 `[B001]..[Bnnn]`，模型仅输出约 45 tokens 的严格 JSON 指针（`kept_blocks`、`relevance`、`missing_info`），中间件严格按原始字节偏移切片拼回原文，任何越界或格式异常自动 Fail-Open 回退原文。
- **三态证据完整性识别**：原生区分 `high`（多跳证据完整）、`partial`（证据链缺失并显式标缺）与 `none`（全噪声样本拒答），从源头阻断下游主模型编造缺失字段。
- **显著降本并释放强化学习增益**：在 **131 条零泄露端到端评测**（Unseen-Schema/Stack 工具返回 OOD 36 条 + RULER v2 4K/8K 40 条 + LongBench 16K 55 条）上，接入旗舰推理模型 `glm-5.4` 合计真实 API Prompt Token 从 `802,548` 降至 **`74,797`（-90.68% / 10.73×，0.0% Fallback）**；Unseen OOD 保持 **100.0% 准确率 / 0.0% 幻觉**（P95 延迟降低 42%），Stage-2 Recall-RLVR GRPO 将 LongBench 16K 端到端 QA F1 较 Stage-1 SFT 显著提升 **`+17.53%`（`34.02% → 51.55%`，其中 `2WikiMQA +38.33%`）**，并以不到 BM25 一半多的 Token 反超 BM25。

![旗舰 glm-5.4 五臂端到端质量与省 Token 对比](../../../../resources/assets/agent-context-compressor/e2e_5arm_glm54_comparison.png)

+++

## 2. 注意事项与适用边界

- **推荐生产场景**：结构化工具返回（JSON API / 运维日志 / CI 输出）、多文件代码报错与调用链定位、RAG 噪声过滤与证据完整性守门（在轻量模型 `glm-4.5-flash` 的 Unseen OOD 上甚至将准确率从原文 `83.33%` 拉升至 `100.0%`，幻觉率从 `25.0%` 归零）。
- **已知局限**：在无语义锚点的 4 跳纯符号传递（RULER `vt@4k/8k`，`62.5%` vs 原文 `95%–100%`）与 4 跳开放域维基推理（LongBench `musique`，`31.0%` vs 原文 `54.55%`）上，10×–34× 极限压缩与完整原文仍有差距；对这类任务可适当放宽保留比例或按需触发回退。
- **硬件与精度建议**：L4 A/B 实测表明 `bitsandbytes` 4-bit NF4 会破坏 128 专家 MoE 路由与格式遵循精度（`Fallback = 88.9%`），强烈建议在 ≥ 24GB 显存 GPU 上使用本教程提供的**原生 BF16 `eager` LoRA**。

+++

## 3. 模型适配与关键工程实践

`Ling-3.0-tiny`（7.9B 总参 / 1.3B 激活，18 层 KDA 线性注意力 + 6 层 MLA 潜注意力 + 128 专家 MoE）天然契合长上下文多模态压缩负载。我们在 Google Colab NVIDIA A100（80GB / 40GB）+ `Transformers 5.x` + `PEFT` 实践中解决了三个直接决定成败的工程问题：

| 工程问题 | 根因定位 | 本方案实现 | 实测效果 |
| :--- | :--- | :--- | :--- |
| **`sdpa` 因果掩码静默泄露** | `modeling_bailing_moe_v3.py` 在 `attn_implementation="sdpa"` 且无 padding 时返回 `attention_mask=None`，但 MLA 层硬编码走 `eager_attention_forward`，静默退化为双向全注意力（训练偷看后续标签） | `train/common.py` 强制拦截 `"sdpa"` 并统一使用 `attn_implementation="eager"`，加载模型后强制执行 fail-fast 的 `check_causal_mask_integrity()` | 彻底杜绝标签泄露，SFT 验证损失真实收敛至 `0.0119` |
| **`transformers 5.x` 混合缓存不兼容** | KDA 层将固定形状 `[B, H, D, D]` 递归状态存入 `cache.layers[0].keys`，默认 `DynamicCache.get_seq_length(0)` 误报 `head_dim` 为序列长度 | 实现 `LingHybridCache` 将长度查询委托给首个 MLA 层；GRPO 采用单次长文 Prefill + 4 路并行解码；16K 推理支持 4K 分块 Prefill | `cache_parity=True`、`reload_parity=True`；GRPO 稳态 ~38s/步，16K 推理 40GB 卡零 OOM |
| **长序列 `lm_head` 显存与 MoE 稳定** | 词表 157,184，全序列计算 logits 在 8K–10K 长度占用 10+ GB；同时微调 128 路路由易坍塌 | 仅对回复切片计算 `lm_head` 损失/log-prob；冻结全部路由与 128 路路由专家，仅在注意力/共享专家挂载 `r=16` LoRA（10.8M 参数）；GRPO 共享基座挂载双 Adapter（`default` 训练 + `ref` 冻结） | 单卡 A100-40GB 即可原生 BF16 跑通 9K 长文 GRPO（峰值 37.65 GB），无需双份基座显存 |

### 公开资产与仓库链接

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 完整项目仓库 | [Asterldz/ling-compress (GitHub)](https://github.com/Asterldz/ling-compress) |
| LoRA Adapter 权重（41.4 MB） | [GitHub Release v1.0.0 — `ling-compress-lora-adapter-v1.0.0.tar.gz`](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| 零泄露评测基准包（5.6 MB） | [GitHub Release v1.0.0 — `ling-compress-benchmarks-v1.0.0.tar.gz`](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| 训练配置与说明 | [`train/sft_config.yaml`](train/sft_config.yaml) / [`train/grpo_config.yaml`](train/grpo_config.yaml) / [AI_USAGE_POLICY.md](https://github.com/Asterldz/ling-compress/blob/main/AI_USAGE_POLICY.md) |

+++

## 4. 环境安装与零 GPU 快速验证

在任意 CPU 环境（Mac / Linux）均可先运行三模态切块、无损回填与推理 Dry-Run 演示，验证依赖与数据契约：

```{code-cell} ipython3
# 如需在 GPU 机器复现完整训练与推理，先安装依赖：
# !pip install -q -r requirements.txt

# 零 GPU 快速验证三模态切块、纯指针 JSON 契约与 100% 原始字节无损回填：
!python3 infer.py --dry-run
```

+++

## 5. 两阶段训练流程（Stage-1 BF16 SFT → Stage-2 Recall-RLVR GRPO）

### 5.1 构造零泄露生产数据集与 5 套评测基准

数据管线混合真实 HotpotQA 多跳文档、4 类生产 JSON API（K8s 事件、GitHub CI MCP、SQL 慢查追踪、Stripe 账单）、3 类生产代码/日志（AST Pytest 堆栈、Git Diff CI 日志、HTTP 微服务追踪）与 3/4 跳关联链，并按实体族分组切分，同时对全部外部评测集执行严格查询去重：

```{code-cell} ipython3
# 构建 3,200 条三态 SFT 样本 + Unseen OOD (36) + RULER v2 (4K/8K) + LongBench QA 评测集：
# !PYTHONPATH=. python3 train/run_a100_closed_loop.py --mode build-data
```

### 5.2 Stage-1：原生 BF16 `eager` LoRA SFT（272 步，A100-80GB）

详细超参见 [`train/sft_config.yaml`](train/sft_config.yaml)。训练前自动通过 `check_causal_mask_integrity` 与 `check_cache_parity` 门禁，训练完成后验证独立重载一致（`reload_parity=True`）。

```{code-cell} ipython3
# !PYTHONPATH=. python3 train/run_a100_closed_loop.py \
#   --mode run-loop --batch-size 2 --grad-accum 2 --max-seq-length 8192 --epochs 1
```

![Stage 1 BF16 Eager LoRA SFT 训练曲线](../../../../resources/assets/agent-context-compressor/sft_training_curve.png)

### 5.3 Stage-2：单卡双 Adapter Recall-RLVR GRPO（65 步 / 520 路 Rollout，A100-40GB）

Stage-1 SFT 已在结构化 OOD 上达到 100% 召回，但在 16K 长自由文本（LongBench `2WikiMQA`）上存在过度压缩倾向。为此我们构建了 380 条零泄露长文 GRPO 提示集（混合真实 `2WikiMultiHopQA` / `MuSiQue` / 长 `HotpotQA` 训练集、3/4 跳链与三态 `code_log`/`json_api` 锚点），采用 `reward_profile="recall_rlvr"`（All-Hop 完整召回加权至 `0.55`、过报惩罚 `-0.20`、防偷懒上限 `keep_frac >= 0.45` 归零），配合冻结 SFT 锚点 Adapter 做 Schulman KL 约束（`kl_beta=0.04`）。详细超参见 [`train/grpo_config.yaml`](train/grpo_config.yaml)。

```{code-cell} ipython3
# 1. 构建零泄露 GRPO 长文提示集：
# !PYTHONPATH=. python3 data_pipeline/build_grpo_dataset.py \
#   --sft-train-file data/processed/splits_v5/train_5090.jsonl \
#   --exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/longbench_qa_16k.jsonl \
#                   data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl \
#                   data/processed/splits_v5/test.jsonl \
#   --max-approx-tokens 8800 --output data/processed/grpo_prompts.jsonl

# 2. 启动单卡双 Adapter Recall-RLVR GRPO 训练与 230 条全量评测：
# !PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python3 train/grpo_a100_closed_loop.py \
#   --sft-adapter outputs/runs/<stage1_sft_run>/adapter \
#   --reuse-base-eval outputs/runs/<stage1_sft_run>/eval_base.json \
#   --grpo-train-file data/processed/grpo_prompts.jsonl \
#   --longbench-file data/benchmarks/longbench_qa_16k.jsonl \
#   --num-generations 4 --grad-accum 2 --max-steps 65 \
#   --lr 1.5e-5 --kl-beta 0.04 --reward-profile recall_rlvr
```

![Stage 2 Recall-RLVR GRPO 训练曲线](../../../../resources/assets/agent-context-compressor/grpo_training_curve.png)

+++

## 6. 评测方案与对比结果

本方案包含两层零 LLM-Judge 的确定性评测：
1. **压缩器层（140 条完全逐 ID 一致的外部/OOD/诊断集）**：考核严格 JSON 合规率、Fallback 率、字节无损一致率、Block Recall、All-Hop Exact Match、三态 Macro F1、Overclaim 率及微平均省 Token 率（详细原始数据见 [`results/compressor_eval_summary.json`](results/compressor_eval_summary.json)）。
2. **下游大模型端到端回放层（131 条，0 API 报错）**：将各对比组压缩后文本输入真实下游模型，用官方确定性指标（`grade_structured_response`、`ruler_match_score`、`qa_f1_score`）统计质量、真实 API Prompt Tokens、P50/P95 延迟与配对 Bootstrap 95% 置信区间（见 [`results/e2e_glm54_summary.json`](results/e2e_glm54_summary.json) 与 [`results/e2e_glm45flash_summary.json`](results/e2e_glm45flash_summary.json)）。

### 6.1 压缩器核心指标对比

| 基准套件 | 核心指标 | BM25 | `Ling-3.0-tiny` Base | Stage-1 SFT | **SFT + GRPO (Ours)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Unseen OOD (36)** | Block Recall / All-Hop EM | 55.55% / 33.33% | 79.86% / 38.89% | **100.0% / 100.0%** | **100.0% / 100.0%** |
| **Unseen OOD (36)** | 3-State F1 / Overclaim ↓ | 16.67% / 100.0% | 19.05% / 75.0% | **97.22% / 0.0%** | **97.22% / 0.0%** |
| **LongBench 16K (55)** | Overall Survival (Saved%) | 61.11% (83.1%) | 33.33% (74.8%) | 48.15% (90.7%) | **61.11% (91.0%)** |
| ↳ `2wikimqa` / `hotpotqa` / `musique` | Answer Survival% | 63.2 / 60.0 / 60.0 | 47.4 / 35.0 / 13.3 | 36.8 / 65.0 / 40.0 | **63.2 / 70.0 / 46.7** |
| **LongBench 16K (55)** | Fallback% ↓ | 0.00% | 9.09% | 1.82% | **0.00%** |
| **RULER v2 (40)** | Overall Survival (Saved%) | 75.00% (91.5%) | 76.25% (99.2%) | **83.12% (99.1%)** | 82.50% (99.1%) |

### 6.2 下游旗舰模型 `glm-5.4`（`reasoning_effort=low`）端到端五臂对比（131 条，0 报错）

| 基准套件 | 核心指标 | `raw` 原文 | `bm25` | `base` | `Stage-1 SFT` | **`SFT + GRPO`** | 配对 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unseen OOD (36)** | 准确率 / 幻觉率 ↓ | 100.0% / 0.0% | 66.7% / 4.2% | 72.2% / 0.0% | **100.0% / 0.0%** | **100.0% / 0.0%** | `Ours−raw: +0.0% [+0.0%, +0.0%]`（省 85.4%，P95 -42%） |
| **LongBench 16K (55)** | 官方 `qa_f1`% | 70.59% | 51.48% | 31.40% | 34.02% | **51.55%** | **`GRPO−SFT: +17.53% [+7.79%, +27.71%]`**（省 89.8%） |
| ↳ `2wikimqa` / `hotpotqa` / `musique` | `qa_f1`% | 79.2 / 74.1 / 54.6 | 46.0 / 61.1 / 46.0 | 31.8 / 46.1 / 11.2 | 14.3 / 55.5 / 31.7 | **52.7 / 65.9 / 31.0** | `2wikimqa +38.3%`、`hotpotqa +10.4%`（均反超 BM25） |
| **RULER v2 (40)** | 官方 `ruler_match`% | 98.75% | 65.62% | 75.00% | 81.88% | **81.25%** | `Ours−bm25: +15.6% [+9.4%, +22.5%]`（省 97.1% / 34.2×） |

> 在轻量下游模型 `glm-4.5-flash`（非思考）上，**Unseen OOD (36)** 接入 `SFT + GRPO` 后准确率由原文 `83.33%`（25.0% 幻觉）提升至 **`100.0%`（0.0% 幻觉，`+16.67% [+5.56%, +30.56%]`）**，节省 85.43% API Prompt Token。

```{code-cell} ipython3
# 复现零 GPU 离线回放端到端评测（需在 .env 中设置 GLM_BASE_URL / GLM_API_KEY）：
# !PYTHONPATH=. python3 eval/run_e2e_replay_suite.py \
#   --run-dir outputs/runs/<grpo_run_id> \
#   --suites unseen_ood,ruler_4k8k,longbench \
#   --arms raw,bm25,base,sft \
#   --downstream-model glm-5.4 --reasoning-effort low --max-tokens 1536
```

+++

## 7. 独立推理样例（加载发布的 LoRA 权重对比 Base vs 微调版）

下载 GitHub Release 中的 `ling-compress-lora-adapter-v1.0.0.tar.gz` 并解压后，可直接执行 [`infer.py`](infer.py) 在 3 个真实场景（多跳代码堆栈 `high`、断链 JSON `partial`、全噪声拒答 `none`）上对比微调前后输出：

```{code-cell} ipython3
# 下载并解压公开 LoRA Adapter 权重后运行 GPU 对照推理：
# !curl -fL -o ling-compress-lora-adapter-v1.0.0.tar.gz \
#   https://github.com/Asterldz/ling-compress/releases/download/v1.0.0/ling-compress-lora-adapter-v1.0.0.tar.gz
# !tar -xzf ling-compress-lora-adapter-v1.0.0.tar.gz
# !PYTHONPATH=. python3 infer.py --adapter ./adapter --compare-base
```

+++

## 8. AI 使用策略报告

在本项目的架构设计、程序化造数、训练与评测脚手架编写及双语文档整理中，作者借助 AI 编程助手（Antigravity / Gemini）完成了方案推演与代码迭代，包括结合 `Ling-3.0-tiny` 的 3:1 KDA+MLA 混合结构确定“无损纯指针 JSON + 三态完整性识别”的交互契约、编写 32 项单元测试与离线 E2E 回放框架。

在云端实测过程中，AI 早期给出的通用微调模板也暴露出若干关键问题——包括 `attn_implementation="sdpa"` 触发 `Ling-3.0-tiny` 上游双向注意力泄露、HF 默认 `generate()` 与 KDA 混合缓存不兼容导致卡顿，以及 4-bit NF4 量化在 128 专家 MoE 上精度崩溃。针对这些情况，作者均通过显式因果掩码门禁（`check_causal_mask_integrity`）、缓存与重载一致性校验（`cache_parity` / `reload_parity`）以及真实外部零泄露基准实测数据进行人工核验与修正，确保所有训练曲线与对比指标均来自可复现的真实实验产出。完整说明另见 [AI_USAGE_POLICY.md](https://github.com/Asterldz/ling-compress/blob/main/AI_USAGE_POLICY.md)。

+++

## 9. 常见复现排查

- **训练 Loss 异常跌至 `1e-4` 但推理输出乱码**：检查模型加载是否误用了 `attn_implementation="sdpa"`；请始终通过 `train/common.py` 中的 `load_ling_model_and_tokenizer(..., attn_implementation="eager")` 加载并确认 `check_causal_mask_integrity` 返回 `is_causal=True`。
- **单卡 40GB GPU 跑 16K LongBench 推理触发 OOM**：因为 `eager` 注意力在 16K 单次 Prefill 时 softmax 矩阵约占 10 GB；请使用 [`infer.py`](infer.py) 中内置的 **4K 分块 Prefill + `LingHybridCache`**（与单次 Prefill 输出完全一致，峰值显存可压至 ~22 GB），并设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- **`transformers 5.x` 上 `DynamicCache` 报错或生成不停止**：确认推理与 GRPO 采样均使用 `LingHybridCache`，且将 `<|role_end|>` 与 `tokenizer.eos_token_id` 一并纳入停止符集合。
