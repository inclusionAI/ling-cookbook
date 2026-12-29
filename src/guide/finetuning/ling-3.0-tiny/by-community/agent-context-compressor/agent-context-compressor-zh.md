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

# Agent 长上下文无损块抽取压缩：单卡或双卡 BF16 LoRA 微调 Ling-3.0-tiny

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

在代码排障、Kubernetes 或账单 JSON 接口查询以及多文档检索类 Agent 流程中，单次工具返回常常带有 4K 至 16K tokens 的冗长文本。直接把整段原始返回塞进主对话上下文，既增加上游大模型 API 的推理开销与首字延迟，也容易让关键多跳线索淹没在噪声里；而用传统摘要改写方式做压缩，又容易改坏代码缩进、行号、字段名或金额数值精度。

本教程在关闭思考模式（`enable_thinking=False`）下对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行两阶段原生 BF16 LoRA 微调（第一阶段监督微调 SFT，第二阶段基于召回奖励的 GRPO 强化训练），把模型训练成前置的无损块编号抽取组件：

- 宿主预处理脚本按代码日志、JSON、文档三种格式确定性切块并分配 `[B001]..[Bnnn]` 编号，模型只输出约 45 tokens 的块编号 JSON，再由宿主按原始字节偏移把选中的原文块拼回，遇到任何越界或解析异常自动回退原文。
- 模型同时输出 `high`、`partial`、`none` 三种证据完整性状态；当返回结果缺少中间一跳关键信息时显式标记 `partial` 并指出缺失项，避免下游主模型在证据不全时编造答案。
- 在作者 131 题零泄漏端到端评测（未见工具返回 36 题 + RULER 4K/8K 40 题 + LongBench 16K 55 题）中，接入下游 `glm-5.4` 时总输入 Token 减少 90.68%（802,548 降至 74,797），未见工具集保持 100.0% 准确率；在 54 题独立云端复测（28 道留出基准题 + 26 道新建多跳与缺少中间线索的测试题）中，证据完整性三态宏 F1 由基座 40.7% 升至 87.5%，全跳关键块完整召回率由 61.1% 升至 81.5%（新建多跳题达 92.3%），缺跳虚报率由 58.6% 降至 10.3%，微平均节省 80.4% 的上下文 Token。

![Ling-3.0-tiny 长上下文无损块抽取压缩微调前后评测对比](../../../../../resources/assets/agent-context-compressor/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 重构上下文时只按字节偏移拼接 `kept_blocks` 对应的原文块切片，`key_facts` 固定保持为空数组，不把模型生成的 `missing_info` 提示词混进正文，从机制上避免模型改写篡改原始行号、哈希值或配置键名。
- 当模型返回 `relevance` 为 `partial` 或 `none` 时，代表当前工具输出缺少至少一跳必要信息（例如拿到了报错等待标记，但还没查数据库持锁进程表），外层 Agent 应当继续调用补充查询工具，而不是直接向用户输出最终结论。
- 在没有语义线索的四跳纯符号变量追踪（RULER `vt@4k/8k`，微调后 62.5% 对比完整原文 95%–100%）以及四跳开放域百科问答（LongBench `musique`，31.0% 对比原文 54.55%）场景下，10 倍以上的压缩仍会损失长链线索；面对这类高跳数自由文本检索任务，建议放宽保留块比例或直接保留原文。
- 作者发布的适配器权重使用 `peft 0.22.0` 保存，在 `peft 0.18.1` 环境下加载时会打印忽略新版扩展空字段的提示，经实测对输出与精度没有影响。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数量 7.9B、单 token 激活参数 1.3B，包含 18 层 KDA 线性注意力、6 层 MLA 潜注意力与 23 层 128 专家 MoE。本教程使用 `Transformers + PEFT` 完成两阶段后训练，并在 [`train/common.py`](train/common.py) 中处理了三项与混合架构直接相关的工程细节：

- 加载模型时强制指定 `attn_implementation="eager"` 并运行 `check_causal_mask_integrity()` 自检，避免远程建模代码在无填充输入时因 `sdpa` 返回空掩码而在 MLA 层退化为双向注意力。
- 实现 `LingHybridCache` 将序列长度查询委托给首个 MLA 层（第 3 层），解决 KDA 固定形状递归状态 `[B, H, D, D]` 在 `DynamicCache.get_seq_length(0)` 下误报长度的问题，并支持 16K 长序列按 4K 分块预填充以节省峰值显存。
- 冻结全部 128 路路由专家与路由门控，仅在全部注意力投影、23 层共享专家与第 0 层稠密 MLP 共 234 个非路由模块上挂载 `r=16, lora_alpha=32` 的 LoRA（可训练参数 10,825,728，约 10.83M），同时仅对回复区间切片计算 `lm_head` 交叉熵损失。第二阶段 GRPO 在同一份基座上同时挂载可训练 `default` 适配器与冻结的阶段一 `ref` 适配器计算 KL 约束，省去双份基座显存。

公开模型与评测资产汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 LoRA 权重包（40.6 MiB） | [GitHub Release v1.0.0 (`ling-compress-lora-adapter-v1.0.0.tar.gz`)](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| 零泄漏评测基准包（5.6 MiB） | [GitHub Release v1.0.0 (`ling-compress-benchmarks-v1.0.0.tar.gz`)](https://github.com/Asterldz/ling-compress/releases/tag/v1.0.0) |
| 训练配置文件 | [`train/sft_config.yaml`](train/sft_config.yaml)、[`train/grpo_config.yaml`](train/grpo_config.yaml) |

+++

## 4. 设备要求

| 项目 | 作者原始训练与评测配置 |
| :--- | :--- |
| 训练显卡 | 阶段一 8K SFT 使用单张 NVIDIA A100（80 GB）或双卡 RTX 5090（32 GB）；阶段二 9K 双适配器 GRPO 使用单张 A100（40 GB，峰值显存 37.65 GB） |
| 推理显卡 | 单张 24 GB 显卡（如 RTX 4090 / L4）原生 BF16 推理约占 15.5 GB 显存；4K 分块预填充可在 24 GB 显存内处理 16K 输入 |
| 耗时参考 | 阶段一 272 步 BF16 SFT 约 35 分钟；阶段二 65 步（520 条采样）GRPO 稳态约 38 秒/步 |
| 软件环境 | Linux、Python 3.11+、PyTorch 2.6+、`transformers>=4.57.6`、`peft>=0.18.1`、`flash-linear-attention==0.4.2`（完整依赖见 [`requirements.txt`](requirements.txt)） |

表格中的配置是作者原始长序列全精度实验配置。如果你希望在单卡 24 GB 消费级显卡或 15 GB Colab T4 / 16 GB Apple Silicon Mac 上运行实验，可以参考第 8 节的「轻量级设备要求」。

+++

## 5. 任务分析

### 多跳输入与纯块编号输出示例

假设排障 Agent 需要回答「`checkout-7d9b` 容器启动崩溃的根因是什么，对应的 ConfigMap 超时阈值设成了多少？」，工具返回了 20 个切分好的日志与配置块（其中 `[B004]` 记录崩溃堆栈指向 `PAYMENT_RPC_TIMEOUT_MS`，`[B009]` 是同名的 `staging` 环境干扰配置，`[B013]` 才是 `prod` 环境的真实 ConfigMap）：

```text
Query: What caused pod checkout-7d9b to crash on startup, and what timeout value is set in its production ConfigMap?

Chunks:
[B001] 2026-11-18T09:11:02Z INFO node-agent healthz ok ...
...
[B004] 2026-11-18T09:11:09Z FATAL checkout-7d9b env=prod panic: invalid PAYMENT_RPC_TIMEOUT_MS (exceeds upstream deadline)
...
[B009] apiVersion: v1 kind: ConfigMap metadata: {name: checkout-cfg, namespace: staging} data: {PAYMENT_RPC_TIMEOUT_MS: "3000"}
...
[B013] apiVersion: v1 kind: ConfigMap metadata: {name: checkout-cfg, namespace: prod} data: {PAYMENT_RPC_TIMEOUT_MS: "45000"}
```

在未经微调时，基座模型在这个任务上常漏掉第二跳配置块 `[B013]`，或在删掉 `[B013]` 的断链测试题中仍然输出 `"relevance": "high"`。经过两阶段微调后，模型在证据齐全时精准保留两跳块编号：

```json
{"modality":"code_log","kept_blocks":["B004","B013"],"relevance":"high","key_facts":[],"missing_info":null}
```

当 `[B013]` 尚未被检索回来时，微调模型会保留已找到的 `[B004]` 并如实报告缺少生产环境配置：

```json
{"modality":"code_log","kept_blocks":["B004"],"relevance":"partial","key_facts":[],"missing_info":"prod_checkout_cfg_timeout_value"}
```

### 配套源码目录结构

```text
agent-context-compressor/
├── agent-context-compressor-zh.ipynb   # Chinese compiled notebook
├── agent-context-compressor.ipynb      # English compiled notebook
├── requirements.txt                    # Python package dependencies
├── infer.py                            # Zero-GPU dry-run and GPU Base-vs-LoRA comparison CLI
├── src/ling_compress/
│   ├── chunkers/                       # Deterministic byte-offset chunkers (code_log, json_api, web_doc)
│   ├── schema.py                       # Strict pointer JSON validator and fail-open reconstructor
│   ├── prompts.py                      # Non-thinking system and user prompt templates
│   ├── rewards.py                      # Recall-RLVR GRPO reward functions
│   ├── middleware.py                   # Agent tool-output compression wrapper
│   └── server.py                       # Optional local HTTP sidecar service
├── data_pipeline/                      # Multi-hop dataset and zero-leakage split builders
├── train/
│   ├── common.py                       # Eager causal mask check, LingHybridCache & masked LM head
│   ├── sft_config.yaml                 # Stage-1 BF16 LoRA SFT hyperparameters
│   ├── grpo_config.yaml                # Stage-2 dual-adapter Recall-RLVR GRPO hyperparameters
│   ├── run_a100_closed_loop.py         # Stage-1 data build, SFT training & evaluation driver
│   └── grpo_a100_closed_loop.py        # Stage-2 GRPO training & benchmark evaluation driver
├── eval/                               # Deterministic compressor & downstream E2E replay evaluators
└── results/                            # Archived SFT/GRPO curves and benchmark summaries
```

+++

## 6. 操作步骤

以下命令默认在 `guide/finetuning/ling-3.0-tiny/by-community/agent-context-compressor/` 目录下执行。

### 步骤 1：安装依赖并运行零 GPU 无损回填自检

在任意 CPU 环境（macOS 或 Linux）均可先运行 `--dry-run`，校验三种格式的切块器、块编号 JSON 解析与原始字节无损拼接逻辑：

```{code-cell} ipython3
%%bash
# Optional on a fresh GPU machine: install pinned dependencies
# pip install -q -r requirements.txt
# pip install -q --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2

# Verify 3-modality chunking, pointer schema validation, and byte-exact reconstruction on CPU
python3 infer.py --dry-run
```

### 步骤 2：构建零泄漏多跳训练集与评测集

`run_a100_closed_loop.py --mode build-data` 会组合多跳文档、4 类 JSON 接口返回与 3 类代码报错堆栈生成 3,200 条三态 SFT 样本，并按实体组隔离切分验证集与测试集：

```{code-cell} ipython3
%%bash
# Build 3,200 3-state SFT examples and zero-leakage evaluation splits
# PYTHONPATH=. python3 train/run_a100_closed_loop.py --mode build-data
```

### 步骤 3：运行阶段一 BF16 LoRA SFT 与阶段二 Recall-RLVR GRPO

阶段一先通过监督微调教会模型遵循纯块编号 JSON 契约与三态完整性分类；阶段二针对 16K 长文档多跳问答容易漏选次要跳的问题，使用 `reward_profile="recall_rlvr"`（提高全跳召回权重并对保留比例超过 45% 的偷懒输出归零）做 65 步单卡双适配器 GRPO 强化训练：

```{code-cell} ipython3
%%bash
# Stage 1: Native BF16 eager-attention LoRA SFT (see train/sft_config.yaml)
# PYTHONPATH=. python3 train/run_a100_closed_loop.py \
#   --mode run-loop --batch-size 2 --grad-accum 2 --max-seq-length 8192 --epochs 1

# Stage 2: Build 380 long-context GRPO prompts and launch single-GPU dual-adapter GRPO
# PYTHONPATH=. python3 data_pipeline/build_grpo_dataset.py \
#   --sft-train-file data/processed/splits_v5/train_5090.jsonl \
#   --exclude-jsonl data/benchmarks/longbench_qa.jsonl data/benchmarks/longbench_qa_16k.jsonl \
#                   data/benchmarks/ruler_v2_4k8k.jsonl data/benchmarks/unseen_tool_ood.jsonl \
#                   data/processed/splits_v5/test.jsonl \
#   --max-approx-tokens 8800 --output data/processed/grpo_prompts.jsonl

# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python3 train/grpo_a100_closed_loop.py \
#   --sft-adapter outputs/runs/<stage1_sft_run>/adapter \
#   --grpo-train-file data/processed/grpo_prompts.jsonl \
#   --longbench-file data/benchmarks/longbench_qa_16k.jsonl \
#   --num-generations 4 --grad-accum 2 --max-steps 65 \
#   --lr 1.5e-5 --kl-beta 0.04 --reward-profile recall_rlvr
```

### 步骤 4：下载公开 LoRA 权重运行单次对照推理与评测摘要核对

下载作者在 GitHub Release 发布的 v1.0.0 适配器权重后，可直接运行 `infer.py --compare-base` 对比基座与微调模型在完整证据、断链缺跳与纯噪声三类输入上的输出差异，或直接读取 `results/` 中归档的评测汇总：

```{code-cell} ipython3
%%bash
# Download published v1.0.0 LoRA adapter and compare Base vs Fine-Tuned on GPU
# curl -fL -o ling-compress-lora-adapter-v1.0.0.tar.gz \
#   https://github.com/Asterldz/ling-compress/releases/download/v1.0.0/ling-compress-lora-adapter-v1.0.0.tar.gz
# tar -xzf ling-compress-lora-adapter-v1.0.0.tar.gz
# PYTHONPATH=. python3 infer.py --adapter ./adapter --compare-base
```

```{code-cell} ipython3
import json
from pathlib import Path

root = Path.cwd()
if not (root / "results" / "compressor_eval_summary.json").exists():
    cand = root / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "agent-context-compressor"
    if cand.exists():
        root = cand

comp = json.loads((root / "results" / "compressor_eval_summary.json").read_text(encoding="utf-8"))
print("Loaded archived compressor benchmark suites:", list(comp.keys()))
```

+++

## 7. 典型结果

### 54 题独立云端复测结果（28 留出基准 + 26 新建多跳与断链测试题）

在独立 Colab GPU 环境下加载公开 v1.0.0 权重，对 28 道官方基准留出题与 26 道新构造的跨块多跳及断链缺跳样本进行逐题对比：

| 评测指标 | 微调前基座 | 微调后（SFT + GRPO） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 严格 JSON 与块编号范围合规率（54 题） | 94.4% | 98.1% | +3.7 pp |
| 证据完整性三态判断宏 F1（`high` / `partial` / `none`） | 40.7% | 87.5% | +46.8 pp |
| 全跳关键证据块完整召回率（全量 54 题） | 61.1% | 81.5% | +20.4 pp |
| 全跳关键证据块完整召回率（26 道新建多跳合成题） | 61.5% | 92.3% | +30.8 pp |
| 缺跳或无证据样本虚报为 `high` 比率（越低越好） | 58.6% | 10.3% | -48.3 pp |
| 微平均上下文 Token 节省率 | 76.2% | 80.4% | +4.2 pp |

### 作者全量基准与下游端到端回放结果（131 题）

| 评测集 | 指标 | 原文直传 | BM25 检索 | 微调前基座 | 阶段一 SFT | 阶段二 SFT + GRPO |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Unseen Tool OOD（36 题，压缩器层） | 全跳完整召回 / 三态宏 F1 | — | 33.3% / 16.7% | 38.9% / 19.1% | 100.0% / 97.2% | 100.0% / 97.2% |
| Unseen Tool OOD（接入 `glm-5.4`） | 下游准确率 / 幻觉率 | 100.0% / 0.0% | 66.7% / 4.2% | 72.2% / 0.0% | 100.0% / 0.0% | 100.0% / 0.0%（省 85.4% Token） |
| LongBench 16K（55 题，接入 `glm-5.4`） | 官方 `qa_f1` | 70.59% | 51.48% | 31.40% | 34.02% | 51.55%（较 SFT +17.53 pp，省 89.8% Token） |
| RULER v2 4K/8K（40 题，接入 `glm-5.4`） | 官方 `ruler_match` | 98.75% | 65.62% | 75.00% | 81.88% | 81.25%（省 97.1% Token） |

+++

## 8. 常见问题与轻量级设备要求

### 轻量级设备要求

1. 单卡 24 GB 显卡复现原生 BF16 实验（如 RTX 3090 / 4090 / L4）
   - 全精度 BF16 推理在 `<=8K` 输入下显存峰值约 15.5 GB；处理 16K 输入时启用 `infer.py` 内置的 4K 分块预填充加 `LingHybridCache`，可将显存控制在 22 GB 以内。
   - 若在单卡 24 GB 上复现阶段一 BF16 LoRA SFT，可将 `--max-seq-length` 设为 `4096`、`--batch-size 1 --grad-accum 8` 并开启梯度检查点与 `paged_adamw_8bit` 优化器，峰值显存约 20.5 GB。
2. 单卡 15 GB Colab T4 或 16 GB Apple Silicon Mac 轻量体验（4-bit 量化）
   - 在 `<=4K` 上下文长度的日常工具输出压缩场景下，可使用 4-bit NF4（配合 `attn_implementation="eager"` 与纯 PyTorch FP32 因果 KDA 路径）在单张免费 Colab T4（15 GB）上直接加载本适配器推理，静态权重仅占约 4.5 GB，54 题复测合规率仍达 98.1%。但在 16K 超长输入下 4-bit 量化误差会增大格式回退率，生产部署长序列服务仍推荐 24 GB 卡运行 BF16。

### 常见报错排查

- 训练损失迅速跌至 `1e-4` 但测试生成乱码：检查加载基座时是否漏传 `attn_implementation="eager"`。请统一通过 `train/common.py` 加载并确认 `check_causal_mask_integrity` 通过。
- `DynamicCache` 序列长度报错或生成不终止：确认推理传入 `LingHybridCache`，并将 `<|role_end|>` 与 `tokenizer.eos_token_id` 一并加入停止符列表。
