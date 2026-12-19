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

- 感谢 [@yaodong-shen](https://github.com/yaodong-shen) 提供此微调用例。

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

# 科学论断核查与论文证据句定位（Scientific Claim Verifier）：单卡原生 BF16 Surgical MoE LoRA 微调 Ling-3.0-tiny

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

在科研文献辅助、Deep Research 与学术 RAG 系统中，大模型极易在“摘要并未真正支持或反驳论断”时编造引用句号或强行下结论（幻觉验证）。本教程在关闭长思考模式（`enable_thinking=False`）以保证低延迟的前提下，对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行单卡原生 **BF16 Surgical MoE LoRA** 微调，使其成为高可靠、严格结构化输出的**科学论断核查与证据句定位引擎**：

- **证据优先的结构化输出（Evidence-First JSON）**：针对任意科学论断与按句编号的同行评审论文摘要，先定位精确的 0-based 最小证据句索引列表（至多 3 句、升序），再给出三分类判定：`{"evidence_sentences": [...], "verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO"}`。
- **强防幻觉拒答**：当摘要不足以支撑或反驳论断（或检索召回了主题相近但无关的干扰摘要）时，克制输出 `{"evidence_sentences": [], "verdict": "NOT_ENOUGH_INFO"}`，绝不编造证据句索引。
- **高吞吐低延迟**：单条回复仅 ~18 tokens，在单张 NVIDIA H100 上热态 `bs=16` 平均耗时 **69.2 ms/条**（P95 **128.1 ms/条**），可直接作为实时 RAG 验证闸门。

我们在公开同行评审基准 **AllenAI SciFact（Wadden et al., EMNLP 2020）** 上执行全量去重零泄露评测，单卡原生 BF16 训练 4 轮共 232 步（**耗时 12.1 分钟，训练峰值显存 18.74 GB**，单张 24GB 显卡亦可复现）：
- **严格 JSON Schema 合规率**：由 `79.35%` 提升至 **`100.00%`**（`+20.65%`）。
- **官方 SciFact Dev 全量（339 题 / 300 论断）**：3 分类准确率由 `52.80%` 提升至 **`79.35%`**（`+26.55%`），3 分类 Macro-F1 由 `45.83%` 提升至 **`77.66%`**（`+31.83%`），官方 `abstract_label_only` F1 由 `62.07%` 提升至 **`78.46%`**（`+16.39%`），严格 `abstract_rationalized` F1（≤3 句超集匹配）由 `48.66%` 提升至 **`63.95%`**（`+15.29%`），`sentence_selection` F1 由 `33.98%` 提升至 **`47.16%`**（`+13.18%`），NEI 幻觉率由 `93.08%` 骤降至 **`26.15%`**（下降 **66.93 个百分点**）。
- **未见论文摘要留出子集（123 题，0 篇训练摘要重合）**：3 分类准确率由 `52.85%` 提升至 **`73.98%`**（`+21.13%`），Macro-F1 由 `44.78%` 提升至 **`70.86%`**（`+26.08%`），`abstract_rationalized` F1 由 `50.00%` 提升至 **`59.26%`**（`+9.26%`）。
- **BM25 难负例干扰摘要防幻觉压力测试（150 题，100% 未见摘要）**：拒答准确率由 `22.67%` 跃升至 **`86.67%`**（`+64.00%`），幻觉率由 `77.33%` 降至 **`13.33%`**。

![Ling-3.0-tiny 科学论断核查微调前后评测对比](../../../../resources/assets/scientific-claim-verifier/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- **训练域与跨领域泛化**：官方 AllenAI SciFact 数据集覆盖英文生物医学同行评审文献（5,183 篇 PubMed 摘要）。微调后模型获得了稳定的证据句定位与严格 JSON 拒答能力；若迁移至中文科技文献、金融研报或法律合同核查，建议按同一 JSON Schema 混入 300–500 条目标领域的中文样本再做轻量续训。
- **官方数据去重细节**：构建脚本 `data/build_dataset.py` 在做零泄露审计时发现，原始 SciFact `claims_train.jsonl` 与 `claims_dev.jsonl` 之间存在 2 条规范化文本完全相同的论断（原始 train claim ID `871`、`1291`），本配方在划分前已自动剔除并在 `data/dataset_stats.json` 中完整留痕。
- **冷启动编译 vs 热态推理耗时说明**：`Ling-3.0-tiny` 的 18 层 KDA 线性注意力使用 Triton 内核（`flash-linear-attention`），首次推理（本实验基线评测首个 batch）会触发约 180 秒的一次性 Triton JIT 编译；编译完成后（微调后复测与常驻服务热态），H100 上 `bs=16` 全量 339 题仅需 **23.72 秒**（均值 `69.2 ms/条`，P95 `128.1 ms/条`），且因消除了多余 Markdown 围栏与寒暄，平均输出长度由 `23.1 tokens` 压缩至 `17.8 tokens`。
- **生产落地安全边界**：在高敏感度科研审稿或临床循证场景中，模型输出的 `evidence_sentences` 索引应作为**可点击溯源高亮**交由人工或下游规则引擎复核，而非直接替代最终专业裁决。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数量 7.9B、单 token 激活 1.3B（1 层稠密 MLP + 23 层 128 路 Top-8 MoE 含 1 路共享专家 + 18 层 KDA 线性注意力 + 6 层 MLA 潜注意力）。本配方基于 `Transformers + PEFT` 在原生 BF16 精度下微调，并通过 [`train/fused_moe_patch.py`](train/fused_moe_patch.py) 与 Surgical MoE 隔离策略实现高性价比训练：

| 工程挑战 | 根因 | 本方案处理方式 | H100 实测效果 |
| :--- | :--- | :--- | :--- |
| 原生 Eager MoE 慢 | Python 循环遍历 128 个专家并触发 2,944 次 GPU→CPU 同步 | 通过 PyTorch 原生 `torch._grouped_mm` 将 23 层冻结路由专家打包为 3D BF16 缓冲区（0 额外显存拷贝） | 232 步全量训练稳定在 ~1.8 s/step，全流程仅 12.1 分钟 |
| 大词表 `lm_head` 显存尖峰 | 157,184 词表全序列计算 logits 占用数 GB 显存 | 推理仅投影末位 token；训练仅对监督回复区间（`labels != -100`，平均 18 tokens）投影并计算交叉熵 | 原生 BF16 + `adamw_torch_fused` 峰值显存仅 **18.74 GB**（无需 4-bit 量化，24GB 显卡可复现） |
| 小样本微调 MoE 路由失稳 | 对稀疏路由专家与门控权重挂 LoRA 易破坏路由均衡 | **Surgical MoE LoRA**：`r=16, alpha=32` 仅挂载 234 个非路由模块（10.83M 参数，1.13%），严格断言 0 路由专家、0 门控层 | 验证损失平滑收敛至 `0.0324`（第 195 步取得最优 checkpoint） |

公开模型与数据集资产汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 LoRA 权重与训练集 | [GitHub Release (`yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora` v1.0.0)](https://github.com/yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora/releases/tag/v1.0.0)（含 42 MB `adapter_model.safetensors`、`adapter_config.json` 与 926 条 `train.jsonl`，亦可通过 `data/build_dataset.py` 从官方 SciFact 一键确定性重建） |
| 仓库内置验证与评测集 | [`data/val.jsonl`](data/val.jsonl)（127 条零重叠验证集）、[`data/test_scifact_dev.jsonl`](data/test_scifact_dev.jsonl)（339 条官方 SciFact Dev）、[`data/test_hard_neg_nei.jsonl`](data/test_hard_neg_nei.jsonl)（150 条未见论文 BM25 难负例）、[`data/dataset_stats.json`](data/dataset_stats.json)（零泄露审计与 SHA-256） |
| 官方基准来源 | AllenAI SciFact（Wadden et al., EMNLP 2020，`https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`） |

+++

## 4. 设备要求

| 项目 | 实测配置与复现门槛 |
| :--- | :--- |
| 实测硬件 | 单张 NVIDIA H100 80GB HBM3（CUDA 13.0） |
| 显存占用 | 原生 BF16 LoRA 训练峰值 **18.74 GB**（`bs=4, grad_accum=4`，`adamw_torch_fused`）；推理静态权重 ~15 GB，`bs=16` 批量评测峰值 24.94 GB（`bs=4` 或单条推理可稳定运行于 22–24GB 显卡） |
| 耗时参考 | 232 步完整训练 **12.1 分钟**（726.6 秒，含首次 Triton KDA 内核 JIT 编译）；全量 339+150 题热态评测约 **33 秒** |
| 软件环境 | Linux、Python 3.12、PyTorch 2.14+（CUDA 13.0，支持 `torch._grouped_mm`）、`transformers==4.57.6`、`peft==0.18.1`、`accelerate==1.10.1`、`datasets==3.6.0`、`flash-linear-attention==0.4.2` |

+++

## 5. 任务分析

### 数据构造与零泄露审计

构造脚本 [`data/build_dataset.py`](data/build_dataset.py) 直接拉取 AllenAI SciFact 官方发布包，完成四步零泄露清洗与划分：
1. **官方 Dev 严格隔离与去重**：以原始 `claims_dev.jsonl` 的全部 339 组引用 `(claim, abstract)` 对作为不可触碰的测试集 `test_scifact_dev.jsonl`；同时剔除原始 `claims_train.jsonl` 中与 Dev 规范化文本完全重合的 2 条论断（ID `871`、`1291`）。
2. **二分连通分量划分 Train/Val**：对训练池按 `(claim_id, doc_id)` 构造二分连通分量再按 88%/12% 切分，严格保证 `train.jsonl` 与 `val.jsonl` 之间 **0 条 claim 重合且 0 篇论文摘要重合**。
3. **不重合语料池 BM25 难负例构造**：将剩余未被引用的 4,000+ 篇 PubMed 摘要按 60% / 15% / 25% 切分为三个完全互斥的候选池，用纯 Python BM25 分别为 Train（120 条）、Val（16 条）和独立压力测试集 `test_hard_neg_nei.jsonl`（150 条）检索主题高度相近但无证据关系的干扰摘要，锻炼模型在 imperfect retrieval 下的抗幻觉拒答能力。
4. **未见摘要子集标注**：在 `test_scifact_dev.jsonl` 中显式标记 `is_unseen_doc`（共 123 题的论文摘要从未出现在训练/验证集中），单独汇报泛化指标以排除摘要记忆。

### 输入与输出格式（Evidence-First JSON）

```text
User:
Claim: 1 in 5 million in UK have abnormal PrP positivity.

Title: Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey.
Abstract:
[0] OBJECTIVE: To determine the prevalence of abnormal prion protein (PrP) in human appendixes in the United Kingdom.
...
[4] RESULTS: Of the 32,441 appendix samples, 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million), or about 1 in 2,000 people.

Assistant (Fine-Tuned Ling-3.0-tiny, enable_thinking=False):
{"evidence_sentences": [4], "verdict": "CONTRADICT"}
```

### 目录结构

```text
scientific-claim-verifier/
├── scientific-claim-verifier-zh.ipynb   # 中文端到端 Notebook（由 src/ 编译生成）
├── scientific-claim-verifier.ipynb      # 英文端到端 Notebook
├── requirements.txt                     # 锁定的兼容依赖清单
├── infer.py                             # 合并权重后的单条/演示推理脚本
├── data/
│   ├── build_dataset.py                 # 确定性零泄露 SciFact + BM25 难负例构造脚本
│   ├── dataset_stats.json               # 样本分布、零泄露审计与 SHA-256 校验值
│   ├── sample_train_10.jsonl            # 10 条训练样例预览
│   ├── val.jsonl                        # 127 条零重叠验证集
│   ├── test_scifact_dev.jsonl           # 339 条官方 SciFact Dev 测试集
│   └── test_hard_neg_nei.jsonl          # 150 条未见论文 BM25 难负例压力测试集
├── train/
│   ├── train_config.yaml                # 训练超参、Surgical MoE 配置与实测结果
│   ├── fused_moe_patch.py               # FusedMoE (torch._grouped_mm) + Masked LM Head 补丁
│   └── train_lora.py                    # 原生 BF16 Completion-Only LoRA 训练脚本
├── eval/
│   ├── eval_scifact.py                  # 官方口径 SciFact 评测器（含 Schema/未见子集/难负例）
│   └── plot_results.py                  # 前后对比图渲染脚本
└── results/
    ├── base_eval.json                   # 原生基线完整评测 JSON
    ├── ft_eval.json                     # 微调后合并权重完整评测 JSON
    ├── train_summary.json               # 训练耗时、峰值显存与最优 checkpoint 摘要
    └── eval_summary.json                # 合并汇总 JSON
```

+++

## 6. 操作步骤

### 6.1 初始化路径与检查依赖

`Ling-3.0-tiny` 的远程建模代码要求 `transformers==4.57.6`，安装 `flash-linear-attention==0.4.2` 与 `fla-core==0.4.2` 时需加 `--no-deps`，防止自动将 `transformers` 升级至 `5.x`。

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "scientific-claim-verifier"
    if (cand / "train" / "train_lora.py").exists():
        NB_DIR = cand

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
WORK_DIR = NB_DIR / "work_run"
ADAPTER_DIR = WORK_DIR / "lora_r16_bf16" / "best_adapter"
RES_DIR = WORK_DIR / "results"
for d in (WORK_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
PYTHON_BIN = os.environ.get("LING_PYTHON", sys.executable)
EVAL_BATCH_SIZE = 16  # 24GB 显存建议改为 4 或 8

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def run_stream(cmd, desc=""):
    print(f"\n>>> [{desc}] {' '.join(map(str, cmd))}")
    proc = subprocess.Popen(
        list(map(str, cmd)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Step [{desc}] failed with exit code {rc}")


print(f"Recipe Dir : {NB_DIR}")
print(f"Work Dir   : {WORK_DIR}")
print(f"Model ID   : {MODEL_ID}")
```

```{code-cell} ipython3
# 如在全新环境运行，取消以下注释安装锁定依赖：
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install base deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")

run_stream(
    [
        PYTHON_BIN,
        "-c",
        "import torch, transformers, peft, fla; "
        "print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, "
        "'| PEFT:', peft.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')",
    ],
    "verify environment",
)
```

+++

### 6.2 重建或校验零泄露 SciFact 数据集

校验内置测试集指纹，并在缺少 `data/train.jsonl` 时一键从 AllenAI SciFact 官方发布包确定性重建（也可直接从 GitHub Release 下载）：

```{code-cell} ipython3
EXPECTED_SHA = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))["sha256"]

for fn in ("val.jsonl", "test_scifact_dev.jsonl", "test_hard_neg_nei.jsonl"):
    p = DATA_DIR / fn
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == EXPECTED_SHA[fn], f"SHA-256 mismatch on {fn}: {got}"
    print(f"[SHA OK] {fn:26s} {got[:16]}...")

TRAIN_FILE = DATA_DIR / "train.jsonl"
if not TRAIN_FILE.exists():
    run_stream(
        [
            PYTHON_BIN,
            DATA_DIR / "build_dataset.py",
            "--raw-dir", WORK_DIR / "raw_scifact",
            "--out-dir", DATA_DIR,
            "--seed", "42",
        ],
        "build deterministic zero-leakage SciFact dataset",
    )
print(f"[Train ] Ready: {TRAIN_FILE} (sha256={hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()[:16]}...)")
```

+++

### 6.3 评测原生基线模型

在未微调的原生 `Ling-3.0-tiny`（BF16 + FusedMoE，`enable_thinking=False`）上评测官方 SciFact Dev（339 题）与 BM25 难负例防幻觉压力集（150 题）：

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "eval_scifact.py",
        "--model-id", MODEL_ID,
        "--dev-file", DATA_DIR / "test_scifact_dev.jsonl",
        "--hard-neg-file", DATA_DIR / "test_hard_neg_nei.jsonl",
        "--out-json", RES_DIR / "base_eval.json",
        "--preds-jsonl", RES_DIR / "base_preds.jsonl",
        "--batch-size", str(EVAL_BATCH_SIZE),
    ],
    "Base Ling-3.0-tiny SciFact Evaluation",
)
```

+++

### 6.4 启动原生 BF16 Surgical MoE LoRA 微调

按 [`train/train_config.yaml`](train/train_config.yaml) 启动训练：`r=16`、`lora_alpha=32`，严格挂载 234 个注意力与共享专家模块（10.83M 可训练参数，0 路由专家与 0 门控），使用精确 Prompt 前缀掩码仅监督回复 JSON（平均 18 tokens），每 15 步按 `val.jsonl` 选优（第 195 步取得最优验证损失 `0.0324`，峰值显存 `18.74 GB`）：

```{code-cell} ipython3
if not (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [
            PYTHON_BIN,
            TRAIN_DIR / "train_lora.py",
            "--model-id", MODEL_ID,
            "--train-file", TRAIN_FILE,
            "--val-file", DATA_DIR / "val.jsonl",
            "--out-dir", WORK_DIR / "lora_r16_bf16",
            "--rank", "16",
            "--alpha", "32",
            "--epochs", "4.0",
            "--lr", "1.5e-4",
            "--batch-size", "4",
            "--grad-accum", "4",
            "--eval-steps", "15",
            "--optim", "adamw_torch_fused",
            "--seed", "42",
        ],
        "Train Native BF16 Surgical MoE LoRA",
    )
else:
    print(f"[Train] Reusing existing adapter: {ADAPTER_DIR}")
```

+++

### 6.5 微调后合并权重复测与单条推理演示

评测前通过 `merge_and_unload()` 将 LoRA 合并回 BF16 基座，无推理期适配器开销；随后运行 [`infer.py`](infer.py) 验证 `SUPPORT`、`CONTRADICT` 与 `NOT_ENOUGH_INFO` 三个典型样例：

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "eval_scifact.py",
        "--model-id", MODEL_ID,
        "--adapter-dir", ADAPTER_DIR,
        "--dev-file", DATA_DIR / "test_scifact_dev.jsonl",
        "--hard-neg-file", DATA_DIR / "test_hard_neg_nei.jsonl",
        "--out-json", RES_DIR / "ft_eval.json",
        "--preds-jsonl", RES_DIR / "ft_preds.jsonl",
        "--batch-size", str(EVAL_BATCH_SIZE),
    ],
    "Fine-Tuned Ling-3.0-tiny SciFact Evaluation",
)

run_stream(
    [PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID, "--adapter-dir", ADAPTER_DIR],
    "Interactive 3-Case Inference Smoke Test",
)
```

+++

## 7. 典型结果

下表全部数据来自 H100 实测归档 [`results/eval_summary.json`](results/eval_summary.json)（零缺失全量评测）：

| 评测维度 | 原生基线 (Base) | 微调后 (Surgical MoE LoRA) | 净提升 |
| :--- | :---: | :---: | :---: |
| 严格 JSON Schema 合规率（SciFact Dev, n=339） | 79.35% | **100.00%** | **+20.65%** |
| SciFact Dev：3 分类判定准确率（n=339） | 52.80% | **79.35%** | **+26.55%** |
| SciFact Dev：3 分类 Macro-F1（n=339） | 45.83% | **77.66%** | **+31.83%** |
| 官方 `abstract_label_only` F1 | 62.07% | **78.46%** | **+16.39%** |
| 官方 `abstract_rationalized` F1（≤3 句严格超集） | 48.66% | **63.95%** | **+15.29%** |
| 官方 `sentence_selection` 证据句 F1 | 33.98% | **47.16%** | **+13.18%** |
| 官方 Dev NEI 幻觉率（↓ 越低越好） | 93.08% | **26.15%** | **-66.93%** |
| 未见论文子集（n=123）：3 分类准确率 / Macro-F1 | 52.85% / 44.78% | **73.98% / 70.86%** | **+21.13% / +26.08%** |
| 未见论文子集（n=123）：`abstract_rationalized` / 证据句 F1 | 50.00% / 32.47% | **59.26% / 43.05%** | **+9.26% / +10.58%** |
| BM25 难负例压力集（n=150）：防幻觉拒答准确率 | 22.67% | **86.67%** | **+64.00%** |
| 平均生成长度（tokens/条） | 23.1 | **17.8** | **-22.9%** |

运行下方单元格可直接读取本地 JSON 打印完整对照摘要：

```{code-cell} ipython3
summary = json.loads((NB_DIR / "results" / "eval_summary.json").read_text(encoding="utf-8"))
b_dev, f_dev = summary["base"]["scifact_dev_full"], summary["finetuned"]["scifact_dev_full"]
b_un, f_un = summary["base"]["scifact_dev_unseen_docs"], summary["finetuned"]["scifact_dev_unseen_docs"]
b_hn, f_hn = summary["base"]["hard_neg_nei_stress"], summary["finetuned"]["hard_neg_nei_stress"]

rows = [
    ("Strict JSON Schema Valid (Dev 339)", b_dev["schema_valid_rate"], f_dev["schema_valid_rate"]),
    ("SciFact Dev 3-Class Accuracy", b_dev["verdict_accuracy"], f_dev["verdict_accuracy"]),
    ("SciFact Dev 3-Class Macro-F1", b_dev["verdict_macro_f1"], f_dev["verdict_macro_f1"]),
    ("Official Abstract Label-Only F1", b_dev["abstract_label_only"]["f1"], f_dev["abstract_label_only"]["f1"]),
    ("Official Abstract Rationalized F1", b_dev["abstract_rationalized"]["f1"], f_dev["abstract_rationalized"]["f1"]),
    ("Official Sentence Selection F1", b_dev["sentence_selection"]["f1"], f_dev["sentence_selection"]["f1"]),
    ("Unseen-Doc Abstract Rationalized F1", b_un["abstract_rationalized"]["f1"], f_un["abstract_rationalized"]["f1"]),
    ("Hard-Neg NEI Rejection Acc (150)", b_hn["nei_rejection_accuracy"], f_hn["nei_rejection_accuracy"]),
]

print("=" * 74)
print(f"{'Metric':<42} {'Base':>9} {'LoRA':>10} {'Delta':>10}")
print("-" * 74)
for name, b, f in rows:
    print(f"{name:<42} {b:>8.2f}% {f:>9.2f}% {f - b:>+9.2f}%")
print("=" * 74)
```

+++

## 8. 常见问题、轻量级复现与 AI 使用策略说明

### 轻量级设备复现建议
- **24GB 单卡 GPU（RTX 3090/4090、A10、L4）**：原生 BF16 训练峰值仅 **18.74 GB**，可直接复现；若显存紧张，可将 `--optim` 改为 `paged_adamw_8bit` 或将 `--batch-size 2 --grad-accum 8`（保持有效 batch=16 不变），评测时使用 `--batch-size 4` 即可稳压在 18 GB 以内。
- **16GB GPU / Apple Silicon Mac**：可在训练机执行 `merge_and_unload()` 导出合并权重后转为 4-bit MLX / GGUF 在端侧做毫秒级推理。

### 常见报错排查
- `ValueError: The following model_kwargs are not used by the model: ['token_type_ids']`：`Ling-3.0-tiny` 分词器默认返回 `token_type_ids`，但 `BailingMoeV3ForCausalLM.generate()` 不接受该参数；本配方 `eval/eval_scifact.py` 与 `infer.py` 均已显式传入 `return_token_type_ids=False`。
- `ImportError: cannot import name 'BucketNotFoundError' from 'huggingface_hub.errors'`：当 `datasets>=5.x` 与 `transformers==4.57.6`（依赖 `huggingface_hub==0.36.x`）混装时触发；按 `requirements.txt` 锁定 `datasets==3.6.0` 即可解决。

### AI 使用策略报告（2026 蚂蚁开源轻训营要求）
在本任务的开发过程中，我结合 AI 编码助手完成了数据去重审计脚本、官方 SciFact 评测指标实现与中英双语文档整理；但所有关键工程与科研决策均经过真机实测校验与人工纠偏：例如在数据构造阶段通过强制零泄露断言拦截了 SciFact 官方原始训练集与 Dev 之间 2 条隐藏重复论断（ID `871`/`1291`），在 H100 环境调试阶段定位并修复了 `transformers 5.x` 与 `flash-linear-attention` 依赖冲突、`datasets 5.2` 与 `huggingface_hub 0.36` 冲突以及 `token_type_ids` 透传报错；此外特意放弃了“构造人工 LLM 合成理由字段”的建议，坚持采用 Evidence-First 纯索引 JSON 目标，从而保证 100% 真实同行评审标注且零合成噪声。
