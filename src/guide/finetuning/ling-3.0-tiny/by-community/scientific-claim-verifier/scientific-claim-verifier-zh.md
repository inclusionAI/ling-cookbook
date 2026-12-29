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

# 科学声明核查与论文证据句定位：单卡原生 BF16 LoRA 微调 Ling-3.0-tiny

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

在科研文献检索与学术问答场景中，未微调的通用小模型在面对「检索回来的论文摘要词面高度重合、但并未真正支持或反驳待核查声明」的情况时，容易编造引用句号或强行给出肯定结论。本教程在关闭思考模式（`enable_thinking=False`）下，使用单卡原生 BF16 LoRA 微调 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)，完成句子级证据定位与三分类事实核查：

- 输入一条待核查的科学声明和一篇按句编号（`[0], [1], ...`）的论文摘要，模型按「先输出最少量的直接证据句索引列表 `evidence_sentences`（至多 3 句、升序），再输出核查结论 `verdict`（`SUPPORT`、`CONTRADICT` 或 `NOT_ENOUGH_INFO`）」的顺序返回严格 JSON。
- 当摘要缺少直接证据、或检索召回了同主题但考核指标无关的干扰摘要时，稳定输出 `{"evidence_sentences": [], "verdict": "NOT_ENOUGH_INFO"}`。
- 在官方同行评审基准 AllenAI SciFact（去重零泄漏划分，单卡训练峰值显存 18.74 GB、232 步耗时 12.1 分钟）上，SciFact Dev 全量 339 题三分类宏 F1 由 45.83% 提升至 77.66%，150 题 BM25 高词面重合干扰摘要拒答准确率由 22.67% 升至 86.67%；在 60 题独立云端复测（30 道 SciFact 未见文献与硬负例 + 30 道全新跨学科合成摘要）中，立场判断宏 F1 由 57.9% 提升至 95.2%（全新跨学科集达 100.0%），证据不足样本的幻觉率由 80.0% 降至 4.0%。

![Ling-3.0-tiny 科学声明核查微调前后评测对比](../../../../../resources/assets/scientific-claim-verifier/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 训练、评测与单条推理加载 `Ling-3.0-tiny` 时，必须显式传入 `attn_implementation="eager"`（本目录 `train/train_lora.py`、`eval/eval_scifact.py` 与 `infer.py` 均已补齐）。云端实测表明，漏传该参数会使单条无填充输入下的部分样本出现注意力掩码偏差并改变核查结果。
- 官方 AllenAI SciFact 语料为英文生物医学 PubMed 摘要（尽管独立复测显示该微调权重在半导体、材料、经济学等全新英文跨学科摘要上同样具备良好泛化能力）；若应用于中文科研文献、金融研报或法律合同核查，建议按相同 JSON 格式补充 300 至 500 条中文领域样本续训。
- 构建脚本 `data/build_dataset.py` 在审计原始 SciFact 数据时发现官方 `claims_train.jsonl` 与 `claims_dev.jsonl` 存在 2 条规范化文本完全重合的声明（原始 ID `871`、`1291`），已在切分前自动剔除并记录于 `data/dataset_stats.json`。
- 在严肃科研审稿或临床循证辅助系统中，模型输出的 `evidence_sentences` 句号应作为原文高亮溯源线索交由人工复核，不应直接替代专业结论。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数量 7.9B、单 token 激活 1.3B（1 层稠密 MLP + 23 层 128 专家 MoE + 18 层 KDA 线性注意力 + 6 层 MLA 潜注意力）。本方案基于 `Transformers + PEFT` 在原生 BF16 下配合 [`train/fused_moe_patch.py`](train/fused_moe_patch.py) 完成高效单卡训练：

- 利用 PyTorch 原生 `torch._grouped_mm` 将 23 层冻结路由专家打包为连续三维 BF16 张量缓冲区，消除 Python 逐专家循环开销，232 步训练在单卡上仅需约 12 分钟。
- 针对 157,184 大词表输出层，训练时仅对监督回复区间（`labels != -100`，平均约 18 tokens）计算 `lm_head` 投影与交叉熵，推理时仅投影末位 token，将原生 BF16 训练峰值显存控制在 18.74 GB。
- 冻结全部 128 路路由专家与路由门控，仅在 234 个注意力投影与共享专家模块上挂载 `r=16, lora_alpha=32` 的 LoRA（1,082.6 万可训练参数）。

公开资产与数据链接汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 LoRA 权重与训练集 | [GitHub Release (`yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora` v1.0.0)](https://github.com/yaodong-shen/ling-3.0-tiny-scientific-claim-verifier-lora/releases/tag/v1.0.0)（38.2 MiB 权重与 926 条零重叠训练集） |
| 仓库内置验证与评测集 | [`data/val.jsonl`](data/val.jsonl)（127 条验证集）、[`data/test_scifact_dev.jsonl`](data/test_scifact_dev.jsonl)（339 条官方 Dev）、[`data/test_hard_neg_nei.jsonl`](data/test_hard_neg_nei.jsonl)（150 条未见文献 BM25 硬负例） |
| 上游公开基准 | AllenAI SciFact（Wadden et al., EMNLP 2020） |

+++

## 4. 设备要求

| 项目 | 配置与实测门槛 |
| :--- | :--- |
| 训练与全精度评测显卡 | 作者原始实验使用单张 NVIDIA H100（80 GB）；因原生 BF16 训练峰值显存仅 18.74 GB，单张 24 GB 显卡（RTX 3090 / 4090 / A10 / L4）亦可直接复现 |
| 轻量推理显卡 | 单张免费 Colab T4（15 GB）在 4-bit NF4 下静态显存仅占约 4.5 GB |
| 耗时参考 | 232 步训练约 12.1 分钟（含首次 Triton KDA 编译）；339 + 150 题热态批量评测约 33 秒 |
| 软件环境 | Linux、Python 3.11/3.12、PyTorch 2.6+、`transformers==4.57.6`、`peft==0.18.1`、`datasets==3.6.0`、`flash-linear-attention==0.4.2`（见 [`requirements.txt`](requirements.txt)） |

表格中的配置包含作者原始服务器实测参数。如果你希望在 24 GB 消费级显卡或 15 GB 免费 T4 / Apple Silicon Mac 上运行，可一并参考第 8 节的轻量级配置建议。

+++

## 5. 任务分析

### 输入与输出示例

以下示例展示了模型如何定位定量实验句子并识别与声明方向相反的结论：

```text
User:
Claim: 1 in 5 million in UK have abnormal PrP positivity.

Title: Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey.
Abstract:
[0] OBJECTIVE: To determine the prevalence of abnormal prion protein (PrP) in human appendixes in the United Kingdom.
...
[4] RESULTS: Of the 32,441 appendix samples, 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million), or about 1 in 2,000 people.

Assistant:
{"evidence_sentences": [4], "verdict": "CONTRADICT"}
```

在未经微调时，基座模型在遇到词面重合度高但缺少目标指标的摘要（如声明谈晶圆制造成本降低 18%，而摘要仅实测线电阻与电迁移寿命）时，容易被共有实体词吸引误判为 `SUPPORT`；微调后模型会先检查是否存在直接支撑句，找不到时输出空数组与 `NOT_ENOUGH_INFO`。

### 配套源码目录结构

```text
scientific-claim-verifier/
├── scientific-claim-verifier-zh.ipynb   # Chinese compiled notebook
├── scientific-claim-verifier.ipynb      # English compiled notebook
├── requirements.txt                     # Pinned Python dependencies
├── infer.py                             # Standalone 3-case verification demo CLI (eager attention)
├── data/
│   ├── build_dataset.py                 # Deterministic zero-leakage SciFact + BM25 hard-negative builder
│   ├── dataset_stats.json               # Split statistics, leakage audit & SHA-256 digests
│   ├── sample_train_10.jsonl            # 10 sample training rows
│   ├── val.jsonl                        # 127 disjoint validation pairs
│   ├── test_scifact_dev.jsonl           # 339 official SciFact Dev pairs
│   └── test_hard_neg_nei.jsonl          # 150 unseen-abstract BM25 hard-negative stress cases
├── train/
│   ├── train_config.yaml                # Hyperparameters and module configuration
│   ├── fused_moe_patch.py               # torch._grouped_mm FusedMoE & completion-only LM head patch
│   └── train_lora.py                    # Native BF16 LoRA trainer (eager attention)
├── eval/
│   ├── eval_scifact.py                  # Official SciFact rationalized F1 & NEI hallucination evaluator
│   └── plot_results.py                  # Chart plotting utility
└── results/                             # Archived Base and Fine-Tuned evaluation JSONs
```

+++

## 6. 操作步骤

### 步骤 1：初始化目录与检查运行环境

`Ling-3.0-tiny` 需要 `transformers==4.57.6`，安装 `flash-linear-attention==0.4.2` 与 `fla-core==0.4.2` 时请加上 `--no-deps`。

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "scientific-claim-verifier"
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
EVAL_BATCH_SIZE = 16  # Set to 4 or 8 on 24GB GPUs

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
print(f"Model ID   : {MODEL_ID}")
```

```{code-cell} ipython3
# Uncomment on a fresh GPU environment to install pinned dependencies:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install base deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")

run_stream(
    [
        PYTHON_BIN,
        "-c",
        "import torch, transformers, peft; "
        "print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, "
        "'| PEFT:', peft.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')",
    ],
    "verify environment",
)
```

### 步骤 2：校验测试集 SHA-256 并按需构建零泄漏训练集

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
```

### 步骤 3：运行基座评测与原生 BF16 LoRA 微调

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
        "Train Native BF16 LoRA",
    )
```

### 步骤 4：评测微调后模型并运行单条核查示例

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
    "3-Case Verification Demo",
)
```

+++

## 7. 典型结果

### 60 题独立云端复测（30 SciFact 未见文献与硬负例 + 30 全新跨学科合成摘要）

| 评测指标 | 微调前基座 | 微调后 LoRA | 净变化 |
| :--- | :---: | :---: | :---: |
| 严格 JSON 格式与句子索引范围合法率（60 题） | 91.7% | 100.0% | +8.3 pp |
| 三分类立场判断宏 F1（全量 60 题） | 57.9% | 95.2% | +37.3 pp |
| SciFact 未见文献与 BM25 硬负例宏 F1（30 题） | 52.8% | 89.8% | +37.0 pp |
| 全新跨学科合成摘要立场宏 F1（30 题） | 62.6% | 100.0% | +37.4 pp |
| 带句子级证据对齐的核查 F1（60 题） | 65.2% | 89.9% | +24.7 pp |
| 证据不足样本瞎凑证据幻觉率（越低越好） | 80.0% | 4.0% | -76.0 pp |

### 官方 SciFact Dev 全量（339 题）与 BM25 硬负例集（150 题）实测归档

| 评测维度 | 微调前基座 | 微调后（BF16 LoRA） | 净变化 |
| :--- | :---: | :---: | :---: |
| 严格 JSON Schema 合规率（SciFact Dev, n=339） | 79.35% | 100.00% | +20.65 pp |
| SciFact Dev 三分类准确率 / 宏 F1（n=339） | 52.80% / 45.83% | 79.35% / 77.66% | +26.55 / +31.83 pp |
| 官方 `abstract_label_only` / `abstract_rationalized` F1 | 62.07% / 48.66% | 78.46% / 63.95% | +16.39 / +15.29 pp |
| 未见文献子集（n=123）准确率 / 宏 F1 | 52.85% / 44.78% | 73.98% / 70.86% | +21.13 / +26.08 pp |
| BM25 硬负例压力集（n=150）防幻觉拒答准确率 | 22.67% | 86.67% | +64.00 pp |

```{code-cell} ipython3
summary = json.loads((NB_DIR / "results" / "eval_summary.json").read_text(encoding="utf-8"))
b_dev, f_dev = summary["base"]["scifact_dev_full"], summary["finetuned"]["scifact_dev_full"]
b_hn, f_hn = summary["base"]["hard_neg_nei_stress"], summary["finetuned"]["hard_neg_nei_stress"]
print(f"Archived SciFact Dev Macro-F1 : {b_dev['verdict_macro_f1']:.2f}% -> {f_dev['verdict_macro_f1']:.2f}%")
print(f"Archived BM25 Hard-Neg Reject : {b_hn['nei_rejection_accuracy']:.2f}% -> {f_hn['nei_rejection_accuracy']:.2f}%")
```

+++

## 8. 常见问题与进阶方向

### 轻量级设备适配方案

- 单卡 24 GB 显卡（RTX 3090 / 4090 / A10 / L4）复现原生 BF16 训练：峰值显存仅 18.74 GB，可直接运行；若系统占用较高，可将 `--optim` 设为 `paged_adamw_8bit` 或将 `--batch-size 2 --grad-accum 8`（保持有效批大小 16 不变），评测时将 `EVAL_BATCH_SIZE` 设为 `4`。
- 单卡 15 GB Colab T4 或 16 GB Apple Silicon Mac 推理：在 Colab T4 上可通过 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")` 配合 `attn_implementation="eager"` 加载本 LoRA 权重直接完成复测（显存占用约 4.5 GB）；在 Mac 上可先在 GPU 机器执行 `merge_and_unload()` 导出合并权重后转为 4-bit MLX 格式运行。

### 常见报错排查

- `ValueError: The following model_kwargs are not used by the model: ['token_type_ids']`：`Ling-3.0-tiny` 分词器默认返回 `token_type_ids`，调用分词接口时需传入 `return_token_type_ids=False`（`eval/eval_scifact.py` 与 `infer.py` 已内置处理）。
- `ImportError: cannot import name 'BucketNotFoundError' from 'huggingface_hub.errors'`：按 [`requirements.txt`](requirements.txt) 锁定 `datasets==3.6.0` 与 `transformers==4.57.6` 即可解决版本兼容问题。
