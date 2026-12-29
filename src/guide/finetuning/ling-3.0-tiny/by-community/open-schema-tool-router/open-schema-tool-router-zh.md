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

- 感谢 [@loulanrevo](https://github.com/loulanrevo) 提供此微调用例。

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

# 通用工具调用路由（Open-Schema Tool Router）：单卡原生 BF16 LoRA 微调 Ling-3.0-tiny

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

在常见的 Agent 网关中，可用工具并非固定的几个函数，而是每次请求动态传入任意的 OpenAI Tools JSON Schema。这个微调任务在关闭思考模式（`enable_thinking=False`）以控制延迟的前提下，对 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 执行单卡原生 BF16 LoRA 微调，让模型做好三类路由行为：

- 从动态候选工具中准确选择函数，并按声明的 Schema 提取必填与隐含参数，避免编造未声明参数。
- 当用户请求包含多个目标或操作时，在同一轮中完整输出多路并行 `<tool_call>` 调用。
- 当候选工具无法解决用户问题或缺少必要参数时，克制不调用无关工具，直接以自然语言说明或追问。

本教程基于单张 24GB 显存 GPU（作者在 ModelScope 免费 NVIDIA A10 22.3 GB 上完成训练，我们在 NVIDIA L4 22.0 GB 上完成独立复测），全部使用公开开源数据集做零泄露清洗，并通过纯 PyTorch 补丁免去 4-bit 量化，在原生 BF16 下完成 400 步微调（峰值显存 17.61 GB，耗时 40.8 分钟）。

使用官方 `bfcl-eval==2026.3.23` 评测器全量无缺失对比微调前后表现，BFCL 标准集 4 类工具调用等权准确率由 86.56% 提升至 91.56%，无关问题防乱调准确率由 66.25% 提升至 85.42%；BFCL 真实用户集加权汇总由 73.79% 提升至 76.81%；400 题留出未见工具集由 64.75% 提升至 74.25%。

![Ling-3.0-tiny 通用工具调用路由微调前后评测对比](../../../../../resources/assets/open-schema-tool-router/evaluation-before-after-zh.png)

+++

## 2. 注意事项

- 训练集 3,200 条全部来自英文开源数据集。独立复测表明，微调后模型在全中文工具 Schema 上的结构化 `<tool_call>` 能力保持稳定，但在触发无关问题纯文本拒答时偶发切换为英文回复；此外在中文请求缺失必填参数时，基座与微调模型仍可能传入空字符串触发调用，若面向中文线上场景使用，建议补充中文拒答与缺参追问样本。
- 训练集包含 30% 的无关拒答负例，大幅降低了误调用率，但在用户口语表述与工具描述术语差异较大时可能出现轻度过度拒答。落地时可根据业务对误触发和漏触发的容忍度调整负例占比。
- 合并权重后的单请求平均耗时从 3.57 秒降至 2.52 秒，主要源于微调后模型减少了工具调用前的寒暄文本和无关拒答时的冗长解释（平均输出长度由 69.0 tokens 降至 48.3 tokens）；单 token 推理加速则来自 `train/fused_moe_patch.py` 对 128 路专家计算的融合优化。
- 面向涉及资金、写入或删除等高风险工具的生产网关时，仍需在宿主工程层配置白名单、参数校验与二次确认，不可仅依赖模型路由输出。

+++

## 3. 模型与微调框架介绍

`Ling-3.0-tiny` 总参数量 7.9B、单 token 激活 1.3B，由 1 层稠密 MLP 与 23 层 MoE（128 路路由专家 Top-8 激活加 1 路共享专家）以及混合注意力（18 层 KDA 线性注意力与 6 层 MLA 潜注意力）构成。本教程使用 `Transformers + PEFT` 在原生 BF16 精度下微调，并通过 [`train/fused_moe_patch.py`](train/fused_moe_patch.py) 解决单卡 24GB GPU 上的三个工程瓶颈：

| 瓶颈 | 原因 | 本方案处理方式 | 实测效果 |
| :--- | :--- | :--- | :--- |
| 默认 MoE 前向较慢 | 原生代码用 Python 循环遍历 128 个专家矩阵并频繁触发 GPU 到 CPU 同步 | 使用 PyTorch 原生 `torch._grouped_mm` 打包全部 23 层冻结路由专家，零额外显存拷贝 | `bs=1` 提速约 1.4× 至 1.8×，`bs=16` 提速约 3.3×，贪心输出与原版一致 |
| 输出层峰值显存过高 | 词表大小 157,184，对长序列全量计算 `lm_head` 会瞬时占用约 2.6 GB 显存 | 推理时仅投影末位 token；训练时仅对监督回复部分（`labels != -100`）计算输出层与损失 | 免去 4-bit 量化，单卡 24GB GPU 原生 BF16 训练峰值显存 17.61 GB |
| 小样本微调稀疏路由易失稳 | 对 128 个路由专家与门控权重同时挂 LoRA 容易破坏原有路由均衡 | 仅对 234 个非路由模块挂载 LoRA（`r=32, lora_alpha=64`，21.65M 参数），严格冻结全部路由专家与门控 | 验证损失平稳收敛，400 步约 40.8 分钟完成，第 300 步取得最优检查点 |

公开模型与数据集资产汇总如下：

| 资产 | 链接与说明 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) |
| 微调 LoRA 权重与训练集 | [GitHub Release (`open-schema-tool-router-v1`)](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1)（含 86.67 MB `adapter_model.safetensors` 与 3,200 条 `train.jsonl`，亦可通过 `data/build_dataset.py` 确定性重建） |
| 仓库内置验证与留出测试集 | [`data/val.jsonl`](data/val.jsonl)（250 条未见工具验证集）、[`data/heldout_test_eval.jsonl`](data/heldout_test_eval.jsonl)（400 条留出未见工具测试集）、[`data/dataset_stats.json`](data/dataset_stats.json)（零泄露校验与 SHA-256） |
| 官方基准评测套件 | UC Berkeley BFCL v4（`bfcl-eval==2026.3.23`，含 1,240 题 Non-Live Python 与 2,251 题 Sealed Live） |

+++

## 4. 设备要求

| 项目 | 配置与实测信息 |
| :--- | :--- |
| 显卡 | 单张 24GB 显存 GPU（作者在 ModelScope 免费 NVIDIA A10 22.3 GB 实测，亦在 Google Colab NVIDIA L4 22.0 GB 复现推理通过） |
| 显存占用 | 原生 BF16 推理静态占用 14.71 GB（合并权重后不变）；原生 BF16 LoRA 训练峰值 17.61 GB |
| 耗时参考 | 400 步完整训练约 40.8 分钟（单卡 A10） |
| 软件环境 | Linux、Python 3.12、PyTorch 2.13+（CUDA 13.0，需支持 `torch._grouped_mm`）、`transformers==4.57.6`、`peft==0.18.1`、`flash-linear-attention==0.4.2` |

表格中的配置是作者原始实验服务器配置。如果你希望在显存更小的消费级设备或 Mac 上进行实验，可以参考最后一节的「轻量级设备要求」。

+++

## 5. 任务分析

### 数据构造与零泄露校验

本教程不使用人工模板，3,200 条训练样本全部清洗自公开工具调用数据集：正例 2,240 条（70%）来自 ToolACE 与 xLAM-60k，覆盖单工具、多选一、多路并行及多工具并行组合；负例 960 条（30%）来自 Hammer 近领域拒答与 When2Call 拒答及缺参追问，并对 20% 的 Hammer 负例随机掩码工具名以防模型死记硬背。

构造脚本 `data/build_dataset.py` 将训练候选池与全部 BFCL v4 单轮考题（5,980 个规范化工具名变体与 3,399 条问句）及本地验证和留出集（2,588 个变体与 650 条问句）逐一比对，剔除所有规范化工具名重合样本及词级 Jaccard 相似度不低于 0.6 的近似问句，确认工具重合数与问句重合数均为 0。

### 输入与输出行为

在未经微调时，基座模型在这个任务上容易出现三类失误：在无匹配工具时强行塞入无关参数触发调用、在工具调用前附带冗余寒暄并编造未声明参数、以及多路并行请求下遗漏工具。经过微调后，模型直接使用 `Ling-3.0-tiny` 原生 `<tool_call>` 格式输出合规调用，或在无匹配工具时以简短文本直接拒答：

```text
# Example 1: Parallel multi-tool call
User: Check the current weather in Tokyo and Paris, and convert 150 USD to JPY.
Assistant:
<tool_call>weather.get_current
<arg_key>city</arg_key>
<arg_value>Tokyo</arg_value>
</tool_call>
<tool_call>weather.get_current
<arg_key>city</arg_key>
<arg_value>Paris</arg_value>
</tool_call>
<tool_call>fx.convert
<arg_key>amount</arg_key>
<arg_value>150</arg_value>
<arg_key>from_currency</arg_key>
<arg_value>USD</arg_value>
<arg_key>to_currency</arg_key>
<arg_value>JPY</arg_value>
</tool_call>

# Example 2: Irrelevance refusal (only is_palindrome is provided)
User: What is the 30th Fibonacci number?
Assistant:
I cannot use `is_palindrome` to answer this question because the required operation is unsupported.
```

### 目录结构

```text
open-schema-tool-router/
├── open-schema-tool-router-zh.ipynb   # Chinese end-to-end notebook (compiled from src/)
├── open-schema-tool-router.ipynb      # English end-to-end notebook
├── requirements.txt                   # Pinned compatible Python dependencies
├── infer.py                           # Merged BF16 inference demo (single / parallel / refusal)
├── data/
│   ├── build_dataset.py               # Zero-leakage dataset builder (3,200 real rows)
│   ├── collectors.py                  # Public dataset loaders and schema normalizers
│   ├── dataset_stats.json             # Dataset counts, zero-leakage proof, and SHA-256 digests
│   ├── sample_train_10.jsonl          # 10 sample training rows covering all sub-types
│   ├── val.jsonl                      # 250 unseen-tool validation cases
│   └── heldout_test_eval.jsonl        # 400 frozen unseen-tool held-out test cases
├── train/
│   ├── train_config.yaml              # Training hyperparameters and Surgical MoE LoRA config
│   ├── fused_moe_patch.py             # FusedMoE (torch._grouped_mm) and FastLMHead patch
│   └── train_lora.py                  # Single-GPU native BF16 completion-only LoRA trainer
├── eval/
│   ├── schema_utils.py                # OpenAI Tools schema normalizer and <tool_call> parser
│   ├── bfcl_ast_eval.py               # Local AST evaluator and error breakdown diagnostics
│   ├── bfcl_official_data.py          # Official BFCL v4 Non-Live / Live JSONL exporter
│   ├── eval_bfcl.py                   # Resumable evaluator with bs=1 latency probe and OOM guard
│   └── official_bfcl_rescore.py       # CPU-only official bfcl-eval==2026.3.23 ast_checker scorer
└── results/
    └── eval_summary.json              # Base vs Fine-Tuned tri-track official benchmark summary
```

+++

## 6. 操作步骤

### 6.1 初始化路径与检查依赖

先初始化工作目录与环境变量。`Ling-3.0-tiny` 的远程建模代码要求 `transformers==4.57.6`，安装 `flash-linear-attention==0.4.2`、`fla-core==0.4.2` 与 `bfcl-eval==2026.3.23` 时均需加 `--no-deps`，防止依赖解析器把 `transformers` 自动升级到 `5.x`。

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# Auto-locate this recipe directory whether launched from repo root or recipe folder
NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "by-community" / "open-schema-tool-router"
    if (cand / "train" / "train_lora.py").exists():
        NB_DIR = cand

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
WORK_DIR = NB_DIR / "work_run"
ADAPTER_DIR = WORK_DIR / "lora_r32_bf16" / "best_adapter"
RES_DIR = WORK_DIR / "results"
for d in (WORK_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Override with a local cached path if already downloaded (e.g., ModelScope cache)
MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
PYTHON_BIN = os.environ.get("LING_PYTHON", sys.executable)
EVAL_BATCH_SIZE = 8

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
print(f"Python Bin : {PYTHON_BIN}")
```

```{code-cell} ipython3
# Uncomment on a fresh environment to install pinned dependencies:
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install base deps")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "bfcl-eval==2026.3.23"], "install bfcl-eval")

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

### 6.2 校验数据并导出官方 BFCL 考卷

先核对仓库内置验证集 `data/val.jsonl`（250 条）与留出测试集 `data/heldout_test_eval.jsonl`（400 条）的 SHA-256 指纹（统一按 LF 换行符校验，兼容 Linux、macOS 与 Windows 检出），再从官方 BFCL v4 数据导出 1,240 题 Non-Live 标准集与 2,251 题 Sealed Live 真实用户集。本仓库不打包第三方 BFCL 考题与评测代码；运行本步、数据重建脚本 `data/build_dataset.py` 或步骤 6.5 官方判分前，请先安装 `pip install --no-deps bfcl-eval==2026.3.23`，或从 [UC Berkeley Gorilla BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) 获取官方 BFCL v4 目录并通过环境变量 `BFCL_ROOT`（或 `--bfcl-root` 参数）指定路径。完整训练集 `data/train.jsonl`（3,200 条）可从 [GitHub Release (`open-schema-tool-router-v1`)](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1) 下载解压到 `data/`，也可运行 `data/build_dataset.py` 从开源数据确定性重建。

```{code-cell} ipython3
EXPECTED_SHA = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))["sha256"]


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


for fn in ("val.jsonl", "heldout_test_eval.jsonl"):
    p = DATA_DIR / fn
    got = sha256_lf(p)
    assert got == EXPECTED_SHA[fn], f"SHA-256 mismatch on {fn}: {got}"
    print(f"[SHA OK] {fn:26s} {got[:16]}...")

TRAIN_FILE = DATA_DIR / "train.jsonl"
if TRAIN_FILE.exists():
    got_raw = hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()
    got_lf = sha256_lf(TRAIN_FILE)
    matched = EXPECTED_SHA["train.jsonl"] in (got_raw, got_lf)
    print(f"[Train ] Found {TRAIN_FILE} (sha256={got_lf[:16]}..., match_ref={matched})")
else:
    print(
        "[Train ] data/train.jsonl not found yet. Download from GitHub Release or build via:\n"
        f"  {PYTHON_BIN} {DATA_DIR / 'build_dataset.py'} --raw-cache-dir <raw_cache> --bfcl-root <bfcl_dir> --out-dir {DATA_DIR}"
    )

NONLIVE_CASES = WORK_DIR / "bfcl_v4_nonlive_1240.jsonl"
LIVE_CASES = WORK_DIR / "bfcl_v4_live_python_2251.jsonl"
HELDOUT_CASES = DATA_DIR / "heldout_test_eval.jsonl"

if not NONLIVE_CASES.exists() or not LIVE_CASES.exists():
    bfcl_source = os.environ.get("BFCL_ROOT", "")
    if not bfcl_source:
        import importlib.util

        spec = importlib.util.find_spec("bfcl_eval")
        if spec is None or not spec.origin:
            raise RuntimeError(
                "Official BFCL v4 package not found. Install it via `pip install --no-deps bfcl-eval==2026.3.23` "
                "or set BFCL_ROOT to a downloaded Gorilla BFCL directory."
            )
        bfcl_source = str(Path(spec.origin).resolve().parent / "data")
    run_stream(
        [
            PYTHON_BIN,
            EVAL_DIR / "bfcl_official_data.py",
            "--wheel", bfcl_source,
            "--extract-dir", WORK_DIR / "bfcl_extract",
            "--out-dir", WORK_DIR,
        ],
        "export official BFCL v4 exam files",
    )
else:
    print(f"[Exam  ] Ready: {NONLIVE_CASES.name}, {LIVE_CASES.name}")
```

+++

### 6.3 评测原生基线模型

在未微调的原生 `Ling-3.0-tiny`（BF16 + FusedMoE，关闭思考模式）上跑完三套考卷共 3,891 题并记录 `bs=1` 单请求延迟基线。`eval/eval_bfcl.py` 支持断点续跑，并在提示词超过 2,500 tokens 时自动切单条推理以防 24GB 显存溢出。

```{code-cell} ipython3
def run_eval(cases_file, out_dir, adapter=None, desc="", skip_probe=False):
    cmd = [
        PYTHON_BIN,
        EVAL_DIR / "eval_bfcl.py",
        "--model-id", MODEL_ID,
        "--custom-cases-file", cases_file,
        "--out-dir", out_dir,
        "--batch-size", str(EVAL_BATCH_SIZE),
    ]
    if adapter is not None:
        cmd += ["--adapter", str(adapter)]
    if skip_probe:
        cmd += ["--skip-latency-probe"]
    run_stream(cmd, desc)


run_eval(NONLIVE_CASES, RES_DIR / "base_nonlive", None, "Base: BFCL Standard Non-Live (1,240)")
run_eval(HELDOUT_CASES, RES_DIR / "base_heldout", None, "Base: Unseen-Tool Held-Out (400)")
run_eval(LIVE_CASES, RES_DIR / "base_live", None, "Base: BFCL Real-User Live (2,251)", skip_probe=True)
```

+++

### 6.4 启动单卡原生 BF16 LoRA 微调

训练超参记录在 [`train/train_config.yaml`](train/train_config.yaml) 中：`r=32`、`lora_alpha=64`，挂载 234 个注意力与共享专家模块（共 21.65M 可训练参数，0 路由专家与 0 门控层），3,200 条训练样本运行 2 轮共 400 步（有效批次 16，`lr=1e-4` 余弦退火），仅对回答部分计算交叉熵损失，每 50 步在 250 条验证集上选优（第 300 步取得最优验证损失 `0.1161`，峰值显存 17.61 GB）。

```{code-cell} ipython3
assert TRAIN_FILE.exists(), f"Missing {TRAIN_FILE}. Please download from GitHub Release or build via data/build_dataset.py."

if not (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [
            PYTHON_BIN,
            TRAIN_DIR / "train_lora.py",
            "--model-id", MODEL_ID,
            "--train-file", TRAIN_FILE,
            "--val-file", DATA_DIR / "val.jsonl",
            "--out-dir", WORK_DIR / "lora_r32_bf16",
            "--rank", "32",
            "--alpha", "64",
            "--epochs", "2.0",
            "--lr", "1e-4",
            "--batch-size", "4",
            "--grad-accum", "4",
            "--eval-steps", "50",
            "--seed", "42",
        ],
        "Train BF16 LoRA",
    )
else:
    print(f"[Train] Reusing existing adapter: {ADAPTER_DIR}")
```

+++

### 6.5 微调后合并权重复测与官方 `bfcl-eval` 判分

评测前通过 `merge_and_unload()` 将 LoRA 合并回 BF16 基座再应用 FusedMoE 补丁，消除运行期适配器额外开销；全部预测生成后调用 `eval/official_bfcl_rescore.py` 在 CPU 上执行官方 `bfcl-eval==2026.3.23` 判分（自动定位已安装的 `bfcl_eval` 或环境变量 `BFCL_ROOT` 指向的官方 BFCL 目录）。

```{code-cell} ipython3
run_eval(NONLIVE_CASES, RES_DIR / "ft_nonlive", ADAPTER_DIR, "Fine-Tuned: BFCL Standard Non-Live (1,240)")
run_eval(HELDOUT_CASES, RES_DIR / "ft_heldout", ADAPTER_DIR, "Fine-Tuned: Unseen-Tool Held-Out (400)")
run_eval(LIVE_CASES, RES_DIR / "ft_live", ADAPTER_DIR, "Fine-Tuned: BFCL Real-User Live (2,251)", skip_probe=True)

for suite, b_dir, f_dir, out_name in [
    ("nonlive", RES_DIR / "base_nonlive", RES_DIR / "ft_nonlive", "official_nonlive.json"),
    ("live", RES_DIR / "base_live", RES_DIR / "ft_live", "official_live.json"),
]:
    run_stream(
        [
            PYTHON_BIN,
            EVAL_DIR / "official_bfcl_rescore.py",
            "--suite", suite,
            "--pred", f"Base={b_dir / 'predictions.jsonl'}",
            "--pred", f"Fine-Tuned={f_dir / 'predictions.jsonl'}",
            "--out", RES_DIR / out_name,
        ],
        f"official bfcl-eval {suite}",
    )
```

+++

### 6.6 单条推理样例对照

运行独立脚本 [`infer.py`](infer.py)，分别使用原生基座与合并后的微调权重演示单工具类型抽取、多路并行调用和无关问题拒答三个场景：

```{code-cell} ipython3
# 1) Base model inference demo
run_stream([PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID], "Infer Demo (Base)")

# 2) Merged fine-tuned LoRA inference demo
if (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID, "--adapter", ADAPTER_DIR],
        "Infer Demo (Fine-Tuned)",
    )
```

+++

## 7. 典型结果

下表数据直接来自已归档的完整实测汇总 [`results/eval_summary.json`](results/eval_summary.json)（官方 `bfcl-eval==2026.3.23` 判分，全量 3,891 题零缺失）：

| 评测维度（官方 `bfcl-eval` 判分） | 原生基线 (Base) | 微调后 (Fine-Tuned) | 净提升 |
| :--- | :---: | :---: | :---: |
| BFCL 标准集：工具调用准确率（1,000 题，官方 4 类等权） | 86.56% | 91.56% | +5.00% |
| `simple_python` (400) / `multiple` (200) | 88.75% / 89.50% | 94.25% / 94.50% | +5.50% / +5.00% |
| `parallel` (200) / `parallel_multiple` (200) | 85.50% / 82.50% | 88.50% / 89.00% | +3.00% / +6.50% |
| BFCL 标准集：无关问题防乱调（240 题，官方单列） | 66.25% | 85.42% | +19.17% |
| BFCL 标准集：全量加权汇总（1,240 题） | 82.98% | 90.81% | +7.83% |
| BFCL 真实用户集：工具调用准确率（1,351 题，官方加权） | 73.13% | 75.35% | +2.22% |
| BFCL 真实用户集：无关防乱调 (884) / 相关触发 (16) | 74.89% / 68.75% | 78.96% / 81.25% | +4.07% / +12.50% |
| BFCL 真实用户集：全量加权汇总（2,251 题） | 73.79% | 76.81% | +3.02% |
| 留出未见工具集：整体准确率 / 防乱调（400 题） | 64.75% / 53.33% | 74.25% / 79.17% | +9.50% / +25.84% |
| 合并权重 `bs=1` 推理延迟（mean / p95） | 3.57s / 12.07s | 2.52s / 5.19s | -29.5% / -57.0% |

执行以下单元格可从本地 JSON 直接打印分项摘要：

```{code-cell} ipython3
summary = json.loads((NB_DIR / "results" / "eval_summary.json").read_text(encoding="utf-8"))
nl = summary["track1_official_nonlive"]["runs"]
lv = summary["track3_official_live"]["runs"]
ho = summary["track2_heldout_unseen_tools"]
lat = summary["latency_bs1_merged_bf16"]["nonlive_16case_probe"]

print("=" * 78)
print(f"{'Metric':<44} {'Base':>10} {'Fine-Tuned':>12} {'Delta':>9}")
print("-" * 78)
rows = [
    ("BFCL Standard AST (official, 4-cat)", nl["Base"]["nonlive_ast_unweighted_python"], nl["Fine-Tuned"]["nonlive_ast_unweighted_python"]),
    ("BFCL Standard Irrelevance (240)", nl["Base"]["per_category"]["irrelevance"]["acc"], nl["Fine-Tuned"]["per_category"]["irrelevance"]["acc"]),
    ("BFCL Standard Weighted Overall (1,240)", nl["Base"]["micro_sample_weighted"], nl["Fine-Tuned"]["micro_sample_weighted"]),
    ("BFCL Real-User Live AST (official, 1,351)", lv["Base"]["live_ast_weighted"], lv["Fine-Tuned"]["live_ast_weighted"]),
    ("BFCL Real-User Irrelevance (884)", lv["Base"]["per_category"]["live_irrelevance"]["acc"], lv["Fine-Tuned"]["per_category"]["live_irrelevance"]["acc"]),
    ("BFCL Real-User Relevance (16)", lv["Base"]["per_category"]["live_relevance"]["acc"], lv["Fine-Tuned"]["per_category"]["live_relevance"]["acc"]),
    ("BFCL Real-User Weighted Overall (2,251)", lv["Base"]["micro_sample_weighted"], lv["Fine-Tuned"]["micro_sample_weighted"]),
    ("Unseen-Tool Held-Out Overall (400)", ho["Base"]["overall_accuracy_pct"], ho["Fine-Tuned"]["overall_accuracy_pct"]),
]
for name, b, f in rows:
    print(f"{name:<44} {b:>9.2f}% {f:>11.2f}% {f - b:>+8.2f}%")
print("-" * 78)
print(
    f"Single-Request Latency (mean / p95 / tok): "
    f"Base {lat['Base']['mean_ms']}ms / {lat['Base']['p95_ms']}ms / {lat['Base']['mean_gen_tokens']} tok  ->  "
    f"FT {lat['Fine-Tuned']['mean_ms']}ms / {lat['Fine-Tuned']['p95_ms']}ms / {lat['Fine-Tuned']['mean_gen_tokens']} tok"
)
print("=" * 78)
```

我们在 NVIDIA L4（22GB）上对公开托管的 LoRA 权重进行了独立复现：5 题 `fused_moe_patch.py` 与原生 Eager 路径的贪心输出 100% 一致，实测推理提速 1.43× 至 1.86×；在 70 题独立复测集（30 题分层抽样自 `heldout_test_eval.jsonl` 加 40 题零重合全新合成对抗与全中文工具题）上，总体准确率由 75.7% 提升至 82.9%，平均响应耗时降低 26.5%。

+++

## 8. 常见问题与进阶方向

### 轻量级设备要求

1. 复现全精度实验所需的最低硬件与改动（BF16 基座 + 原生 `r=32`）：
   - 全精度推理静态显存约 14.71 GB，加上 KV Cache 需 20GB 至 24GB 显存显卡（如 NVIDIA A10 24GB、L4 22GB、RTX 3090/4090 24GB）。
   - 全精度训练在开启梯度检查点、`paged_adamw_8bit` 与 `masked_completion_lm_head` 时峰值显存约 17.61 GB；若在 22GB 显卡（如 Colab L4）上微调，建议将 `--batch-size` 从 `4` 降至 `2` 并将 `--grad-accum` 从 `4` 升至 `8`，保持有效批次大小 16 不变。
2. 更轻量设备的替代路径（16GB 显存 GPU 或 16GB 统一内存 Mac）：
   - 在 15GB 至 16GB CUDA GPU（如免费 T4）上，可将 `train/train_lora.py` 的底座加载切换为 `bitsandbytes` 4-bit NF4 量化并下调 `--rank 8 --alpha 16`、`--batch-size 1 --grad-accum 16`（需关闭仅适用于 BF16 冻结权重的 `fused_moe_patch`）；若仅复现推理，也可直接加载合并后的 4-bit 量化权重。
   - 在 Apple Silicon Mac（16GB 及以上统一内存）上，可先在 CPU/GPU 侧执行 `merge_and_unload()` 导出合并权重，再通过 `mlx_lm.convert --q-bits 4` 转为 4-bit MLX 格式进行本地低延迟推理，或参考本仓库的 [mac-mlx-payment-lora-zh.ipynb](../../mac-mlx-payment-lora-zh.ipynb) 使用 AReno MLX 4-bit QLoRA（`--q4 --lora-rank 8 --batch-size 1 --mini-bs 1`）微调。

### 常见复现报错排查

- 导入 `fla` 时报 `ImportError: cannot import name 'PreTrainedConfig'`：原因是安装了新版 `flash-linear-attention`（0.6.x），它要求 `transformers 5.x`，而 `Ling-3.0-tiny` 的远程建模代码需要 `transformers==4.57.6`。执行 `pip uninstall -y transformers flash-linear-attention fla-core` 后，先安装 `transformers==4.57.6`，再执行 `pip install --no-deps flash-linear-attention==0.4.2 fla-core==0.4.2` 即可解决。
- 直接使用 `AutoPeftModelForCausalLM` 加载发布的权重报路径不存在：因为 Release 中 `adapter_config.json` 记录了训练机上的本地缓存路径，请参照 `infer.py` 先加载官方 `inclusionAI/Ling-3.0-tiny`，再调用 `PeftModel.from_pretrained(base_model, adapter_dir)` 挂载适配器。
- 旧版 PyTorch 缺少 `torch._grouped_mm`：`train/fused_moe_patch.py` 内置了分块 `torch.bmm` 回退路径，但为获得最佳训练速度，建议使用 PyTorch 2.13 及以上版本。

### 进阶调优方向

- 补充中英文双语拒答与缺参样本：在现有 3,200 条训练集基础上加入 300 至 500 条中文无关拒答和中文缺失必填参数追问样本，可消除中文拒答时的英文漂移，并改善中文缺参传入空字符串的问题。
- 按业务场景校准拒答比例：如果业务工具描述较简略、更看重工具召回率，可将无关负例占比从 30% 下调至 15% 至 20%，减少术语字面差异引起的过度拒答。
- 扩展多轮工具交互：本配方聚焦单轮工具路由，后续可结合工具执行结果回传（`role="tool"`）构造多轮调用与纠错微调集。
