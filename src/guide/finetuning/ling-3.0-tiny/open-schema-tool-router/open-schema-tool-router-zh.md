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

# 通用工具调用路由（Open-Schema Tool Router）：单卡 A10 原生 BF16 LoRA 微调 Ling-3.0-tiny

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

## 1. 场景与目标

在真实的 Agent 业务中，模型面对的工具往往不是固定写死的 3～5 个函数，而是**每次请求动态传入任意 OpenAI Tools 工具定义（Open-Schema）**。在关闭长思考、追求低延迟响应（`enable_thinking=False`）的条件下，通用工具路由模型需要同时做好三件事：

1. **选对工具、填对参数**：从任意候选工具定义中选出正确函数，并准确抽取必填及隐含参数；
2. **多工具并行调用**：当用户一句话包含多个查询或操作目标时，一次性完整输出多个 `<tool_call>` 调用，不漏调、不错调；
3. **没有合适工具时不乱调用（防幻觉拒答）**：当候选工具无法解决用户问题、或缺少无法推断的关键参数时，忍住不乱调工具，直接用自然语言回复或追问。

本教程基于单张免费云端 **NVIDIA A10 (24GB)**，全部采用**公开开源工具调用数据集**（ToolACE、xLAM-60k、Hammer、When2Call）进行严格零泄露清洗，通过对 MoE 推理与训练做轻量级纯 PyTorch 优化，**无需 4-bit 量化**即可用**原生 BF16 LoRA**（峰值显存 **17.61 GB**，耗时 **40.8 分钟**）完成 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)（7.89B 总参数 / 1.38B 激活参数）微调。

评测采用函数调用领域最权威的行业基准——**UC Berkeley BFCL（官方 `bfcl-eval==2026.3.23` 评测工具）**，全量 0 缺失对比微调前后效果：

- **BFCL 标准测试集（Non-Live Python，1,240 题，100% 零泄露）**：
  - 工具调用准确率（官方 4 类等权）：**`86.56% → 91.56% (+5.00%)`**，正例漏调/过度拒答由 `10 → 0` 清零
  - 无关问题防乱调准确率（240 题）：**`66.25% → 85.42% (+19.17%)`**，误调用率由 `33.75%` 降至 `14.58%`
  - 全量加权汇总（1,240 题）：**`82.98% → 90.81% (+7.83%)`**
- **BFCL 真实用户测试集（Live，2,251 题，更口语、更贴近线上实战）**：
  - 工具调用准确率（官方 4 类加权，1,351 题）：**`73.13% → 75.35% (+2.22%)`**
  - 无关问题防乱调（884 题）：**`74.89% → 78.96% (+4.07%)`**；相关问题触发（16 题）：**`68.75% → 81.25% (+12.50%)`**
  - 全量加权汇总（2,251 题）：**`73.79% → 76.81% (+3.02%)`**
- **补充验证 — 独立留出未见工具测试集（400 题，623 个训练集从未见过的工具）**：
  - 整体准确率 **`64.75% → 74.25% (+9.50%)`**（正确调用 `69.64% → 72.14%`，防乱调 `53.33% → 79.17%`）
- **合并权重后单次推理延迟（16 题分层 `bs=1` 实测）**：
  - 平均延迟 **`3.57s → 2.52s (-29.5%)`**，p95 **`12.07s → 5.19s (-57.0%)`**，平均输出长度 `69.0 → 48.3 tok (-30.0%)`。

+++

## 2. 单卡 24GB 原生 BF16 微调的三项关键优化

`Ling-3.0-tiny` 采用 1 层 Dense + 23 层 MoE（128 路路由专家 Top-8 + 1 路共享专家）与混合注意力（KDA + MLA）架构。在 24GB 显卡上直接用默认 Hugging Face 代码训练和评测会较慢且容易爆显存，本教程通过纯 PyTorch 零外依赖补丁（[`train/fused_moe_patch.py`](train/fused_moe_patch.py)）解决三个核心瓶颈：

| 瓶颈 | 原因 | 本方案优化 | 实测收益 |
| :--- | :--- | :--- | :--- |
| **原生 MoE 计算慢** | 默认代码用 Python 循环逐个调用 128 个专家矩阵，频繁触发 GPU→CPU 同步 | 改用 PyTorch 原生分组矩阵乘（`torch._grouped_mm`）并行计算全部 23 层 MoE | `bs=1` 提速 **1.7×**，`bs=16` 提速 **3.3×**，输出与原版一致 |
| **输出层显存爆掉** | 词表 157,184，对整条长输入计算输出概率分布会瞬间占用约 2.6 GB 峰值显存 | 推理时只算最后一个 token；训练时**只对模型回答部分（`labels != -100`，约占序列 15%）计算输出层和损失** | 免去 4-bit 量化，单卡 A10 原生 **BF16** 峰值显存仅 **17.61 GB** |
| **小样本微调 MoE 易不稳定** | 若对全部 128 个稀疏路由专家和门控都挂 LoRA，容易破坏原有专家路由均衡 | **精准挂载 LoRA（`r=32, alpha=64`）**：仅微调注意力层与共享专家等 **234 个模块**（21.65M 参数），**完全冻结 128 路路由专家和门控** | 未见工具验证集平稳收敛，400 步仅需 **40.8 分钟** |

+++

## 3. 目录结构与开源数据说明

```text
open-schema-tool-router/
├── open-schema-tool-router-zh.ipynb   # 中文端到端实操 Notebook（由 src/ 经 Jupytext 编译）
├── open-schema-tool-router.ipynb      # 英文端到端实操 Notebook
├── requirements.txt                   # 锁定的兼容依赖版本
├── infer.py                           # 单卡合并权重推理演示脚本（单调用/并行/拒答）
├── data/
│   ├── build_dataset.py               # 开源数据清洗与零泄露构造脚本（3,200 真实样本）
│   ├── collectors.py                  # 公开数据集采集与 Schema 规范化模块
│   ├── dataset_stats.json             # 数据统计、零泄露验证记录与 SHA-256 指纹
│   ├── sample_train_10.jsonl          # 10 条覆盖全部子类的训练样本预览
│   ├── val.jsonl                      # 250 条未见工具验证集
│   └── heldout_test_eval.jsonl        # 400 条留出未见工具测试集
├── train/
│   ├── train_config.yaml              # 完整训练超参与 LoRA 配置文件
│   ├── fused_moe_patch.py             # MoE 分组并行计算 + 回答部分损失显存优化补丁
│   └── train_lora.py                  # 单卡原生 BF16 LoRA 训练脚本
├── eval/
│   ├── schema_utils.py                # OpenAI Tools Schema 归一化与原生 <tool_call> 解析器
│   ├── bfcl_ast_eval.py               # 本地 AST 诊断与错误归因脚本
│   ├── bfcl_official_data.py          # 从官方 bfcl-eval 导出 BFCL 标准集/真实用户集考卷
│   ├── eval_bfcl.py                   # 支持断点续跑、bs=1 延迟测试与长样本防 OOM 的评测脚本
│   └── official_bfcl_rescore.py       # 纯 CPU 调用官方 bfcl-eval==2026.3.23 ast_checker 判分
└── results/
    ├── eval_summary.json              # Base vs Fine-Tuned 官方三轨实测汇总
    └── base_vs_finetuned_comparison.png
```

### 开源数据来源与零泄露保障

- **100% 开源真实数据（0 人工模板）**：
  - 正例 2,240 条（70%）：来自开源数据集 **ToolACE**（1,120 条）与 **xLAM-60k**（1,120 条），覆盖单工具、多选一、多路并行、复杂并行组合；
  - 负例 960 条（30%）：来自 **Hammer** 近领域高难拒答（600 条）与 **When2Call** 拒答/缺参追问（360 条），配合 20% 工具名随机掩码，防止模型死记工具名。
- **严格零泄露校验**：对比官方 BFCL v4 全部单轮考题（5,980 个规范化工具名变体 / 3,399 道问题）及本地验证/留出集（2,588 变体 / 650 问题），剔除所有工具名重合与高度相似问题（word-Jaccard ≥ 0.6），确保最终**工具重合数为 0、问题重合数为 0**。
- **模型与数据资产链接**：
  - 底座模型：[inclusionAI/Ling-3.0-tiny (Hugging Face)](https://huggingface.co/inclusionAI/Ling-3.0-tiny) / [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)
  - 微调 LoRA 权重 & 完整 3,200 条训练集：[GitHub Release (`open-schema-tool-router-v1`)](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1)（训练集亦可通过 `data/build_dataset.py` 确定性重建，SHA-256：`b790826f5c864677...`）

+++

## 4. 环境配置与路径初始化

> **硬件建议**：单张 24GB 显存 GPU（实测魔搭 ModelScope 免费 **NVIDIA A10 22.3 GB**，CUDA 13.0，Python 3.12，PyTorch 2.13）。`Ling-3.0-tiny` 的建模代码要求 `transformers==4.57.6`（`<5.0.0`）以及 `flash-linear-attention`。

```{code-cell} ipython3
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

# 自动定位本 Recipe 目录（支持从目录内或仓库根目录启动 Notebook）
NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "open-schema-tool-router"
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

# 可按需改为本地已缓存路径，例如 ModelScope 缓存目录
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

+++

### 安装依赖与官方 `bfcl-eval` 评测包（首次运行执行）

我们使用官方 `bfcl-eval==2026.3.23` 的纯 CPU `ast_checker` 对模型输出打分；安装时加上 `--no-deps`，避免覆盖训练所需的 `transformers==4.57.6`。

```{code-cell} ipython3
# 如当前环境尚未安装指定版本依赖，请取消注释运行：
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install deps")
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

## 5. 校验数据集并导出官方 BFCL 考卷

1. **校验本目录自带的验证集与留出测试集**：`data/val.jsonl`（250 条）与 `data/heldout_test_eval.jsonl`（400 条）；若尚未准备 `data/train.jsonl`（3,200 条），可从 [GitHub Release](https://github.com/loulanrevo/ling-cookbook/releases/tag/open-schema-tool-router-v1) 下载解压到 `data/`，或运行 `data/build_dataset.py` 从开源数据重建。
2. **导出官方 BFCL v4 考卷**：直接从已安装的 `bfcl-eval==2026.3.23` 导出标准测试集（1,240 题）与真实用户测试集（2,251 题）。

```{code-cell} ipython3
EXPECTED_SHA = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))["sha256"]

for fn in ("val.jsonl", "heldout_test_eval.jsonl"):
    p = DATA_DIR / fn
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == EXPECTED_SHA[fn], f"SHA-256 mismatch on {fn}: {got}"
    print(f"[SHA OK] {fn:26s} {got[:16]}...")

TRAIN_FILE = DATA_DIR / "train.jsonl"
if TRAIN_FILE.exists():
    got = hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()
    print(f"[Train ] Found {TRAIN_FILE} (sha256={got[:16]}..., match_ref={got == EXPECTED_SHA['train.jsonl']})")
else:
    print(
        "[Train ] data/train.jsonl not found yet. Download from GitHub Release or build via:\n"
        f"  {PYTHON_BIN} {DATA_DIR / 'build_dataset.py'} --raw-cache-dir <raw_cache> --out-dir {DATA_DIR}"
    )

NONLIVE_CASES = WORK_DIR / "bfcl_v4_nonlive_1240.jsonl"
LIVE_CASES = WORK_DIR / "bfcl_v4_live_python_2251.jsonl"
HELDOUT_CASES = DATA_DIR / "heldout_test_eval.jsonl"

if not NONLIVE_CASES.exists() or not LIVE_CASES.exists():
    run_stream(
        [
            PYTHON_BIN,
            "-c",
            "import sys, bfcl_eval; from pathlib import Path; "
            f"sys.path.insert(0, {str(EVAL_DIR)!r}); "
            "from bfcl_official_data import build_official_eval_jsonl; "
            "data_root = Path(bfcl_eval.__file__).resolve().parent / 'data'; "
            f"build_official_eval_jsonl(data_root, 'nonlive', Path({str(NONLIVE_CASES)!r})); "
            f"build_official_eval_jsonl(data_root, 'live', Path({str(LIVE_CASES)!r}))",
        ],
        "export official BFCL v4 exam files",
    )
else:
    print(f"[Exam  ] Ready: {NONLIVE_CASES.name}, {LIVE_CASES.name}")
```

+++

## 6. 阶段一：评测原生基线（未微调 `Ling-3.0-tiny`）

先在未微调的原生 `Ling-3.0-tiny`（BF16，关闭思考模式）上跑完 BFCL 标准集（1,240 题）、真实用户集（2,251 题）与留出未见工具集（400 题），并记录单条请求延迟基准。`eval/eval_bfcl.py` 支持断点续跑，且对超长提示词（`>2,500 tok`）自动切单条推理并清理显存，24GB 显卡可稳定零缺失跑完全部 3,891 题。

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

## 7. 阶段二：单卡 A10 原生 BF16 LoRA 微调

全部训练参数记录在 [`train/train_config.yaml`](train/train_config.yaml)：`r=32, alpha=64`，微调注意力层与共享专家（234 个模块 / 21.65M 参数，冻结 128 路路由专家），3,200 条真实样本 × 2 轮（共 400 步，`lr=1e-4` Cosine 衰减），仅对模型回复部分计算损失，每 50 步在 250 条未见工具验证集上选优（最优检查点 `step 300`，峰值显存 **17.61 GB**，耗时 **40.8 分钟**）。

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

## 8. 阶段三：微调后对比评测与官方 `bfcl-eval` 判分

评测前自动执行 `merge_and_unload()` 将 LoRA 合并回底座 BF16 权重，消除推理期的适配器额外开销；推理完成后直接调用官方 `bfcl-eval==2026.3.23` 判分器输出权威对比结果。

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

## 9. 实测对比结果（原生基线 vs 微调后）

下表数据直接来自本目录已归档的完整实测结果 [`results/eval_summary.json`](results/eval_summary.json)（官方 `bfcl-eval==2026.3.23`，全量 0 缺失）：

| 评测维度（官方 `bfcl-eval` 判分） | 原生基线 (Base) | 微调后 (Fine-Tuned) | 净提升 |
| :--- | :---: | :---: | :---: |
| **BFCL 标准集：工具调用准确率（1,000 题，官方 4 类等权）** | 86.56% | **91.56%** | **+5.00%** |
| ↳ `simple_python` (400) / `multiple` (200) | 88.75% / 89.50% | **94.25% / 94.50%** | +5.50% / +5.00% |
| ↳ `parallel` (200) / `parallel_multiple` (200) | 85.50% / 82.50% | **88.50% / 89.00%** | +3.00% / +6.50% |
| **BFCL 标准集：无关问题防乱调（240 题，官方单列）** | 66.25% | **85.42%** | **+19.17%** |
| **BFCL 标准集：全量加权汇总（1,240 题）** | 82.98% | **90.81%** | **+7.83%** |
| **BFCL 真实用户集：工具调用准确率（1,351 题，官方加权）** | 73.13% | **75.35%** | **+2.22%** |
| **BFCL 真实用户集：无关防乱调 (884) / 相关触发 (16)** | 74.89% / 68.75% | **78.96% / 81.25%** | **+4.07% / +12.50%** |
| **BFCL 真实用户集：全量加权汇总（2,251 题）** | 73.79% | **76.81%** | **+3.02%** |
| **补充验证：400 题留出未见工具集（整体 / 防乱调）** | 64.75% / 53.33% | **74.25% / 79.17%** | **+9.50% / +25.84%** |
| **合并权重 `bs=1` 推理延迟（mean / p95）** | 3.57s / 12.07s | **2.52s / 5.19s** | **-29.5% / -57.0%** |

![Base vs Fine-Tuned Tri-Track Comparison](results/base_vs_finetuned_comparison.png)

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

+++

## 10. 推理样例验证（单工具 / 多路并行 / 无关拒答）

使用独立脚本 [`infer.py`](infer.py) 快速对比微调前后在单工具调用、多路并行调用以及无关问题拒答三个典型场景下的真实输出：

```{code-cell} ipython3
# 1) 原生基线推理演示
run_stream([PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID], "Infer Demo (Base)")

# 2) 微调后 LoRA 合并推理演示
if (ADAPTER_DIR / "adapter_model.safetensors").exists():
    run_stream(
        [PYTHON_BIN, NB_DIR / "infer.py", "--model-id", MODEL_ID, "--adapter", ADAPTER_DIR],
        "Infer Demo (Fine-Tuned)",
    )
```
