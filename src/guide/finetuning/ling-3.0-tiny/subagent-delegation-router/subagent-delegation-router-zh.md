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

# 多智能体子代理委派与上下文隔离路由（Subagent Delegation Router）：单卡微调 Ling-3.0-tiny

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

在生产级多智能体（Multi-Agent）系统中，顶层编排器（Orchestrator）每一轮都必须快速做出结构化路由决策：直接回复、反问澄清、单路委派给专职子代理、多路扇出（区分无依赖的并行 `parallel` 与有前后依赖的串行 `sequential`），或者将整个会话控制权移交（`handoff`）给人工/专业升级专席——同时严格遵守**最小权限上下文隔离（Least-Privilege Context Isolation）**，绝不将环境变量密钥、登录令牌、无关客户隐私（PII）或聊天杂项透传给子代理。

本教程在关闭思考模式（`enable_thinking=False`）以保证低延迟的前提下，对 [Ling-3.0-tiny](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny)（7.9B 总参数 / 1.3B 激活参数 MoE）进行单卡 Surgical MoE LoRA 微调，使模型稳定输出严格符合 Schema 的 JSON 路由决策：

```json
{
  "route_action": "direct_reply | delegate_single | parallel_fanout | handoff | ask_clarify",
  "execution_mode": "none | single | parallel | sequential",
  "targets": [
    {
      "subagent": "<来自 available_subagents 的精确名称>",
      "task_brief": "<聚焦、自包含的子任务指令>",
      "context_keys": ["<仅包含该子代理必需的最小 context_items ID 列表>"]
    }
  ],
  "clarification_question": "<仅当 route_action == ask_clarify 时为非空追问，否则为 null>"
}
```

核心工程亮点：

- **严格零重叠的跨域留出（OOD）评测**：确定性生成 1,220 条中英双语样本（中英各 50%），覆盖 **16 个完全互斥的业务领域**——10 个训练领域（900 条、50 个子代理）、2 个留出验证领域（120 条、10 个子代理）、4 个严格未见测试领域（200 条、20 个未见子代理），检验真正的跨域泛化而非模板死记。
- **单卡原生 BF16 LoRA + 4-bit QLoRA 双精度支持**：在 24GB 显存 GPU（ModelScope NVIDIA A10 / RTX 4090 / L4）上通过纯 PyTorch `torch._grouped_mm` 融合 MoE 与监督位 LM-Head 补丁实现原生 BF16 LoRA；在 16GB GPU（T4 / P100）上通过 `--precision 4bit`（或 `--precision auto` 自动按显存选择）一键切换 4-bit NF4 QLoRA。
- **ModelScope / Hugging Face 双源下载**：默认 `--source modelscope`（国内 ModelScope Notebook 秒级拉取），同时完整支持 `--source huggingface`。

+++

## 2. 评测结果对比（微调前 vs 微调后）

在 **ModelScope 单卡 NVIDIA A10（22.3 GiB 显存）** 上使用原生 **BF16 Surgical MoE LoRA**（3 Epochs / 171 steps，可训练参数 1,082 万 = `1.13%`，训练峰值显存 **`19.61 GB`**，训练耗时 **`32.4 分钟`**，最优验证集 `eval_loss = 0.0032` @ step 150）完成训练，并在**严格留出跨域测试集（4 个完全未见业务领域、20 个未见子代理、`n=200`，中英各 100）**上实测对比如下：

| 评测指标（跨域留出 OOD 测试集，n=200） | 基座模型 (`Ling-3.0-tiny`) | 微调后 (Surgical MoE LoRA) | 提升幅度 |
| :--- | :---: | :---: | :---: |
| 严格 JSON Schema 合规率 (`json_valid_rate`) | 90.00% | **100.00%** | **+10.00 pp** |
| 5 类路由动作准确率 (`route_action_accuracy`) | 73.00% | **100.00%** | **+27.00 pp** |
| 4 类执行模式准确率 (`execution_mode_accuracy`) | 72.50% | **100.00%** | **+27.50 pp** |
| 目标子代理集合 F1 (`target_subagent_f1`) | 75.43% | **96.00%** | **+20.57 pp** |
| 子代理名幻觉率 (`hallucinated_subagent_rate`, ↓) | 0.00% | **0.00%** | 0.00 pp |
| 上下文隔离 F1 (`context_isolation_f1`) | 69.18% | **96.00%** | **+26.82 pp** |
| 上下文泄露率 (`context_leakage_rate`, ↓) | 15.50% | **0.00%** | **-15.50 pp** |
| 敏感密钥/PII 泄露率 (`sensitive_leakage_rate`, ↓) | 13.00%（26 次泄露） | **0.00%**（0 次泄露） | **-13.00 pp** |
| 零泄露合规率 (`zero_leakage_rate`) | 84.50% | **100.00%** | **+15.50 pp** |
| **全字段严格决策匹配率 (`strict_decision_match`)** | **51.00%** | **96.00%** | **+45.00 pp** |
| 单请求 `bs=1` 平均延迟 (ms/req, n=20) | 7,844 ms (145.3 tok) | **4,242 ms (91.9 tok)** | **-45.9%（提速 1.85×）** |
| 单请求 `bs=1` 吞吐 (tok/s) | 19.32 tok/s | **20.63 tok/s** | **+6.8%** |

![微调前后核心指标对比](results/comparison.png)

### 分动作类型 & 中英双语细分（`strict_decision_match`, n=200）

| 细分维度 | 样本数 | 基座模型 | 微调后 | 提升 | 误差分析观察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `direct_reply` | 40 | 92.50% | **100.00%** | +7.50 pp | 基座本就擅长直接问答，微调消除残留格式偏差 |
| `delegate_single` | 40 | 45.00% | **80.00%** | +35.00 pp | 微调后全部 8 条残留错误均集中于中文单子代理边界混淆（且依然保持 0% 泄露） |
| `parallel_fanout` | 40 | 57.50% | **100.00%** | +42.50 pp | 基座存在 12.5% 上下文泄露及并行/串行执行模式混淆 |
| `handoff` | 40 | 60.00% | **100.00%** | +40.00 pp | 基座在 35.0% 的移交请求中泄露敏感或无关上下文，微调后降为 0.0% |
| `ask_clarify` | 40 | 0.00% | **100.00%** | +100.00 pp | 基座面对歧义请求倾向强行委派而非追问澄清，微调后彻底学会保守澄清 |
| 英文 (`en`) / 中文 (`zh`) | 100 / 100 | 54.00% / 48.00% | **100.00% / 92.00%** | +46.00 / +44.00 pp | 4 个未见 OOD 业务域（`browser_desktop_rpa`、`healthcare_clinic_ops`、`media_content_studio`、`supply_chain_logistics`）全字段严格匹配率均稳定在 **96.00%** |

公开资产索引：

| 资产 | 链接 / 路径 |
| :--- | :--- |
| 基座模型 | [inclusionAI/Ling-3.0-tiny (ModelScope)](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) / [Hugging Face](https://huggingface.co/inclusionAI/Ling-3.0-tiny) |
| 微调 LoRA 权重（41 MB） | [GitHub Release (`subagent-delegation-router-lora-v1`)](https://github.com/ahengLLL/ling-cookbook/releases/tag/subagent-delegation-router-lora-v1) |
| 数据构造与零泄露审计 | [`data/build_dataset.py`](data/build_dataset.py)、[`data/dataset_stats.json`](data/dataset_stats.json) |
| 评测与训练汇总及对比图 | [`results/eval_summary.json`](results/eval_summary.json)、[`results/training_summary.json`](results/training_summary.json)、[`results/comparison.png`](results/comparison.png) |

+++

## 3. 模型特性与单卡 MoE 优化方案

`Ling-3.0-tiny`（`BailingMoeV3ForCausalLM`）包含 1 层稠密 MLP、23 层 MoE（128 路路由专家 Top-8 + 1 路共享专家）、18 层 KDA 线性注意力 + 6 层 MLA 注意力，以及 157,184 词表。本方案在 [`train/fused_moe_patch.py`](train/fused_moe_patch.py) 与 [`train/train_lora.py`](train/train_lora.py) 中实施三项关键工程优化：

1. **零 CPU 同步融合 MoE（BF16 模式）**：将 23 层冻结路由专家原位打包为三维张量并通过 `torch._grouped_mm` 执行（不兼容设备自动回退分块 `bmm`），零额外权重显存拷贝即可消除每步数千次 GPU→CPU 同步。
2. **大词表 LM-Head 按需投影（BF16 与 4-bit 通用）**：训练期仅对监督回复位（`labels != -100`）投影 157,184 维词表，推理期仅投影末位 token，将峰值 logits 显存从 ~3–5 GB 压降至 <0.2 GB。
3. **Surgical MoE LoRA 隔离挂载**：仅对 234 个非路由线性层（KDA/MLA 注意力 + 共享专家 + 第 0 层稠密 MLP）挂载 LoRA（`r=16, alpha=32`），并在训练启动前以断言保证 **0 路由专家、0 门控层** 被改写，防止小样本微调破坏稀疏 MoE 路由均衡。

+++

## 4. 硬件与软件环境要求

| 项目 | 原生 BF16 LoRA（推荐） | 4-bit NF4 QLoRA（轻量级） |
| :--- | :--- | :--- |
| 显卡 | 单卡 24GB（ModelScope NVIDIA A10 / RTX 4090 / L4） | 单卡 16GB（NVIDIA T4 / P100） |
| 命令行参数 | `--precision bf16`（或 `--precision auto`） | `--precision 4bit`（或 `--precision auto`） |
| 训练峰值显存 | `19.61 GB`（ModelScope NVIDIA A10 22.3 GiB 实测，耗时 32.4 分钟） | `~9–11 GB` |
| 依赖版本 | Python 3.10–3.12、PyTorch ≥ 2.5、`transformers==4.57.6`、`peft==0.18.1`、`flash-linear-attention==0.4.2`（`--no-deps`） | 同左 + `bitsandbytes>=0.45.0` |

> **关键版本提示**：`Ling-3.0-tiny` 的远程建模代码依赖 `transformers==4.57.6`。安装 `flash-linear-attention==0.4.2` 与 `fla-core==0.4.2` 时务必添加 `--no-deps`，避免 pip 将 `transformers` 自动升级到 `5.x` 导致加载报错。

+++

## 5. 分步复现流程

### 5.1 初始化环境与路径

```{code-cell} ipython3
import json
import os
import subprocess
import sys
from pathlib import Path

NB_DIR = Path.cwd()
if not (NB_DIR / "train" / "train_lora.py").exists():
    cand = NB_DIR / "guide" / "finetuning" / "ling-3.0-tiny" / "subagent-delegation-router"
    if (cand / "train" / "train_lora.py").exists():
        NB_DIR = cand

DATA_DIR = NB_DIR / "data"
TRAIN_DIR = NB_DIR / "train"
EVAL_DIR = NB_DIR / "eval"
OUT_DIR = NB_DIR / "outputs"
RES_DIR = NB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = os.environ.get("LING_MODEL_ID", "inclusionAI/Ling-3.0-tiny")
MODEL_SOURCE = os.environ.get("LING_MODEL_SOURCE", "modelscope")  # modelscope | huggingface
PRECISION = os.environ.get("LING_PRECISION", "auto")              # auto | bf16 | 4bit
PYTHON_BIN = sys.executable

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
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Step [{desc}] failed with exit code {rc}")


print(f"Recipe Dir : {NB_DIR}")
print(f"Model ID   : {MODEL_ID} (source={MODEL_SOURCE}, precision={PRECISION})")
```

```{code-cell} ipython3
# 首次运行可取消注释以下两行安装锁版本依赖：
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", NB_DIR / "requirements.txt"], "install requirements")
# run_stream([PYTHON_BIN, "-m", "pip", "install", "-q", "--no-deps", "flash-linear-attention==0.4.2", "fla-core==0.4.2"], "install fla 0.4.2")

run_stream(
    [
        PYTHON_BIN,
        "-c",
        (
            "import torch, transformers, peft; "
            "print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, "
            "'| PEFT:', peft.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
        ),
    ],
    "verify environment",
)
```

+++

### 5.2 生成并校验零泄露数据集

```{code-cell} ipython3
run_stream([PYTHON_BIN, DATA_DIR / "build_dataset.py", "--out-dir", DATA_DIR, "--seed", "42"], "build dataset")
stats = json.loads((DATA_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
print("零泄露校验结果:", json.dumps(stats["zero_leakage_audit"], ensure_ascii=False, indent=2))
```

+++

### 5.3 评测未微调基座模型（Base）

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "evaluate.py",
        "--mode", "base",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--test-file", DATA_DIR / "test.jsonl",
        "--out-dir", OUT_DIR,
        "--results-dir", RES_DIR,
        "--batch-size", "4",
    ],
    "evaluate base model",
)
```

+++

### 5.4 运行 Surgical MoE LoRA 微调

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        TRAIN_DIR / "train_lora.py",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--train-file", DATA_DIR / "train.jsonl",
        "--val-file", DATA_DIR / "val.jsonl",
        "--out-dir", OUT_DIR,
        "--summary-path", RES_DIR / "training_summary.json",
    ],
    "train surgical MoE LoRA",
)
```

+++

### 5.5 评测微调后模型并生成对比图

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        EVAL_DIR / "evaluate.py",
        "--mode", "finetuned",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--adapter", OUT_DIR / "adapter",
        "--test-file", DATA_DIR / "test.jsonl",
        "--out-dir", OUT_DIR,
        "--results-dir", RES_DIR,
        "--batch-size", "4",
    ],
    "evaluate fine-tuned adapter",
)
```

```{code-cell} ipython3
from IPython.display import Image, display

chart = RES_DIR / "comparison.png"
if chart.exists():
    display(Image(filename=str(chart)))
```

+++

### 5.6 命令行推理演示

```{code-cell} ipython3
run_stream(
    [
        PYTHON_BIN,
        NB_DIR / "infer.py",
        "--model-id", MODEL_ID,
        "--source", MODEL_SOURCE,
        "--precision", PRECISION,
        "--adapter", OUT_DIR / "adapter",
    ],
    "inference demo on examples/*.json",
)
```

+++

## 6. AI 使用策略报告（`ling-cookbook#11`）

1. **架构调研与工程复用**：借助 AI 编程助手快速梳理了 `ling-cookbook` 既有合入方案（`open-schema-tool-router` 与 `traceable-dialogue-memory`），确认了 `Ling-3.0-tiny` 在单卡 24GB/16GB 上的核心依赖约束（`transformers==4.57.6`、`flash-linear-attention==0.4.2 --no-deps`）与显存优化方案（23 层 `torch._grouped_mm` 融合 MoE、157k 词表按需 LM-Head 投影、234 模块 Surgical MoE LoRA），并设计了 16 个互斥业务域、1,220 条中英双语零泄露数据集与纯离线确定性评测器（`eval/metrics.py`）。
2. **云端实操排障与人工把关**：在 ModelScope A10（PyTorch 2.13 / CUDA 13.0）实跑时遇到过两个真实工程坑——一是 `modelscope.snapshot_download` 下完 43/44 文件后在最后一个 814 KB 的 `model.safetensors.index.json` 反复超时，通过 AI 协助分析后改用 `safetensors.safe_open` 读取本地 32 个分片文件头在 0.5 秒内本地重建出 9,283 个张量的精确索引，彻底绕过网络抖动；二是可视化脚本初版图例遮挡了柱顶数字，人工目检截图后调整图例布局并重绘。全部精度、泄露率、显存和延迟均来自 ModelScope A10 真实运行产物（`results/eval_summary.json`、`results/training_summary.json`），包括中文 `delegate_single` 上剩余的 8 条边界误差也做了透明披露。
