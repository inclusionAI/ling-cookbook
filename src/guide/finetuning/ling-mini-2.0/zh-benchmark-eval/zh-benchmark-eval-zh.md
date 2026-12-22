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

- 感谢 [@dengfuping](https://github.com/dengfuping) 提供此评测用例。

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

# Ling-mini-2.0 与 Ling-mini-base-2.0 中文基准评测：单卡 46GB L20 上的 C-Eval、CMMLU 与 CMATH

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

## 1. 这份评测做什么

本用例在单张 46GB NVIDIA L20 上评测 Ling-mini-2 系列的中文基准表现：

- [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0)（指令/对话模型）：使用模型自带 chat template 和确定性贪心解码，评测 C-Eval、CMMLU 和 CMATH。
- [Ling-mini-base-2.0](https://huggingface.co/inclusionAI/Ling-mini-base-2.0)（base 模型）：base 模型没有对话模板，使用 A–D 选项对数概率协议（`--protocol ll`）评测 C-Eval 和 CMMLU。

基准数据集：

- **C-Eval**（`ceval/ceval-exam`，`val` split，52 个科目，1,346 道四选一题）
- **CMMLU**（`lmlmcat/cmmlu`，`test` split，67 个科目，11,582 道四选一题）
- **CMATH**（`weitianwen/cmath`，`test` split，1,098 道小学到初中数学应用题；本用例默认评测固定随机种子抽出的 200 题）

`Ling-mini-2.0` 是 16.8B 总参数 / 1.4B 激活参数的 MoE 模型，BF16 权重约 32.5 GB，因此整场评测可以放在单张 46GB 的 NVIDIA L20 上，只需 `transformers` 加 `trust_remote_code=True`，不需要训练、量化或张量并行。

单张 NVIDIA L20（46GB）、BF16、`transformers==4.57.1`、模型 revision `a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab` 上的实测结果（2026-12-21）：

| 基准 | 本次运行预算 | 题量 | 成绩 |
| --- | --- | --- | --- |
| C-Eval | `mc_max_new_tokens=512` | 1,346（全量） | **71.69%**（965/1346） |
| CMMLU | `mc_max_new_tokens=512` | 11,582（全量） | **73.44%**（8506/11582） |
| CMATH | `max_new_tokens=512` | 200（seed 1234 采样） | **92.50%**（185/200） |

同一批 200 道 CMATH 按年级拆分：grade 1 100%（36/36）、grade 2 95.7%（44/46）、grade 3 97.4%（37/38）、grade 4 85.7%（18/21）、grade 5 89.5%（17/19）、grade 6 82.5%（33/40）。

`Ling-mini-base-2.0`（预训练 base checkpoint，revision `1b53ca4c4059624a5ec48c84670ef0299dc5bd7c`，2025-09-26）使用对数概率协议（`--protocol ll`，共享 L20 上 `batch_size=1`）的实测结果：

| 基准 | 协议 | 题量 | 成绩 |
| --- | --- | --- | --- |
| C-Eval | `--protocol ll`（A–D 对数概率） | 1,346（全量） | **75.85%**（1021/1346，155s） |
| CMMLU | `--protocol ll`（A–D 对数概率） | 11,582（全量） | **76.72%**（8886/11582，1232s） |

base 模型没有 chat template：脚本对 `question ... 答案：` 之后的 `A`/`B`/`C`/`D` 延续计算对数概率并取 argmax。它与上面 chat 结果表（贪心生成 + 答案解析）是两种协议，因此两张表说明的是各 checkpoint 的常规评测方式，不是同协议下的模型排名。

+++

## 2. 注意事项

- **短生成预算会低估长解答题目。** 在 95%+ 的 C-Eval/CMMLU 题目上 Ling-mini-2.0 直接输出一个字母；少数数学/物理题会展开 Markdown/LaTeX 完整推导。C-Eval 在 512-token 预算下为 71.69%，在 16-token 预算下为 70.51%；CMMLU 在 512-token 预算下为 73.44%，16-token 预算下为 72.67%（16-token 时有 414 题截断或未解析）。即便 512 token，11,582 题里仍有 186 题（1.6%）未解析，主要是没有回到单个字母的长推导。脚本默认使用 `--mc-max-new-tokens 512`。
- **CMATH 答案解析对格式敏感。** 题面要求以「#### 答案」结尾，Ling-mini-2.0 常按字面输出 `#### 答案：45`、`#### 答案\n18`、`#### 答案：**450年**`、`#### 答案：$ \frac{2}{5} $ 米`。脚本会从最后一个可解析的 `####` 答案标记往前找，展开 `\boxed{}`/Markdown/LaTeX 分数，并把等价分数归一化（`4/10 == 2/5`）；如果标记后没有值（`#### 答案####`），则回退到标记前最后一个数值表达式。200 题采样里剩 15 道错题：2 道算错，13 道是 512-token 预算截断在最终答案之前；同一批预测在解析改进前只有 87.00%（174/200）。对已保存的 completion 离线重打分比重新生成便宜很多。
- **单序列生成速度决定耗时。** 单张 L20 上，C-Eval（512-token 预算）约 23 分钟，CMMLU（512-token 预算）约 82 分钟，200 题 CMATH 采样约 22 分钟（约 0.15 it/s）；16-token 预算下 CMMLU 约 50 分钟，但会截断部分长解答。1,098 题 CMATH 全量约需 1.5 小时。调试时请使用 `--max-problems` 和 `--max-problems-cmath` 做小样本冒烟。base 模型的对数概率评测快得多：同一张卡 `batch_size=1` 下 C-Eval 约 2.5 分钟，CMMLU 约 20.5 分钟。
- **base checkpoint 带有 MTP 层。** `Ling-mini-base-2.0` 的 config 里 `num_nextn_predict_layers: 1`，多了一个用于训练的多 token 预测层（约 1.7 GB），但在 next-token 评测中不需要。评测时可在本地 eval 目录中把 `config.json` 的 `num_nextn_predict_layers` 改为 `0`，其余文件从下载的 checkpoint 软链接；主 transformer 的 logits 不变，同时避免加载多余层，以及自定义模型 `eh_proj` 路径在跨设备切分时的 device mismatch 错误。本次在共享 L20 上为了避开其他服务的显存占用使用了 `--batch-size 1`；独占 46GB 卡时可增大 batch。
- **这是本地复现协议，不是官方榜单提交。** C-Eval `test` split 没有公开标签，本地评的是 `val`；题面、生成长度和答案解析全部固定在同一份脚本里，保证可复现。

+++

## 3. 模型与环境

- **模型**：[inclusionAI/Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0)，revision `a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab`（2026-09-24），BF16 safetensors，4 个分片共约 32.5 GB；[inclusionAI/Ling-mini-base-2.0](https://huggingface.co/inclusionAI/Ling-mini-base-2.0)，revision `1b53ca4c4059624a5ec48c84670ef0299dc5bd7c`（2025-09-26），BF16 safetensors 约 34.2 GB（含 MTP 层，去掉后约 32.5 GB）。
- **硬件**：1× NVIDIA L20，46 GB 显存，CUDA 12.8，驱动 570.86.10。
- **软件**：Python 3.10，PyTorch `2.9.1+cu128`，`transformers==4.57.1`，`tokenizers==0.22.2`，`accelerate==1.15.0`，`pyarrow>=21.0.0`。
- **加载**：Ling-mini-2.0 自带自定义 `modeling_bailing_moe_v2.py` / `configuration_bailing_moe_v2.py`，模型和 tokenizer 都需要 `trust_remote_code=True`；当前固定 transformers 4.57.1 与仓库代码匹配。
- **数据缓存**：下载文件存放在 `$LING_EVAL_CACHE`（默认 `~/.cache/ling-zh-eval`）。

配套脚本 `eval_zh_benchmarks.py` 和 `requirements.txt` 与本 notebook 位于同一目录。

+++

## 4. 评测协议

- **C-Eval / CMMLU**：构造中文四选一 prompt，选项字母紧跟选项文本（`- choice=A` ...，结尾 `只回答正确选项的字母。`），作为单条 `user` 消息套入模型 chat template（`add_generation_prompt=True`），贪心解码。答案解析先去掉 `</think>` 之前的内容（兼容混合推理模式），再依次匹配 `\boxed{X}`、显式 `答案/选项/answer` 模式、开头字母以及独立字母。
- **CMATH**：使用中文 prompt `请一步一步解答下面的数学题，并在最后一行用「#### 答案」的格式给出最终答案。` 拼接题目，贪心生成最多 512 个新 token；从最后一个可解析的 `####` 答案标记提取答案（支持可选的 `答案：`/`答案\n` 标签、`\boxed{...}`、Markdown 粗体、LaTeX 或普通分数），并按精确分数比较（`4/10 == 2/5`）。若模型输出了无值的答案标记（`#### 答案####`），则回退到标记前最后一个数值表达式。
- **Base 模型（`--protocol ll`）**：构造补全 prompt `question\nA. choice\n...\n答案：`，一次前向读取 `答案：` 之后的 logits，对 `A`/`B`/`C`/`D` 延续计算对数概率；若 tokenizer 把一个字母切成多个 token 则累加各 token 对数概率，否则单 batch 一次读取四个单 token logits。
- **采样**：使用 `--max-problems` / `--max-problems-cmath` 时按 `random.Random(1234)` 采样并排序，小样本结果确定且覆盖不同科目。
- **产物**：`--output results.json` 写出汇总 JSON，同时生成 `results.json.predictions.jsonl`，记录每题 gold、预测和原始生成文本，方便抽查。

+++

## 5. 环境准备

```{code-cell} ipython3
import os
import sys
import json
import subprocess
from pathlib import Path

import torch
import transformers
import accelerate

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("Transformers:", transformers.__version__, "| Accelerate:", accelerate.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          f"| {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")

# 无论从仓库根目录还是用例目录打开 notebook，都能定位到本用例目录。
RECIPE_DIR = Path.cwd()
if not (RECIPE_DIR / "eval_zh_benchmarks.py").exists():
    candidate = RECIPE_DIR / "guide" / "finetuning" / "ling-mini-2.0" / "zh-benchmark-eval"
    if (candidate / "eval_zh_benchmarks.py").exists():
        RECIPE_DIR = candidate
print("Recipe dir:", RECIPE_DIR)

# 在全新环境中安装与驱动匹配的 CUDA PyTorch 后，可取消注释安装其余依赖：
# subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(RECIPE_DIR / "requirements.txt")], check=True)
```

+++

模型权重（约 32.5 GB）只需下载一次。`hf download` 支持断点续传，并把 revision 记录到本地目录元数据里。

```{code-cell} ipython3
MODEL_DIR = Path(os.environ.get("MODEL_DIR", RECIPE_DIR / "models" / "Ling-mini-2.0"))
RESULTS_DIR = RECIPE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if not (MODEL_DIR / "config.json").exists():
    subprocess.run(
        ["hf", "download", "inclusionAI/Ling-mini-2.0", "--local-dir", str(MODEL_DIR)],
        check=True,
    )
print("Model directory:", MODEL_DIR)
```

+++

## 6. 运行评测

先用 C-Eval 20 题和 CMATH 20 题做一次冒烟（权重加载完成后约两分钟），确认链路正常：

```{code-cell} ipython3
subprocess.run(
    [
        sys.executable, str(RECIPE_DIR / "eval_zh_benchmarks.py"),
        "--model", str(MODEL_DIR),
        "--trust-remote-code",
        "--tasks", "ceval,cmath",
        "--max-problems", "20",
        "--max-problems-cmath", "20",
        "--output", str(RESULTS_DIR / "smoke.json"),
    ],
    cwd=str(RECIPE_DIR),
    check=True,
)
```

+++

完整跑 C-Eval、CMMLU 以及结果表使用的 200 题确定性 CMATH 采样。结果表三行均使用默认 512-token 预算；16-token 预算下 CMMLU 约 50 分钟更快，但会截断 414 道长解答题，成绩为 72.67%。

```{code-cell} ipython3
subprocess.run(
    [
        sys.executable, str(RECIPE_DIR / "eval_zh_benchmarks.py"),
        "--model", str(MODEL_DIR),
        "--trust-remote-code",
        "--tasks", "ceval,cmmu,cmath",
        "--mc-max-new-tokens", "512",
        "--max-new-tokens", "512",
        "--max-problems-cmath", "200",
        "--output", str(RESULTS_DIR / "ling-mini-2.0-zh.json"),
    ],
    cwd=str(RECIPE_DIR),
    check=True,
)
```

+++

使用对数概率协议评测 base 模型。先下载 `Ling-mini-base-2.0`，再构造一个复用权重、但在 `config.json` 中关闭未使用 MTP 层的本地 eval 目录；独占显卡且显存允许时可增大 `--batch-size`。

```{code-cell} ipython3
BASE_MODEL_DIR = Path(os.environ.get("BASE_MODEL_DIR", RECIPE_DIR / "models" / "Ling-mini-base-2.0"))
BASE_EVAL_DIR = RECIPE_DIR / "models" / "Ling-mini-base-2.0-eval"
if not (BASE_MODEL_DIR / "config.json").exists():
    subprocess.run(
        ["hf", "download", "inclusionAI/Ling-mini-base-2.0", "--local-dir", str(BASE_MODEL_DIR)],
        check=True,
    )
BASE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
for item in BASE_MODEL_DIR.iterdir():
    if item.name in ("config.json", ".cache"):
        continue
    target = BASE_EVAL_DIR / item.name
    if not target.exists():
        target.symlink_to(item.resolve())
base_config = json.loads((BASE_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
base_config["num_nextn_predict_layers"] = 0
(BASE_EVAL_DIR / "config.json").write_text(json.dumps(base_config, indent=2), encoding="utf-8")

subprocess.run(
    [
        sys.executable, str(RECIPE_DIR / "eval_zh_benchmarks.py"),
        "--model", str(BASE_EVAL_DIR),
        "--trust-remote-code",
        "--protocol", "ll",
        "--tasks", "ceval,cmmu",
        "--device", "cuda:0",
        "--batch-size", "1",
        "--output", str(RESULTS_DIR / "ling-mini-base-2.0-ll.json"),
    ],
    cwd=str(RECIPE_DIR),
    check=True,
)
```

+++

## 7. 查看结果

```{code-cell} ipython3
summary = json.loads((RESULTS_DIR / "ling-mini-2.0-zh.json").read_text(encoding="utf-8"))
for name, result in summary["results"].items():
    print(f"{name:6s} {100 * result['accuracy']:6.2f}%  ({result['correct']}/{result['num_problems']}, {result['elapsed_s']:.0f}s)")
    if "per_grade" in result:
        for grade, acc in result["per_grade"].items():
            print(f"  grade {grade}: {100 * acc:.1f}%")

# 抽查预测（优先看错题）及其原始生成文本。
pred_path = RESULTS_DIR / "ling-mini-2.0-zh.json.predictions.jsonl"
predictions = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
wrong = [p for p in predictions if p.get("passed") == 0 or (p.get("predicted") != p.get("gold") and p.get("passed") is None)]
print(f"\n{len(wrong)} wrong/unparsed predictions out of {len(predictions)}; first 3:")
for p in wrong[:3]:
    print(p["task"], p["index"], "gold=", p["gold"], "pred=", p["predicted"], "| tail:", repr(p["completion"][-120:]))

base_summary_path = RESULTS_DIR / "ling-mini-base-2.0-ll.json"
if base_summary_path.exists():
    base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
    print("\nLing-mini-base-2.0 (protocol=ll):")
    for name, result in base_summary["results"].items():
        print(f"{name:6s} {100 * result['accuracy']:6.2f}%  ({result['correct']}/{result['num_problems']}, {result['elapsed_s']:.1f}s)")
```
