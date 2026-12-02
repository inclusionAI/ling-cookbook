---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# WebShop 电商问答任务规划：Ling-3.0-tiny QLoRA

这份 Recipe 用 Ling-3.0-tiny 将购物问题和上一轮商品清单转换成 JSON 计划。计划包含搜索、商品详情或比较动作，以及预算、尺码、商品序号和需要核对的属性。问答台按计划检索商品目录，再把证据交给 Kaggle 上的 Ling 生成回答。目录缺少历史价格或实时库存时，回答会说明缺项。[项目与交付清单](https://github.com/AaronYue77/webshop-ling-rag/blob/main/DELIVERY.md)

## 数据与训练设置

| 数据划分 | 问题数 | 用途 |
|---|---:|---|
| 训练集 | 1,246 | 用问题、对话上下文与参考 JSON 计划做监督微调 |
| 验证集 | 156 | 训练期间通过固定抽样监测参考计划损失 |
| 测试集 | 156 | 微调完成后对照底座和 LoRA，每题另有配对改写 |

训练集和验证集按 ASIN 家族与近重复商品分组。测试集逐题保留上下文、关键约束、参考计划及目录证据。[训练数据](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/data/sft/train.jsonl) · [验证数据](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/data/sft/validation.jsonl) · [测试数据](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/data/evaluation/webshop-new-156.jsonl)

正式训练在 Kaggle T4 × 2 实例中使用一张 GPU，采用 4-bit NF4 QLoRA。LoRA rank 为 8，alpha 为 16，dropout 为 0.05，学习率为 0.00015，梯度累积 16 步，序列长度 1152，训练一轮。训练损失仅计算参考计划的输出 token。[基座模型](https://huggingface.co/inclusionAI/Ling-3.0-tiny) · [训练配置](training/config.json) · [依赖清单](training/requirements.txt) · [正式训练产物](https://www.kaggle.com/code/aaronyue77/webshop-ling-rag/output?scriptVersionId=372062430)

## 评测结果

底座和 LoRA 使用相同的生成设置，在包含 156 道题的测试集上对照。正文格式检查使用相同的目录证据。

| 指标 | 底座 | LoRA |
|---|---:|---:|
| 合法计划率 | 71.15% | 94.23% |
| 任务宏 F1 | 25.40% | 70.41% |
| 计划校验与关键约束通过率 | 57.69% | 84.62% |
| 改写后任务宏 F1 | 30.86% | 68.81% |
| 正文格式通过率 | 98.72% | 99.36% |

任务宏 F1 先计算每道题的任务 F1，再对全部题目的 F1 取平均。计划校验与关键约束通过率按全部 156 道原问法计算。每道题先检查计划是否通过校验。题目指定了关键字段时，还要求这些字段全部与参考计划一致。题目未指定关键字段时，计划通过校验即计为通过。正文格式通过率衡量输出格式。下方脚本复跑原问法和改写问法的规划指标；逐题报告另提供固定目录证据下的正文结果和参考计划 token 损失。[发布指标](results/comparison.json) · [逐题评分与模型输出](https://github.com/AaronYue77/webshop-ling-rag/blob/main/docs/results/test/per-question.md)

## 准备数据

从本项目目录或 Cookbook 仓库根目录启动 Notebook，保留同目录下的 `training/` 和 `results/` 文件。在 Kaggle 复现时启用 Internet 和 GPU，也可导入原项目的[训练 Notebook](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/kaggle/webshop-ling-rag.ipynb)。数据来自固定提交，下载后核对 SHA-256。

```{code-cell} ipython3
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

root = Path.cwd()
if not (root / "training" / "evaluate.py").is_file():
    root = root / "guide/finetuning/ling-3.0-tiny/webshop-ling-rag"
if not (root / "training" / "evaluate.py").is_file():
    raise FileNotFoundError("Start Jupyter from the Cookbook root or the WebShop recipe directory.")

source = "https://raw.githubusercontent.com/AaronYue77/webshop-ling-rag/e465eea21b5a472f6caf6db13cb938a247318057/"
release = "https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/"
published = json.loads((root / "results/comparison.json").read_text(encoding="utf-8"))


def fetch_verified(url, destination, expected):
    if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == expected:
        return
    with urlopen(url, timeout=60) as response:
        content = response.read()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)


datasets = {
    "data/sft/train.jsonl": "0d861092fe04c43e9c16c74364edea750cbd376b64d15ded1dc9d58cedf395bd",
    "data/sft/validation.jsonl": "3a313d4ab69afbde45b8e5f94b5db750726276ec951200a2bfb711492b63ec96",
    "data/evaluation/webshop-new-156.jsonl": published["data_sha256"],
}
for path, checksum in datasets.items():
    fetch_verified(source + path, root / path, checksum)
print(f"Verified {len(datasets)} datasets; published test questions: {published['question_count']}")
```

## 加载权重并重跑训练、推理或评测

下方 GPU 单元默认跳过。将 `mode` 设为 `smoke` 可检查训练环境，设为 `train` 可复训。设为 `sample` 可在测试集的一道题上运行底座与 LoRA 推理，查看原问法和配对改写的生成计划。设为 `evaluate` 可重跑 156 道题的规划评测。评测完成后输出 `comparison.json` 和两组逐题计划。

[LoRA 权重](https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/adapter_model.safetensors) · [适配器配置](https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/adapter_config.json) · [运行配置](https://github.com/AaronYue77/webshop-ling-rag/releases/download/v1.0.0/webshop-config.json) · [规划评测代码](training/evaluate.py)

```{code-cell} ipython3
mode = "skip"  # skip, smoke, train, sample, evaluate

if mode not in {"skip", "smoke", "train", "sample", "evaluate"}:
    raise ValueError(f"Unknown mode: {mode}")

if mode != "skip":
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "WEBSHOP_MODEL_REVISION": published["model_revision"]}
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "training/requirements.txt"], cwd=root, check=True)

    if mode in {"smoke", "train"}:
        arguments = ["training/train.py", "--output", f"runs/{mode}"]
        if mode == "smoke":
            arguments.append("--smoke")
    else:
        adapter = root / "runs" / "published-adapter"
        adapter_files = {
            "adapter_model.safetensors": published["adapter_sha256"],
            "adapter_config.json": "42e16ae910929456b0ff441d626dad2fb0409979a037f777d3a1cbdce5ff4da5",
            "webshop-config.json": "309794ffda29c96c1c8860a2743bac12fdf65eab3aa181cb1f8b091db23185e3",
        }
        for name, checksum in adapter_files.items():
            fetch_verified(release + name, adapter / name, checksum)
        arguments = ["training/evaluate.py", "--adapter", str(adapter), "--split", "test", "--output", f"runs/{mode}"]
        if mode == "sample":
            arguments.extend(["--limit", "1"])

    subprocess.run([sys.executable, *arguments], cwd=root, env=env, check=True)
    if mode == "sample":
        for model in ("base", "adapter"):
            record = json.loads((root / "runs/sample" / f"{model}-predictions.jsonl").read_text(encoding="utf-8"))
            print(model, "original:", record["raw"], "paraphrase:", record["paraphrase_raw"], sep="\n")
```

可在 Windows 问答台中体验商品检索、追问和比较。[启动与连接指南](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/README.md#快速开始) · [Kaggle 推理 Notebook](https://www.kaggle.com/code/aaronyue77/webshop-ling-inference)

## AI 辅助记录

我用 ChatGPT 协助把购物问题拆成规划、检索和回答，编写代码与回归测试，并设计预算筛选、按序号追问和商品对比的中英文训练问法。调试时，模型曾把提示词示例写进正文。删掉示例后，复测又出现逐款推荐理由未通过校验的问题，于是我用目录证据检查每条理由是否有依据，并检查缺少历史价格时能否明确说明缺项。

在一次凉鞋追问中，模型识别了颜色和材质任务，却给出 `search` 并遗漏了商品序号。我用 ChatGPT 对照上一轮清单与模型计划，将提示词修改和复测条件具体到动作、序号、颜色与材质。查询已展示的第 2 款时，期望动作是 `detail`，序号为 `[2]`。我计划用 5 种同类问法复测，并核对正文是否引用原商品。[原项目的 AI 辅助记录](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/RECIPE.md#ai-辅助记录) · [同类测试题 W002](https://github.com/AaronYue77/webshop-ling-rag/blob/e465eea21b5a472f6caf6db13cb938a247318057/docs/results/test/per-question.md#w002)
