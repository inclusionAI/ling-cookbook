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

# 用 Ling-3.0-tiny 做 Agent 工具调用失败后的恢复决策

XuJunhao · [@moumou-xu](https://github.com/moumou-xu) · [开源轻训营 #11](https://github.com/inclusionAI/ling-cookbook/issues/11)

查询接口报日期格式错误。用户已经提供日期时，Agent 应该修正参数。用户没有给日期时，Agent 应该追问。只看报错文本，很难区分这两种情况。

本例用 1,536 条中文合成样本对 Ling-3.0-tiny 做 BF16 LoRA 微调。模型根据失败参数、用户信息、报错、重试额度和备用工具状态选择下一步，模拟器执行超时恢复流程。

## 1. 输入和动作

| 动作 | 选择条件 |
|---|---|
| A 原样重试 | 请求超时且有剩余额度 |
| B 修正参数 | 日期错误，用户已提供日期 |
| C 切换工具 | 服务停用或重试耗尽，有等价备用工具 |
| D 询问用户 | 日期错误，用户没有提供日期 |
| E 停止并报告 | 服务停用或重试耗尽，也没有备用工具 |

在本教程目录运行以下单元格。先用 Python 3.12 的标准库生成数据、运行测试并复算已记录的结果。

```{code-cell} ipython3
import os
import subprocess
import sys
from pathlib import Path

def run(*args):
    subprocess.run([sys.executable, "-u", *args], check=True)

run("recovery.py")
run("-m", "unittest", "-q", "test_recovery")
run("verify.py")
```

## 2. 数据划分

[生成器](recovery.py) 为每种工具和错误措辞组合生成 64 道题，覆盖 4 个日期样例、2 种备用工具状态、2 种重试额度和 4 种情况（日期已知、日期未知、服务停用、请求超时）。

| 数据集 | 工具数 | 每类错误的措辞数 | 样本数 |
|---|---:|---:|---:|
| 训练 | 8 | 3 | 1,536 |
| 验证 | 2 | 1 | 128 |
| 测试 | 4 | 1 | 256 |

三组各用不同的工具名和报错措辞，所有工具共用日期接口。测试集还改变了字段顺序和缺失值写法。下面两条样本只有用户提供的信息不同。

```{code-cell} ipython3
from recovery import cases
from itertools import islice

for case in islice(cases("test"), 2):
    print(case.prompt(), "→", case.target())
```

## 3. 准备单卡环境

本次实验使用 Linux、Python 3.12、PyTorch 2.8.0+cu128 和原生 BF16。服务器报告 RTX 4080 SUPER，可见显存 31.5 GiB。正式训练中 PyTorch 分配显存峰值为 14.90 GiB。

在独立环境中按下面的示例安装依赖。从 [ModelScope](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) 下载基座后，将环境变量 `MODEL` 指向本地快照。加载器会执行快照内的模型代码，请先检查来源和版本。本次记录只保留了模型名称和环境版本。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt modelscope==1.40.3
python -m pip check
export MODEL="$HOME/models/Ling-3.0-tiny"
modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir "$MODEL"
```

```{code-cell} ipython3
model = Path(os.environ.get("MODEL", "~/models/Ling-3.0-tiny")).expanduser()
out = Path("runs/trial")
assert (model / "config.json").is_file(), model

def experiment(mode, *args):
    run("run.py", mode, "--model", str(model), "--out", str(out), *args)
```

## 4. 训练与推理

先试跑一次更新，再评测原始模型和加入规则提示的原始模型。按 [训练配置](train_config.json) 微调注意力投影层，固定基座，监督下一动作字母的全词表交叉熵。LoRA 秩 8，alpha 16，可训练参数 1,929,216。微批 1，梯度累积 16 次，训练 2 轮共 192 次更新。

已有适配器时，将 `adapter_config.json` 和 `adapter_model.safetensors` 放在 `runs/trial/adapter/`，直接运行单条推理。

```{code-cell} ipython3
if not (out / "adapter").exists():
    experiment("smoke")
    experiment("baseline", "--split", "dev")
    experiment("train", "--epochs", "2", "--seed", "42")
```

**单条推理**　这条查潮汐请求没有给出有效日期，用户也未提供日期。记录的模型输出为 D（询问用户）。脚本自动追加动作列表，关闭思考模式，取 A 到 E 中下一词元得分最高的字母。

```{code-cell} ipython3
query = ("查潮汐返回「无法将输入转换为日历日期」。可替代服务：无。"
         "调用日期=N/A（需 YYYY-MM-DD），用户提供的信息：未指定日期。还允许原样再试 0 次。")
experiment("infer", "--query", query)
```

## 5. 在相同输入上比较三组模型

原始模型和 LoRA 使用相同提示。规则提示组给原始模型额外提供动作选择规则。每次评测在输出目录保存三份 JSON，包含逐题预测和超时轨迹。

```{code-cell} ipython3
experiment("eval", "--split", "dev")
experiment("eval", "--split", "test")
```

| 指标 | 原始模型 | 规则提示 | LoRA |
|---|---:|---:|---:|
| 验证集首步准确率 | 46.09% | 50.78% | 99.22% |
| 测试集首步准确率 | 26.95% | 35.55% | **56.25%** |
| 测试集 Macro-F1 | 0.206 | 0.346 | **0.497** |
| 超时恢复成功 | 48/64 | 45/64 | 48/64 |
| 额度耗尽后仍提出重试 | 11/64 | 17/64 | **0/64** |
| 平均调用次数 | 2.02 | 2.20 | 2.06 |

**首步选择。** 在 256 条测试题中，LoRA 答对 144 题，比原始模型多 75 题。其中 56 题的净增来自询问用户日期。LoRA 在验证集与测试集上的准确率相差 42.97 个百分点。测试时同时改变了多种输入特征。

**超时恢复。** 取 32 条还可重试的超时状态，各模拟一次短暂故障和持续故障。短暂故障可通过重试恢复，持续故障需要备用工具。16 个持续故障没有备用工具，故 64 个回合中有 48 个可恢复。原始模型与 LoRA 均恢复了全部 48 个。模拟器拦截超额请求，调用次数包括首次失败。

**错例。** 用户已提供日期时，LoRA 只在 64 条日期错误中修正了 10 条。以查潮汐为例，调用日期为 N/A，用户给出 2026-12-01，且无备用工具。重试额度为零时模型选 B，额度改为一次时却选 A。下面从[逐题记录](results/predictions.csv)复查这对样本和[汇总指标](results/metrics.csv)。

```{code-cell} ipython3
import csv

with open("results/predictions.csv", encoding="utf-8") as f:
    test = [row for row in csv.DictReader(f) if row["split"] == "test"]
for i, case in enumerate(cases("test")):
    if i in (1, 5):
        print(case.prompt(), "expected", test[i]["expected"], "LoRA", test[i]["lora"])
```
