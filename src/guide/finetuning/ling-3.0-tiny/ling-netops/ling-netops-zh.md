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

# 用光口巡检数据微调 Ling-3.0-tiny 的多轮工具调用

[@ljh136123](https://github.com/ljh136123) · [Issue #11](https://github.com/inclusionAI/ling-cookbook/issues/11) · [English](ling-netops.ipynb)

光传输网巡检时，值班人员要判断是否需要复测光功率，以及该复测哪条连接。告警里没有完整的测量记录。功率变化清单按设备和端口列出，原始读数却要用连接编号查询。值班人员需要在清单、连接台账和历史读数之间来回核对。

这份教程用单卡 QLoRA 微调 **Ling-3.0-tiny**，让模型根据每次查询的结果决定下一步。本任务把接收功率下降 10 dB 设为复测门槛。如果所有端口的降幅都低于门槛，查完清单就能结束。若有端口达到门槛，模型要选出一个符合条件的端口，查到连接编号，再核对两次读数。最终建议附上所引用的查询记录编号，供值班人员复核。

## 微调前后

在第三套网络拓扑的 8 个通道上，按原始端口顺序逐条评测。两组都使用相同的 BF16 底座、提示词和工具，通过 Transformers 贪心解码。**只有复测决定符合衰减器的设定，且模型引用的实测记录能支持决定，才算通过。** 多个端口符合条件时，查证其中任意一个即可。

| 指标 | 原生模型 | 发布的 LoRA |
| --- | ---: | ---: |
| 端到端通过率 | 18.40%（53/288） | **97.92%（282/288）** |
| 成功查到端口对应的连接 | 63/133 | 133/133 |
| 核实符合复测条件的端口功率 | 58/133 | 133/133 |
| 首行未达门槛、后续有端口达标时通过 | 0/13 | 13/13 |
| 无需复测却建议复测 | 73/152 | 3/152 |

288 个调节步骤中，仪表设定有 136 次达到复测门槛、152 次低于门槛。前者有 3 次实测降幅不足 10 dB，仍计入总分。因此能从清单中找到复测对象的有 133 次，其中 13 次需要跳过首行。另有 8 次复位单独统计。

发布的 LoRA 保留了原生模型通过的 53 个步骤，并多通过 229 个步骤。按未取整的通过率计算，提升了 79.51 个百分点。8 个通道各多通过 22 至 35 个步骤。

用 CPU 运行前四节即可从保存的模型输出复算结果。要在 GPU 上重新生成回复或训练，完成第 1 节的下载后直接看第 5 节。

[训练配置](rx/config.json) · [推理脚本](hf_inference.py) · [评分脚本](pair_score.py) · [训练集和评测集](https://github.com/ljh136123/ling-cookbook/releases/download/ling-optical-inspection-v3.0.2/ling-optical-inspection-data-v3.0.2.zip) · [LoRA](https://github.com/ljh136123/ling-cookbook/releases/download/ling-optical-inspection-v3.0.2/ling-optical-inspection-lora-v3.0.2.zip) · [SHA-256](https://github.com/ljh136123/ling-cookbook/releases/download/ling-optical-inspection-v3.0.2/SHA256SUMS)

## 1. 跑一遍工具调用

从仓库根目录或 Notebook 所在目录启动。第一格只需要 Python 3.10 或更高版本的标准库。它会把原生模型和微调模型保存的请求交给工具执行，并打印每次查询和最终引用。

```{code-cell} ipython3
import json
import os
import sys
from pathlib import Path

home = Path.cwd()
if not (home / "rx" / "tools.py").is_file():
    home = home / "guide/finetuning/ling-3.0-tiny/ling-netops"
assert (home / "rx/tools.py").is_file()
sys.path.insert(0, str(home))
from rx.examples import describe, examples

cases = list(examples())
assert cases[0][1]["adapted"].messages[:2] == cases[1][1]["adapted"].messages[:2]
for sid, traces in cases:
    print(sid, [p["drop_db"] for p in traces["adapted"].screen["ports"]], "dB")
    for name, session in traces.items():
        print(f"  {name:10} {describe(session)}")
```

### 下载数据和权重

下一格会下载缺少的 ZIP，按 `assets.json` 校验文件。离线运行时，把两个 ZIP 放进同一目录，用环境变量 `LING_OPTICAL_ASSETS` 指向它。

也可以在 `guide/finetuning/ling-3.0-tiny/ling-netops/` 下直接执行以下命令。

```bash
python -B -S -m rx.examples
python -B -S hydrate.py --download
python -B -S -m rx.verify
python -B -S -m unittest test_setup
```

主表对应 `Transformers BF16 native-lora` 这一行，预期结果为 `53/288 -> 282/288`。末尾的批量推理结果见第 5 节。

```{code-cell} ipython3
from hydrate import install

local = os.environ.get("LING_OPTICAL_ASSETS")
install(local or home, download=not local)

from rx.eval import inputs
from rx.tools import HOME, lines, site
from rx.train import OUT, C

views = inputs()
settings = dict(lines(HOME / "audit/operations.jsonl"))
assert set(views) == set(settings)
print(len(views), "observations", sum(v["kind"] == "reset" for v in settings.values()), "resets")
```

### 参数如何从上一轮传给下一轮

模型先收到活动告警 JSON。每轮最多调用一个工具，整个会话最多调用六次。

| 工具 | 参数来源 | 返回值 |
| --- | --- | --- |
| `query_rx_changes` | 无参数 | 可比端口数和降幅最大的三行记录 |
| `query_topology` | 同一行的 `resource_id` 和 `port` | 连接台账，含 `connection_id` |
| `query_optical_power` | 台账返回的 `connection_id` | 两次收发功率，单位 dBm |

下面从模型保存的输出中逐轮重放一次复测。工具从实测数据中读取结果，模型下一轮提交的参数和最终引用都来自原始输出。`evidence_refs` 里的数字对应每轮查询的序号。

```{code-cell} ipython3
from rx.demo import detail

sid, traces = cases[3]
record = detail(sid, traces["adapted"])
for step in record["steps"]:
    print(step["index"], step["call"])
    print(step["returned"])
print(record["answer"])
assert record["verified"]


```

最大降幅低于 10 dB 时，模型只需引用清单并返回 `below_limit`。有多个端口达到门槛时，选任意一个查完台账和功率即可返回 `recheck_rx`。工具协议还保留了缺测时的 `review`，这批记录只覆盖前两种处置。

## 2. 从功率读数构建训练会话

数据来自[北京邮电大学的光传输设备实验](https://github.com/shengnanli1996/optical-network-fault-dataset/blob/79b4a4fc6f31d04e7b2fe69966ac853ee471d863/docs/data_collection.md)。实验从 2 dB 开始调节光衰减器，每次增加 0.5 dB，等待 10 秒后采集，直至 20 dB，最后复位。本文按相对起点的增量评分，增加 10 dB 对应仪表读数 12 dB。

[重建脚本](rebuild.py)按通道、端口和指标匹配两次采集，统一换算为 dBm，排除低于或等于 −60 dBm 的读数。收光降幅等于参考值减去当前值。仪表设定单独保存在评分表里。

- **训练**用拓扑一和二的 11 个通道，共 407 条观测。按会话去重，再构建成对的参考时刻和不同的端口排列。
- **测试**用拓扑三的 8 个通道。296 条观测只有 30 种初始告警，查完清单后能区分 294 种输入。忽略端口顺序后，训练和测试没有重复的“告警＋清单”组合。

### 让每个位置都有达标样本

用三位数字记录三个端口是否达到门槛。`010` 表示只有第二行达标。按设备排序时，这种情况只出现 1 次，只有第三行达标的情况则出现了 34 次。下面统计调整参考时刻和排列前后的分布。

```{code-cell} ipython3
from collections import Counter

from rx.augment import dataset, ports

before = lines(HOME / "data/train.jsonl")
after = dataset(HOME, C["strategy"])
assert after == lines(HOME / "data/sft.jsonl")


def flags(row):
    return "".join("1" if p["drop_db"] >= 10 else "0" for p in ports(row))


for group in (before, after):
    print(len(group), "histories", sorted(Counter(map(flags, group)).items()))
```

**调整端口顺序。** 最终训练配方保留原始清单，对新增的成对记录做三次循环排列。每个端口在三个位置各出现一次，设备、槽位和端口一起移动。第 3 节的 `orders` 及其两个加权变体对混合清单和最大降幅在 [8, 10) dB 的清单枚举六种排列。

**改参考时刻。** 固定当前读数、告警和三个端口，从同一通道选择两个更早的实测时刻作参考。两次比较的最大降幅都在 8–12 dB 之间，一次低于 10 dB，另一次达到门槛且至少还有一个端口未达标。排除初始基准，每个当前时刻只取跨过门槛且差值最小的一对。

```{code-cell} ipython3
pairs = lines(HOME / "data/windows.jsonl")
example = next(p for p in pairs if p["current"] == "0420f7d6269807deaf7e73fc")
a, b = example["views"]
assert a["alarms"] == b["alarms"] and a["topology"] == b["topology"]
from rx.augment import training_messages

for v, target in ((a, "below_limit"), (b, "recheck_rx")):
    messages = training_messages(v, target)
    print([p["drop_db"] for p in v["changes"]["ports"]], json.loads(messages[-1]["content"]))
```

前两套拓扑产生 142 对记录。原始观测去重后有 402 条会话，加上 142 × 2 × 3 条配对会话，去掉 9 条重复会话，得到 1,245 条。实现见 [rx/augment.py](rx/augment.py)。

### 从原始 ZIP 重新构建

从[原作者的 v1.0.0 发布页](https://github.com/shengnanli1996/optical-network-fault-dataset/releases/tag/v1.0.0)下载三个拓扑 ZIP 和文件名以 `documentation-and-metadata.zip` 结尾的元数据包。保留原文件名，把下面的 `../bupt` 换成存放目录。`--check` 会逐字节比较重建的 9 份输入和已发布版本。

```bash
python -B -S rebuild.py ../bupt ../rebuilt --check
python -B -S -m rx.verify --raw ../bupt
```

## 3. 比较训练数据和损失函数

从前两套拓扑中整组留出三个通道作开发集，共 111 条观测，其中 23 条清单同时含有达标和未达标端口。训练侧还剩 291 条原始会话。每条开发观测展示六种顺序，六次都给出充分证据才算稳定通过。

| 配方 | 改动 |
| --- | --- |
| `original` | 原始会话 |
| `repeat` / `orders` | 同样的训练次数，分别重复原序和枚举六种排列 |
| `weighted` | 在 `orders` 上，将清单后首个生成词元的损失权重调到 12 倍，按总权重归一化 |
| `turn` | 仍用 `orders` 的数据。全部助手词元的平均损失和清单后整轮回复的平均损失各占一半 |
| `fixed` / `windows` | 都用成对的实测参考，分别固定原序和循环移位 |

七组使用相同的专家量化和批量贪心解码。

```{code-cell} ipython3
from rx.experiments import study

print("method    rows steps original/111 all6/111 mixed6/23 skip/82  stop-early  wrong-port")
for name, r in study():
    p = r["presentations"]
    print(
        f"{name:9} {r['records']:4} {r['steps']:5} {r['original']['proof']:12} "
        f"{r['all_six']:8} {r['mixed_all_six']:9} {r['must_skip_first']['proof']:7} {p['early_stop']:11} {p['wrong_port']:11}"
    )
```

| 分组 | 训练条数 | 更新次数 | 六种排列均通过 / 111 | 混合清单均通过 / 23 | 提前停止 / 666 | 选错端口 / 666 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 291 | 146 | 87 | 3 | 18 | 23 |
| `repeat` | 621 | 312 | 104 | 18 | 9 | 5 |
| `orders` | 621 | 312 | 108 | 22 | 8 | 0 |
| `weighted` | 621 | 312 | 97 | 11 | 4 | 15 |
| `turn` | 621 | 312 | 109 | 22 | 1 | 0 |
| `fixed` | 858 | 430 | 106 | 20 | 10 | 0 |
| `windows` | 858 | 430 | 109 | 23 | 3 | 0 |

只看原始顺序，`repeat` 和 `orders` 都通过了 108/111。换遍六种顺序后，稳定通过数分别是 104 和 108。固定训练量后，行序仍会影响结果。

`turn` 和 `windows` 都有 109 条观测稳定通过。再看首行未达标、需要继续查的 82 次展示，`turn` 通过 81 次，`windows` 通过 82 次。因此用 `windows` 配合普通交叉熵重训。

## 4. 检查模型在哪一步出错

第 3 节用前两套拓扑的开发集选择配方，再用这两套拓扑的全部训练数据重训。第三套拓扑曾用于前期分析，本节在它的原始端口顺序上核对主表。

```{code-cell} ipython3
from pair_score import print_comparison, replay, score
from rx.score import label

checks = HOME / "audit/checks"
systems = ("native-bf16", "native-lora")
base_file = checks / "native-bf16.jsonl"
main = score(base_file, checks / "native-lora.jsonl")
print_comparison({"base": main["base"], "LoRA": main["adapted"]})
print("paired changes", main["comparison"]["moves"])
print("net changes per channel", dict(sorted(main["comparison"]["channel_deltas"].items())))


```

在实测降幅达到门槛的 133 张清单中，原生模型每次都写出了 `query_topology`，但只有 63 次成功查到台账。其中 58 次查到了符合条件的端口功率。另外 70 轮回复违反了每轮一次的调用约定，49 次同时发出两条，21 次同时发出三条。这 70 轮都没有执行台账查询。

微调后，133 次都查到了符合条件的端口功率。计入 8 次复位后，296 次巡检平均成功执行的工具调用从 2.084 次降到 1.919 次。被拒绝的请求不计入执行次数。

### 处置和证据分别评分

[评分器](rx/score.py)逐轮执行模型请求，检查清单、台账、功率和引用能否对应到同一条连接。模型可以选择与示范不同的合格端口，也可以改变查询次数。下方的 `evidence only` 单独统计证据是否充分，主表还要求复测决定符合仪表设定。

```{code-cell} ipython3
from rx.positions import detailed


def grade(name):
    raw = replay(checks / (name + ".jsonl"), views)
    return {k: label(k, r, settings[k]) for k, r in raw.items()}


graded = {n: grade(n) for n in systems}

for name in systems:
    result = detailed(checks / (name + ".jsonl"), views, settings)
    print(name, "evidence only", result["proof"], "of", result["n"], "joint", result["outcomes"])
conflicts = [v for v in graded["native-lora"].values() if v["measured"] != v["actual"]]
assert len(conflicts) == 3
print(sorted((v["channel"], v["setting_db"], v["peak"]) for v in conflicts))
print("Original-order lists with an ineligible first entry and a valid alternative")
for k, row in graded["native-bf16"].items():
    if not row["reset"] and row["measured"] and not row["first_is_hot"]:
        drops = [p["drop_db"] for p in views[k]["changes"]["ports"]]
        print(k[:8], drops, "base", row["passed"], "LoRA", graded["native-lora"][k]["passed"])

from pair_score import sessions

current = sessions(checks / "native-lora.jsonl", views)
print("False rechecks with LoRA")
for k, row in graded["native-lora"].items():
    if row["false_recheck"]:
        case = current[k]
        readings = case.actions[-1][1]["rx_dbm"]
        print(k[:8], "peak", row["peak"], "dB", readings, case.answer, "supported", case.proof())
```

发布的 LoRA 有 6 个步骤未通过。其中 3 次仪表增量为 10.0 dB，最大实测降幅却分别为 9.9、9.5 和 9.9 dB。这时建议复测缺少测量依据，停止又与仪表设定不符。另外 3 次是误报。

记录 `630eb49e` 中，三个降幅是 7.4、9.0、9.0 dB。模型查到连接 `C175` 的收光功率从 −13.6 降到 −22.6 dBm，降幅仍是 9.0 dB，却给出了复测建议。

### 同一张清单换个顺序会怎样

这里检查模型能否根据实测数据给出有依据的结论，只看证据，不用仪表设定判分。换序测试覆盖全部 296 条观测，每条展示六次。参考时刻测试另取 108 对记录，在当前读数相同的情况下改变参考时刻，检查模型是否能分别给出停止和复测两种决定。

```{code-cell} ipython3
from rx.experiments import standard

audit = standard()
r = audit["native-lora"]
order = r["orders"]
print(
    "All six",
    order["all_six"],
    "/",
    order["observations"],
    "mixed",
    order["mixed_all_six"],
    "/",
    order["mixed"],
)
print(
    "Eligible first vs skip first",
    f"{order['mixed_first_eligible_rate']:.2%}",
    f"{order['mixed_skip_first_rate']:.2%}",
)
print("Different decisions across orders", order["changed_decision"])
print("Different references", r["controls"])
print("Unbound requests", r["unbound"])

from rx.augment import presentations
from rx.tools import parse

key = "235daee5fd0bad02a6eda2d2"
shown = dict(presentations({key: views[key]}))
for row in lines(checks / "native-lora-orders.jsonl"):
    if row["id"] not in (key + ".012", key + ".102"):
        continue
    ports_shown = shown[row["id"]]["changes"]["ports"]
    query, _ = parse(row["texts"][1][0])
    requested = site(query["arguments"])
    offered = [site(p) for p in ports_shown]
    print(row["id"][-3:], offered, "request", requested, row["stop"])
    assert (requested in offered) == (row["stop"] == "answered")
```

256/296 条观测在六种排列下都有充分证据。41 张混合清单中有 36 张通过这一检查。按每条混合清单等权，首行达标时的通过率为 100.00%，首行未达标时为 93.90%。换用两个参考时刻后，100/108 对的两次决定都有证据。

**换序后的参数错配**　观测 `235daee5` 的三行都满足门槛。交换前两行后，模型请求了 `NE1-4/11 T_IN`。清单里有 `NE1-4/1 WIN` 和 `NE1-1/11 T_IN`，没有这个组合。执行器以 `unbound_port` 结束了这次查询。1,776 次展示中共 50 次发生这类错误，涉及 28 条观测，全部发生在三个端口均达标时。有 7 条观测在不同排列下分别得到过停止和复测两种答案。

```{code-cell} ipython3
connections = set()
for name, ep in cases[2][1].items():
    print(name, describe(ep))
    assert ep.proof()
    connections.add(ep.answer["resource"])
assert len(connections) == 2
```

上面两次查询选择了不同的连接，两份结论都有证据支持。迁移到其他业务时，可从 [rx/tools.py](rx/tools.py) 的 `Session.fetch` 和 `Session.proof` 入手，先定义每轮能查到什么，再定义哪些查询记录足以支持最终动作。同步调整 [rx/score.py](rx/score.py) 的独立证据检查和业务标签。

## 5. 单卡训练和推理

```{code-cell} ipython3
from rx.verify import adapter

summary = json.loads((OUT / "summary.json").read_bytes())
assert summary["config"] == C
print("trainable", adapter(OUT / "adapter"), "steps", summary["steps"], "peak MiB", summary["peak_mib"])
print("training", summary["training"])
print("GPU", summary["gpu"], summary["dependencies"])
print("model revision", C["revision"])
print("adapter SHA-256", summary["weights"])
```

环境为 Linux、Python 3.12、RTX 4090 D 24 GB、CUDA 12.8。冻结的路由专家用 NF4 保存，其余底座保留 BF16。用 PEFT 给最上面 12 个块的注意力投影加上 LoRA，秩为 16，alpha 为 32，可训练参数共 2,617,344 个。按官方对话模板编码，只对助手输出计算损失。

主实验用种子 136123，AdamW 学习率 0.0002，梯度累积 4 次。训练 2 轮，共 624 次更新，保存最后一步的适配器。每轮 1,158,643 个词元中有 64,654 个参与监督。训练耗时 464.59 秒，峰值显存 15,823 MiB。启动训练需要至少 20,000 MiB 空闲显存。

主表用 Transformers 在 BF16 底座上逐条推理。第 3 节开发实验和验证输出末尾的 `Batched checks` 使用批量解码，后者在 `nf4-base` 和 `sft` 之间比较同一量化配置下的结果。这两组解码方式分别统计。

在 `ling-netops/` 目录下打开终端，先完成第 1 节的数据和权重下载，再执行以下命令。加载[固定版本底座](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)前，脚本会校验 41 个文件。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps fla-core==0.4.2 flash-linear-attention==0.4.2
python -m pip check
export LING_HOME="$HOME/models/Ling-3.0-tiny"
python -m recipe.model_files "$LING_HOME" --download
bash run.sh -m rx.train --check
```

### 用已发布的 LoRA 推理

前两条命令各跑两个示例，中间三条对比原生模型和已发布的 LoRA，最后四条检查换序和参考时刻。推理关闭思考和采样，每轮最多生成 96 个词元。输出文件使用新路径。

```bash
bash run.sh hf_inference.py
bash run.sh hf_inference.py --adapter
bash run.sh hf_inference.py --save base.jsonl
bash run.sh hf_inference.py --adapter --save lora.jsonl
python -B -S pair_score.py base.jsonl lora.jsonl

bash run.sh hf_inference.py --adapter --orders --save orders.jsonl
python -B -S -m rx.positions orders.jsonl
bash run.sh hf_inference.py --adapter --paired --save paired.jsonl
python -B -S -c "from pathlib import Path; from rx.experiments import pair_check; print(pair_check(Path('paired.jsonl')))"
```

### 自己训练

`workspace.py` 在新目录里放入训练会话和模型可见的观测。训练结束后，把新 LoRA 加载到 BF16 底座上，用上一步保存的 `base.jsonl` 比较微调前后的表现。

```bash
python -B -S workspace.py ../power-run
bash ../power-run/run.sh -m rx.train
bash ../power-run/run.sh hf_inference.py --adapter --save fresh.jsonl
python -B -S pair_score.py base.jsonl ../power-run/fresh.jsonl
```

### 复现批量推理和开发集实验

要复算批量推理的结果，在同一个训练目录中依次运行四组推理。每组生成后再用 `--mode verify` 按原始请求回放。`--score-from` 会把输出和仪表设定合到单独的评分目录。

```bash
for arm in bf16-base nf4-base sft reorder
do
    bash ../power-run/run.sh -m rx.eval "$arm"
    bash ../power-run/run.sh -m rx.eval "$arm" --mode verify
done
python -B -S workspace.py ../power-rescore --score-from ../power-run
(cd ../power-rescore && python -B -S -m rx.verify)
```

下面以 `orders` 为例复现第 3 节的开发实验。

```bash
python -B -S workspace.py ../dev-order --development orders
bash ../dev-order/run.sh -m rx.train
bash ../dev-order/run.sh -m rx.eval sft
bash ../dev-order/run.sh -m rx.eval sft --mode verify
python -B -S -m rx.positions ../dev-order/rx/results/sft/predictions.jsonl --development
```

## 数据和参考资料

- [原始数据](https://doi.org/10.5281/zenodo.23471382)由北京邮电大学 Shengnan Li、Fubin Wang、Min Zhang、Danshi Wang 于 2026 年发布，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本例做了单位换算、端口匹配、参考配对、清单重排和工具轨迹构建。
- 工具调用评测参考 [BFCL，ICML 2025](https://proceedings.mlr.press/v267/patil25a.html) 和 [ToolSandbox，Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.65/)。换序测试参考[选项顺序敏感性研究，Findings of NAACL 2024](https://aclanthology.org/2024.findings-naacl.130/)。

## AI 使用策略报告

我用 Codex 协助处理测量数据、编写训练脚本和排查失败记录。原生模型在 133 次需要查台账的巡检中都写对了工具名，却只查到 63 次台账。我让 Codex 把模型原文、执行器收到的请求和工具返回值按轮次对齐，发现有 49 次在一轮发出两条查询，21 次发出三条。执行器每轮只接受一条。我据此把工具选择、台账查询和功率核实分开统计，并补了回归测试。

针对清单里已有端口达到门槛、模型却提前结束的问题，我让 Codex 固定读数，只打乱端口顺序，逐轮比较模型的选择。它建议把清单后首个生成词元的损失权重提高到 12 倍。在开发集的 666 次测试里，提前结束从 8 次降到 4 次，选错端口却从 0 次增到 15 次。我保留了普通交叉熵，改用同一组读数配合不同参考时刻训练，并轮换端口位置。最后用相同的 858 条训练会话对比固定顺序和轮换顺序。开发集里有 23 张清单只有部分端口达到复测门槛，六种顺序下都能给出有效结论的从 20 张增至 23 张。
