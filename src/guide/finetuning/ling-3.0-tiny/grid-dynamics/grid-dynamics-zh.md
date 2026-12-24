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

# 用 Ling-3.0-tiny 预测仓储网格中的下一步

这份练习研究一个小型、完全可观测的离散世界。给模型一张地图、机器人和货箱的位置，以及一次动作，模型只输出下一时刻的四个坐标。连续五步时，每一步都用上一次预测作为输入，墙体固定。它能检验文本模型执行局部动力学规则的能力。规则已写进提示词，不能据此推断模型从视频中发现了物理规律，或能做真实机器人控制。

## 一个可以手算的例子

在本目录运行。坐标从 0 开始，向下使 y 加 1。机器人在 (2,0)，箱子在 (2,1)，前方 (2,2) 是空地。向下会推箱子，向上则撞到边界。如果 (2,2) 被挡住，向下时两者均停在原地。

```{code-cell} python
from world import Board, messages, step

b = Board(5, ((0, 3), (1, 2), (2, 3), (4, 0), (4, 4)))
s = (2, 0, 2, 1)
for move in ["U", "D", "L", "R"]:
    print(messages(b, s, move)[1]["content"], "->", step(b, s, move))
```

## 同一地图不能同时出现在训练和测试中

固定随机种子 20261223。先将旋转、镜像后相同的墙体归为一组，再按地图划分。每张地图抽取可推动、推不动及远离箱子的三个起点。每个起点都标注四个动作。五步测试首个动作按这三种情况分层，后四步随机生成。训练只用单步样本。

```{code-cell} python
from evaluate import score, copy_state, no_push
from world import generate

splits = generate()
for split, cases in splits.items():
    print(split, len(cases) // 3, "maps,", len(cases) * 4, "transitions")
for control in (copy_state, no_push):
    print(control.__name__, score(splits["dev"], control))
```

CPU 检查只需要 Python 标准库。导出时选择尚不存在的目录。

```bash
python -B test_grid.py -v
python -B world.py ../grid-data
python -B evaluate.py
```

5×5 训练、验证、测试各有 96、12、24 张地图，7×7 另测 24 张。7×7 同时改变尺寸、坐标范围和墙体数量，不能单独归因于长度。总正确率受分布影响，固定把箱子当障碍物也能答对 11/12 的单步题，却推不动任何箱子。主指标用同一状态四个动作全部答对的比例，同时看四类事件等权平均、有效推箱准确率、五步全对、五步终点正确率和非法输出数。只接受四个整数构成的合法 JSON 坐标，错误状态不自动修复，非法坐标使后续整条轨迹失败。

## 下载评测数据与训练好的适配器

在本教程目录旁新建 `../grid-assets`，将[数据集与推演序列](https://github.com/zoechen281/ling-grid-dynamics/releases/download/v1.0.0/ling-grid-data.zip)、[第 288 步的 LoRA 适配器](https://github.com/zoechen281/ling-grid-dynamics/releases/download/v1.0.0/ling-grid-adapter.zip)和 [SHA256SUMS](https://raw.githubusercontent.com/zoechen281/ling-grid-dynamics/v1.0.0/SHA256SUMS) 的原始文件存到其中。回到本教程目录，在 Linux 上校验并分别解压。任一校验失败就停止。

```bash
(
  cd ../grid-assets &&
  sha256sum -c SHA256SUMS &&
  python -m zipfile -e ling-grid-data.zip data &&
  python -m zipfile -e ling-grid-adapter.zip adapter &&
  (cd data && sha256sum -c SHA256SUMS) &&
  (cd adapter && sha256sum -c SHA256SUMS)
)
```

数据包中有八份 JSONL。适配器仅包含增量权重和配套文件，[固定版本的基模](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)需另行准备。训练和评测都会在内存中用 `world.py` 生成样本。完成前面的 CPU 导出后，逐个比较文件即可确认使用了相同的数据划分。

```bash
(
  for f in ../grid-assets/data/*.jsonl; do
    cmp "$f" "../grid-data/${f##*/}" || exit 1
  done
)
```

## 在具备足够显存的主机上验证

[原模型](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) 需要自定义代码。请审阅本地快照，隔离凭证与网络。脚本加载前分块校验 32 个权重分片及 9 个配置、源码与分词文件的 SHA256。

本例的试跑环境为 Linux、Python 3.12.3、RTX 4090、PyTorch 2.8.0+cu128、Triton 3.4.0、Transformers 4.57.6、PEFT 0.18.1、bitsandbytes 0.49.2、Accelerate 1.12.0、einops 0.8.2、fla-core 和 flash-linear-attention 0.4.2。模型为 KDA 启用了 safe_gate，门控下界为 −5。[FLA 0.4.1](https://github.com/fla-org/flash-linear-attention/blob/v0.4.1/fla/ops/kda/chunk.py) 可接收额外的关键字参数，却没有实现这两个选项。脚本加载权重前检查[门控参数](https://github.com/fla-org/flash-linear-attention/blob/v0.4.2/fla/ops/kda/chunk.py)是否显式存在。

为评测或训练设置离线环境，并将下方路径改为已核验的基模目录。每次运行使用新的输出目录。

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
MODEL=/path/to/verified/Ling-3.0-tiny
```

### 直接评测已发布的权重

仅做评测时，直接使用解压出的适配器目录。同一批次的输入必须等长，不同尺寸的地图分开评测。

```bash
ADAPTER=../grid-assets/adapter
python ling.py eval --model "$MODEL" --reviewed-local-code --batch-size 24 --split dev --output ../base-dev
python ling.py eval --model "$MODEL" --reviewed-local-code --batch-size 24 --split dev --adapter "$ADAPTER" --output ../tuned-dev
```

以下命令显示两个版本在首个验证起点对四个动作的预测。输入中的坐标依次为机器人 x、y 和箱子 x、y。

```bash
head -n 4 ../base-dev/predictions.jsonl ../tuned-dev/predictions.jsonl
```

固定配置后将两条评测命令中的 dev 分别替换为 test 和 large，并更新输出目录。两个版本都用同一量化基座，关闭思考和 KV 缓存，采用贪心解码，最多生成 24 个 token。每个起点一次性预测四个动作，五步推演复用首个动作的预测。此后只把模型自己的合法预测传到下一步。每次保留 predictions.jsonl 和 metrics.json。

### 可选的重新训练

先执行 smoke。它用验证集的首个状态生成四个动作的预测，再用八条训练样本累积一次无预热更新，检查损失和 LoRA B 矩阵的变化。查看 smoke.json 中的加载、推理和训练峰值显存与耗时，再决定是否正式运行。试跑不导出适配器，正式训练从原始模型重新开始。

```bash
python ling.py smoke --model "$MODEL" --reviewed-local-code --output ../grid-smoke
```

正式训练使用 NF4 双量化、BF16 计算、秩 8、alpha 16。学习率先用 9 步预热至 0.0001，再按余弦衰减。仅对回答和结束标记计算损失。1,152 条样本训练两轮，每次更新使用 8 条，共 288 步。正式运行每批 8 条，试跑每批 1 条、累积 8 次。以下命令需要已审阅的本地模型。每次使用新的输出目录。

检查试跑结果后，从原始基模开始训练。微批量可以是 1、2、4 或 8，脚本自动调整梯度累积次数，保持每次更新使用 8 条样本。评测本次训练结果时，将上面的变量改为 `ADAPTER=../grid-run/adapter`，并指定新的输出目录。

```bash
python ling.py train --model "$MODEL" --reviewed-local-code --batch-size 8 --output ../grid-run
```

## 单次试跑观察

在上述 4090 环境，预先编译过部分 KDA 内核后，模型加载用时 21.24 秒，四次生成共 40.52 秒，八条样本的一次更新用时 52.61 秒。三个阶段的 PyTorch 峰值分配依次为 7298、4743、6327 MiB，不含分配器预留的空闲显存。102 个目标层的 LoRA B 矩阵均从零变为非零。试跑关闭预热，正式训练有预热。

基模在首个验证状态上给出了四个合法坐标数组，只答对向上动作。向左时，正确结果是 [2,3,1,3]，模型却返回原状态 [3,3,2,3]。评测需要分别检查格式与状态变化。

## 微调前后能正确预测哪些动作

在同一张 RTX 4090 上，训练器耗时 2,234 秒，PyTorch 峰值分配 8,463 MiB。可训练参数共 2,804,736 个，分布在 102 个注意力投影上。固定使用第 288 步的适配器。下表中单步、事件宏平均为百分比，其余列给出计数。非法数只统计从真实起点出发的四个动作。

| 数据 | 模型 | 四动作全对 | 单步 % | 事件宏平均 % | 推动 | 受阻 | 五步全对 | 终点正确 | 非法 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5×5 dev | NF4 | 0/36 | 31.25 | 30.67 | 0/12 | 7/12 | 0/36 | 0/36 | 31/144 |
| 5×5 dev | QLoRA | 11/36 | 73.61 | 56.16 | 8/12 | 1/12 | 11/36 | 11/36 | 35/144 |
| 5×5 test | NF4 | 0/72 | 27.43 | 27.81 | 1/24 | 13/24 | 2/72 | 4/72 | 79/288 |
| 5×5 test | QLoRA | 21/72 | 74.65 | 61.16 | 18/24 | 5/24 | 17/72 | 17/72 | 66/288 |
| 7×7 large | NF4 | 1/72 | 29.86 | 27.49 | 6/24 | 7/24 | 1/72 | 1/72 | 88/288 |
| 7×7 large | QLoRA | 14/72 | 68.40 | 56.81 | 18/24 | 5/24 | 16/72 | 16/72 | 60/288 |

5×5 测试集的四动作全对率提高 29.17 个百分点，在 24 张地图中有 17 张提高、7 张持平。7×7 地图提高 18.06 个百分点，12 张提高、11 张持平、1 张下降。每张地图有三个相关起点。这些结果来自一次训练，无法衡量重新训练时的波动。微调模型在两个测试集上的四动作全对率仍低于把箱子当成墙的规则对照（48/72），但后者完全不会推箱。

**试着用开头的示例检查失败原因。** 5×5 测试集的第一个起点恰好是上面的例子。第一次向下时，基模输出 [2,1,2,1]，机器人与箱子重叠。微调模型正确返回 [2,1,2,2]。第二次向下时，箱子前方 (2,3) 有墙，应保持原位。微调模型却给出 [2,2,2,3]，把箱子推进墙里，推演随即终止。5×5 测试集中，微调模型在可推动情形多答对 17 次，在受阻情形少答对 8 次。只看总体准确率会漏掉这个退步。

两个测试集的 24 次受阻推箱中，微调模型各错了 19 次，合计 38 次错误全是非法状态。查看[评测汇总](https://github.com/zoechen281/ling-grid-dynamics/blob/v1.0.0/results.json)，将起始预测和后续推演按模型与数据划分分别统计，共有 169 组输入重复出现。其中 22 组即使采用贪心解码也生成了不同文本。评分保留每一次输出及其顺序。原因尚未确定，重新运行时结果可能有差异。

## AI 使用说明

使用 Codex 辅助编写模拟器、训练和评测脚本，整理双语教程并核对发布文件。标签由模拟器按规则生成。把箱子当墙的对照实验显示，常见动作会主导单步总体准确率，因此评测还对事件类型等权计分，并检查同一起点的四个动作是否全部正确。
