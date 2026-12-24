---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Ling-Prefetch · 微调路由器副本，提前搬运 Ling-3.0-tiny 的 MoE 专家

[@willowzj](https://github.com/willowzj) · [训练配置](./train.json) · [权重、数据索引与复现代码](https://github.com/willowzj/ling-cookbook/releases/tag/ling-prefetch-v1.0.0)

第 16 层，第 5 个解码步。专家 72 已经在显存里了。为了提前搬入专家 68，预取程序把 72 换了出去。等真正的路由结果出来，又得把 72 搬回来。

我用前几层的隐藏状态来预测稍后需要的专家。把预测和猜错的开销都算上，96 条请求的平均耗时从 **636.45 ms 降到 620.01 ms**。下面先看一次预测失误，再复算整组数据。

## 1. 一次预取失误

在 Notebook 所在目录运行，使用 Python 3.10+ 和 NumPy 1.26 或更高版本。第一个单元会下载约 20 MB 的[复现包](https://github.com/willowzj/ling-cookbook/releases/download/ling-prefetch-v1.0.0/ling-prefetch-kit.zip)，校验后在内存中读取数据。离线时把 `ling-prefetch-kit.zip` 放在当前目录。

```{code-cell} ipython3
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

cfg = json.loads(Path("train.json").read_text())
archive = Path("ling-prefetch-kit.zip")
url = "https://github.com/willowzj/ling-cookbook/releases/download/ling-prefetch-v1.0.0/" + archive.name
if archive.exists():
    data = archive.read_bytes()
else:
    with urlopen(url, timeout=90) as response:
        data = response.read()
expected = "cf3c7e05a52d7d21348872f2c413118604843352cd1401edeea36776e3143ba2"
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError("Unexpected archive. Check the v1.0.0 release.")
kit = ZipFile(BytesIO(data))


def read(name):
    return kit.read("ling-prefetch-kit/" + name)


case = json.loads(read("examples.json"))[0]
truth = case["actual"][5][1]
for method in ("native", "ranked"):
    far, near = case[method]["hints"][5][1]
    print(method, [len(set(ids) & set(truth)) for ids in (far, near)], "of 8")
print("Layer 16:", truth)
```

这里一页存放一个专家的权重。我在第 11 层先预测一次，最多搬入两页，到第 14 层再修正。这个例子里，未微调副本两次都猜中 6 个，微调后只猜中 3 个和 5 个。**真正计算时，始终使用原模型选出的 8 个专家和混合系数。** 层号和步数从 0 开始。

如何限制猜错的代价？我额外维护一份只记录编号的按需加载缓存。设它累计搬了 D 页，实际搬了 T 页，有 M 页只在按需缓存中。解码时，每层每次路由结束后都要满足 `T + M ≤ 1.5 D`。误驱逐有用的页会增加 M，给未来的补搬留出额度。第 4 节将额外预算从 50% 收紧到 25%，重放同一条请求，检查槽位 7 里的 72 是否保住了。

## 2. 训练六个预测器

我取了 [OpenAssistant 1](https://huggingface.co/datasets/OpenAssistant/oasst1) 和 [2](https://huggingface.co/datasets/OpenAssistant/oasst2) 的根问题，用 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 贪心解码，每题最多 24 步。512 题提供 11,901 个训练步，另用 128 题选参数。

每个样本的输入是提前 5 层或 2 层的 1,536 维归一化状态，标签是目标层的 128 个路由打分和实际入选的 8 个编号。我先按两层 RMSNorm 的缩放系数对齐原权重，再用降秩岭回归拟合打分残差，最后用 AdamW 拉开入选专家与得分最高的 12 个落选专家之间的差距。

预测器计算 `X @ (W_aligned + A @ B) + b`。下面读取六份权重，比较开发集上预测名单覆盖真实专家的比例。最终选中的秩都是 32。合并后仍是一次稠密投影，低秩节省的是训练参数。

```{code-cell} ipython3
protocol = json.loads(read("protocol.json"))
assert all(protocol[key] == cfg[key] for key in ("source", "revision", "fit"))
for lead, folder in [(5, "heads"), (2, "near_heads")]:
    for layer in cfg["fit"]["target"]:
        base = f"{folder}/{layer}/"
        init = json.loads(read(base + "report.json"))["selected"]
        tuned = json.loads(read(base + "ranking.json"))["selected"]
        with np.load(BytesIO(read(base + "ranked.npz")), allow_pickle=False) as head:
            a, b = head["a"], head["b"]
            assert a.shape == (1536, init["lora"]["rank"])
            assert b.shape == (a.shape[1], 128)
        print(f"{layer-lead} → {layer}: {init['native']['recall']:.2%} → {tuned['recall']:.2%}")
```

## 3. 预测改进能省下多少时间？

我在一张 RTX 2080 Ti（11 GiB）上跑单请求。卡上能放下完整的[量化模型](https://huggingface.co/Xylolabs/Ling-3.0-tiny-MLX-4bit/tree/f145e70205256225406a82993f3f0081334fbd46)。实验中，第 9、16、22 层各只留 16 个专家槽位，解码时保留预填充留下的页面。两种副本使用同一缓存策略和传输上限。

另取西语、德语 OpenAssistant 和英语 [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) 各 32 题。每题随机排列策略，再反序跑一轮。计时从输入词元开始，包括预填充和最多 64 次解码，遇 EOS 停止。每次都与全驻留实现核对生成词元、路由和状态摘要。以下单元从逐请求计时重算均值，保留全部慢样本。

```{code-cell} ipython3
spec = json.loads(read("confirmation.json"))
rows = [json.loads(line) for line in read("results/confirm.jsonl").splitlines()]
keys = [(r["split"], r["index"]) for r in rows]
assert len(set(keys)) == len(rows) == 96


def paired(row, arm):
    runs = [t for t in row["tests"] if t["arm"] == arm]
    assert len(runs) == 2 and all(t["exact"] for t in runs)
    return np.mean([t["ns"] for t in runs]) / 1e6


before, after = (np.array([paired(r, spec[k]) for r in rows])
                 for k in ("reference", "candidate"))
print(f"{before.mean():.2f} → {after.mean():.2f} ms, {(after < before).sum()}/{len(rows)} faster")
print(f"Reduction: {100 * (1 - after.sum() / before.sum()):.2f}%")
```

同一作者的题可能很相似。我按语料分层，在层内以作者为单位有放回地抽样，Dolly 按题抽样。每次保留两轮配对和原有语料占比，共 89 组、10,000 次重采样。

```{code-cell} ipython3
questions = json.loads(read("questions.json"))
rng = np.random.default_rng(spec["analysis"]["seed"])
totals = np.zeros((spec["analysis"]["draws"], 2))
for source in sorted(spec["schedule"]["splits"]):
    ids = [j for j, (s, _) in enumerate(keys) if s == source]
    pool = questions[source]
    perm = np.random.default_rng(1497).permutation(len(pool))
    groups = [pool[perm[keys[j][1]]][2] for j in ids]
    unique, inv = np.unique(groups, return_inverse=True)
    n = len(unique)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=len(totals))[:, inv]
    weights = weights * (len(ids) / weights.sum(1)[:, None])
    totals += weights @ np.c_[before[ids], after[ids]]
gain = 100 * (1 - totals[:, 1] / totals[:, 0])
print("95% interval (%)", np.quantile(gain, [0.025, 0.975]).round(2))
```

|策略|首词元 (ms)|三层合计等待 (ms/步)|整条请求 (ms)|
|---|---:|---:|---:|
|按需加载|158.88|2.256|660.93|
|未微调的路由器副本|160.00|1.562|636.45|
|逻辑回归|160.06|1.408|627.76|
|低秩微调|160.19|1.239|620.01|
|全秩残差|160.13|1.216|618.52|

相对未微调副本，91 题变快，5 题变慢。补搬页数减少 26.59%，请求平均耗时降低 **2.58%**（95% 区间 2.34%–2.82%），包括缩放对齐带来的影响。首词元几乎没变。相对逻辑回归快 1.24%，比全秩慢 0.24%。与按需加载相比，含预填充的专家传输量多了 25.7%。这里没有测多用户吞吐，也没有证明比全驻留更快。

## 4. 用自己的 GPU 运行

在 Linux 终端按顺序执行。前两次回放只需 CPU。实测使用 Python 3.12.15 准备数据，Python 3.10.18、PyTorch 2.3.1+cu121 和 nvcc 11.8 跑模型。按显卡调整 `sm_75`。`--verify` 需要能单独加载全驻留模型。

```bash
set -eu
D="$(mktemp -d)"
cd "$D"
curl -fL --retry 2 -o kit.zip https://github.com/willowzj/ling-cookbook/releases/download/ling-prefetch-v1.0.0/ling-prefetch-kit.zip
echo 'cf3c7e05a52d7d21348872f2c413118604843352cd1401edeea36776e3143ba2  kit.zip' | sha256sum -c -
unzip -q kit.zip
cd ling-prefetch-kit
python3.12 -B replay.py --case 1 --layer 16 --step 5
python3.12 -B replay.py --case 1 --layer 16 --step 5 --extra 25
python3.12 -m venv "$D/prep"
python3.10 -m venv "$D/cuda"
P="$D/prep/bin/python"
G="$D/cuda/bin/python"
"$P" -m pip install -r prep-requirements.txt
"$G" -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
"$G" -m pip install -r requirements.txt
"$P" -B prepare.py --downloads "$D/downloads" --model-only
M="$D/downloads/ling-mlx"
"$P" -B recipe.py init --work "$D/demo" --model "$M"
"$G" -B recipe.py build --work "$D/demo" --arch sm_75
"$G" -B recipe.py demo --work "$D/demo" --verify
"$P" -B look/chat.py --model "$M" --show "$D/demo/results/example.json"
```

第 4 条输入是 “Name three primary colours of light. Answer in three words.”，两条路径都输出 `Red, green, blue`。想自己训练，在同一终端继续。`fit` 会在新目录采集状态并训练，`quick` 先跑两题，`confirm` 再跑上面的 96 题。

```bash
W="$D/refit"
"$P" -B recipe.py init --training --work "$W" --model "$M"
"$P" -B prepare.py --downloads "$D/downloads" --out "$W/records"
"$G" -B recipe.py build --work "$W" --arch sm_75
"$G" -B recipe.py fit --work "$W"
"$G" -B recipe.py quick --work "$W"
"$G" -B recipe.py confirm --work "$W"
"$P" -B audit.py "$W/results" --primary ranked@both-50 --stem confirm
```

`questions.json` 记录数据索引，`look/learn.py` 和 `look/adapt.py` 实现拟合及排序。两个 OpenAssistant 数据集采用 Apache-2.0，Dolly 仅用于评测，采用 CC BY-SA 3.0。复现包不含底座和原始语料。
