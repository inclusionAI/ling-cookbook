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

# Ling-Prefetch · Fine-tuning a shadow router for MoE prefetching in Ling-3.0-tiny

[@willowzj](https://github.com/willowzj) · [Training config](./train.json) · [Weights, data indices and code](https://github.com/willowzj/ling-cookbook/releases/tag/ling-prefetch-v1.0.0)

Layer 16, decode step 5. Expert 72 is already on the GPU. The prefetcher evicts it to make room for expert 68. Moments later the router asks for 72, so we have to copy it back.

I wanted to see how much of that wait we could avoid using hidden states from earlier layers. Including the cost of predictions and mistakes, mean latency fell from **636.45 to 620.01 ms** over 96 requests. Let's start with a case where the predictor got worse.

## 1. Inspect one prediction

Run from the notebook directory with Python 3.10+ and NumPy 1.26 or newer. The first cell downloads a [20 MB archive](https://github.com/willowzj/ling-cookbook/releases/download/ling-prefetch-v1.0.0/ling-prefetch-kit.zip), verifies its digest and reads the data in memory. For offline use, put `ling-prefetch-kit.zip` in the current directory.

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

A page holds the weights for one expert. At layer 11 I start at most two copies, then refine the list at layer 14. The untuned router got six experts right both times. The tuned one got three and five. **The model always uses the original eight experts and their original mixing weights.** Layers and steps are zero-based.

To limit the cost of a bad guess, I keep a second, demand-only cache of IDs. Let D be its cumulative loads, T the actual loads and M the number of pages present only in the demand cache. After each decode routing decision, each bank must satisfy `T + M ≤ 1.5 D`. Evicting a useful page increases M, reserving credit to bring it back. In section 4, replay the same request with 25% extra traffic instead of 50% and check what happens to 72 in slot 7.

## 2. Train six predictors

I took root questions from [OpenAssistant 1](https://huggingface.co/datasets/OpenAssistant/oasst1) and [2](https://huggingface.co/datasets/OpenAssistant/oasst2) and ran [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) greedily for up to 24 decoding steps per question. I used 11,901 steps from 512 questions for training and another 128 questions for model selection.

Each input is a normalized 1,536-dimensional state from five or two layers earlier. The targets are 128 router logits and the eight selected IDs. I align the router weights with the ratio of the two RMSNorm scales, fit the logit residual with reduced-rank ridge regression, then use AdamW to separate selected experts from the 12 highest-scoring negatives.

Each predictor computes `X @ (W_aligned + A @ B) + b`. The next cell loads all six adapters and compares recall of the actual eight experts on the development set. All six fits selected rank 32. This reduces trainable parameters. The merged projection is still dense.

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

## 3. How much time does a better prediction save?

I ran one request at a time on an RTX 2080 Ti (11 GiB). The complete [quantized model](https://huggingface.co/Xylolabs/Ling-3.0-tiny-MLX-4bit/tree/f145e70205256225406a82993f3f0081334fbd46) fits on this card. I limited layers 9, 16 and 22 to 16 expert slots each and kept pages from prefill. Both routers had the same cache policy and transfer cap.

I held out 32 questions each from Spanish and German OpenAssistant and English [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k). For each question I randomized the order of methods and repeated them in reverse. Timing starts at input IDs and covers prefill and up to 64 decode calls, stopping at EOS. Each run was checked against a fully resident reference for tokens, routing and state digests. This cell uses the raw timings, including every slowdown.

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

Questions by the same author can be similar. I resample authors within each corpus, using question IDs for Dolly. Each of 10,000 bootstrap draws preserves the corpus weights and paired runs. There are 89 clusters.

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

|Policy|First token (ms)|Wait across three layers (ms/step)|Request (ms)|
|---|---:|---:|---:|
|On demand|158.88|2.256|660.93|
|Untuned router copy|160.00|1.562|636.45|
|Logistic regression|160.06|1.408|627.76|
|Low-rank update|160.19|1.239|620.01|
|Full-rank residual|160.13|1.216|618.52|

Against the untuned copy, 91 requests got faster and five got slower. Late page loads fell by 26.59% and mean latency by **2.58%** (95% interval 2.34%–2.82%), including the effect of scale alignment. First-token time barely changed. The low-rank update was 1.24% faster than logistic regression and 0.24% slower than the full-rank update. Including prefill, it moved 25.7% more expert data than loading on demand. Multi-user throughput and speed relative to a fully resident model are outside this comparison.

## 4. Run on a GPU

Use one Linux shell. Both replays run on CPU. I used Python 3.12.15 for data preparation, then Python 3.10.18, PyTorch 2.3.1+cu121 and nvcc 11.8 for inference. Adjust `sm_75` for your GPU. With `--verify` the resident reference has to fit in a separate run.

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

The fourth prompt asks “Name three primary colours of light. Answer in three words.” Both paths returned `Red, green, blue`. To train from scratch, continue in the same shell. `fit` collects states and trains in a fresh directory. `quick` runs two questions before `confirm` runs the 96 above.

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

The archive includes the data index (`questions.json`) and the fitting and ranking code (`look/learn.py` and `look/adapt.py`). Both OpenAssistant datasets use Apache-2.0. Dolly is used only for evaluation under CC BY-SA 3.0. Base weights and raw corpora are downloaded separately.
