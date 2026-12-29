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

# 把论文里的数字连对 · 单卡微调 Ling-3.0-tiny

给学过 Python、第一次做微调的读者。在一台 16 GB 显卡上，我们用公开的英文材料论文训练了一个 LoRA 适配器。下面七步可以先在 **CPU** 上核对输入、训练目标、模型选择和测试结论。代码只读取随项目提供的公开统计和自造示例。运行所有单元不会下载权重、训练模型或对外发送内容。

1. 给一句话的四条候选关系打标签。
2. 用原模型与微调后的真实分数，理解一题的损失。
3. 做一次简化的梯度更新，再算真实 LoRA 参数量。
4. 读懂训练曲线和选择规则。
5. 重算严格 F1，找出整体和子任务的差别。
6. 检查困难负例、领域迁移和证据的含义。
7. 在配套脚本里重跑模型。

## 1　给 18 mm 找到正确的指标

从项目目录或仓库根目录启动。只需要 Python 3.11 及以上和可用的 Jupyter 内核。先找到配套文件，核对输入并打印候选。这里已经知道哪些字词是指标和数值，模型负责判定连线。

```{code-cell}
import json
import math
from pathlib import Path

relative = Path("guide/finetuning/ling-3.0-tiny/mulms-measurement-linking")
candidates = [Path.cwd(), *(d / relative for d in [Path.cwd(), *Path.cwd().parents])]
root = next((d for d in candidates if (d / "results/test_tuned.json").is_file()), None)
if not root:
    raise FileNotFoundError("请先解压完整 Recipe，从 guide 下的项目目录运行。")

def result(name):
    return json.loads((root / "results" / (name + ".json")).read_text("utf8"))

def example(method):
    path = root / "results" / (method + "_examples.jsonl")
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    return next(row for row in rows if row["doc"] == "demo-b")

base, tuned = example("base"), example("tuned")
assert base["entities"] == tuned["entities"] and base["text"] == tuned["text"]

def phrase(k):
    a, b, _ = base["entities"][k]
    return base["text"][a:b]

edges = [d["edge"] for d in base["decisions"]]
assert edges == [d["edge"] for d in tuned["decisions"]]
print(base["text"])
for n, (i, label, j) in enumerate(edges, 1):
    print(n, phrase(i), "→", phrase(j))
```

**练习**　把“长和宽分别是 18 mm 和 4 mm”转成四个 A 或 B。A 表示连，B 表示不连。先用距离最近的规则得到 BBAA，然后把下一格的四个字母换成你的判断。观察错连和漏连会如何变化。

```{code-cell}
guess = "BBAA"
expected = "ABBA"  # respectively 表明按提及次序对应
assert len(guess) == 4 and set(guess) <= {"A", "B"}

def compare(a, y):
    tp = sum(p == g == "A" for p, g in zip(a, y, strict=True))
    fp, fn = a.count("A") - tp, y.count("A") - tp
    return tp, fp, fn, 2 * tp / (2 * tp + fp + fn)

def answers(row):
    return "".join("A" if d["a_minus_b"] > 0 else "B" for d in row["decisions"])

for name, reply in [("练习", guess), ("原模型", answers(base)), ("微调后", answers(tuned))]:
    tp, fp, fn, f1 = compare(reply, expected)
    print(f"{name} {reply}　命中 {tp}　错连 {fp}　漏连 {fn}　F1 {f1:.1%}")
```

第三题“宽 → 18 mm”两端很近，单位也合理，却配错了对象。它是困难负例。要检查同名指标的两次出现，必须保留字符位置。读数可回查只说明该词确实在文中。

## 2　从两个原始分数到一次损失

问题一次只标记两个端点，使用官方聊天模板并关闭思考模式。读出下一词元 A 和 B 的分数，只比较这两个选项。A 减 B 大于零才连。下面用实际分差计算未加权交叉熵。选择某个下标，看哪个答案在微调后更占优势。

```{code-cell}
question = 3
idx = question - 1
assert 0 <= idx < 4
i, _, j = edges[idx]
print(phrase(i), "→", phrase(j), "应答", expected[idx])
for k in (i, j):
    a, b, kind = base["entities"][k]
    print(kind, f"[{a}, {b})", base["text"][a:b])

def ce(delta, answer):
    z = -delta if answer == "A" else delta
    return max(0.0, z) + math.log1p(math.exp(-abs(z)))

for name, row in [("原模型", base), ("微调后", tuned)]:
    diff = row["decisions"][idx]["a_minus_b"]
    print(f"{name}　分差 {diff:+.3f}　损失 {ce(diff, expected[idx]):.3f}")
```

损失低表示分数更偏向这道练习的预期答案。不能把模型偏好直接解释成事实正确率。实际训练只用 MuLMS 的公开标注，同句同类候选还按数量的平方根倒数加权，以减弱长句的影响。练习例句没有参与训练。

## 3　为什么一次更新会改变判断

先把模型简化成一个固定分差和一个可调的偏移量。下例的分数是**演算用假设值**。目标为 B，却从偏向 A 开始。对这个可调量，交叉熵的导数等于两选项中 A 的概率减去目标是否为 A。沿反方向迈一步，观察损失。

```{code-cell}
fixed, change, lr = 0.25, 0.0, 0.6
answer = "B"
for step in range(4):
    delta = fixed + change
    prob_a = 1 / (1 + math.exp(-delta))
    print(f"第 {step} 步　分差 {delta:+.3f}　损失 {ce(delta, answer):.3f}")
    change -= lr * (prob_a - int(answer == "A"))
```

真实百灵冻结四位量化基座，在最后一层的六个注意力投影各加一对小矩阵。训练用反向传播求每个小矩阵的梯度并用 AdamW 更新。对于输入维度 m、输出维度 n 的投影，秩为 r 的两个矩阵有 r × (m + n) 个参数。改动保存在单独的适配器里，推理还需要基座。

```{code-cell}
dims = [(1536, 256), (256, 3072), (1536, 576), (512, 4096), (1536, 16), (2048, 1536)]
history = result("history")["tuned"]
rank = history["config"]["rank"]
params = sum(rank * (m + n) for m, n in dims)
assert params == history["trainable"] == 135808
print(f"可训练参数 {params:,}，每批 {history['config']['batch']} 个判断")
```

前 23 层对同一输入不变，可以先缓存送往最后一层的表示。最后只需要一个位置的查询向量，仍然保留对全部前文的访问。对应实现见 `attention.py` 和 `train.py`。保存后用完整模型重新推理，检查加速带来的误差。

### 3.1　换成真实的训练题

同一句里两次出现 Ir loading，第二处有对应的数值 100，问题是应否将二者连上。正确答案是 A。这里从公开训练集取了一道实际题，只给它单独训练了一份临时 LoRA。固定初始基座、关闭 dropout、学习率 0.00045，观察损失、判断和一个可训练参数。临时适配器随后被丢弃。完整输入可以通过 `trace_step.py` 在本机从原始语料构造。

```{code-cell}
trace = result("gradient_trace")
before = trace["isolated"][0]["before"]
print(f"初始  A {before['probabilities'][0]:.2%}　答 {before['prediction']}　损失 {before['loss']:.4f}")
for row in trace["isolated"]:
    v, w = row["after"], row["param"]
    print(f"更新 {row['step']} 次  A {v['probabilities'][0]:.2%}　答 {v['prediction']}　损失 {v['loss']:.4f}")
    print(f"坐标 {w['index']}　梯度 {w['single_contribution']:+.6f}　参数 {w['before']:+.7f} → {w['after']:+.7f}")
```

第一次更新后仍答错，正确选项的概率已有提高。第二次才答对。上面追踪的是梯度较大的一个参数，其他参数也在更新。回到正式训练，第一轮第 265 批才见到这道题。此时模型对其他题已经做过 264 次更新，不能直接拿原模型的概率解释这一步。

```{code-cell}
replay = trace["replay"]
first = replay["records"][0]
assert first["step"] == 265 and first["row_in_batch"] == 24
p = first["parameter"]
print("单题对一个参数的梯度贡献", round(p["single_contribution"], 6))
print("合并整批后", round(p["batch_gradient_before_clipping"], 6))
print("参数值", round(p["before"], 7), "→", round(p["after"], 7))
print("同题关闭 dropout 复问", *(format(first[key]["probabilities"][0], ".2%")
      for key in ("eval_before", "eval_after")))
print("重放步骤数", replay["logged_steps_checked"], "最大权重差", replay["checkpoint_max_delta"])
```

这题的单独梯度贡献为正，合并其余题后却为负。整批更新后它选 A 的概率略降。训练优化一批题的平均损失，不能保证单道题每次都进步。这里逐步核对了重放的损失、梯度范数、学习率和所选模型的全部可训练参数。

## 4　选哪一轮，为什么

训练、验证、测试分别来自互不重叠的 36、7、7 篇论文。验证中有一条句子也在训练中出现，用剩余 290 句选轮次，完整 291 句的分数另报。先选去重验证微 F1 最高的轮次，平局取早。两种输入也按同一指标选，平局取 plain。下方只看验证，先锁定模型。

```{code-cell}
modes = result("validation_modes")
for mode, info in modes["runs"].items():
    score = info["metrics"]["tuned"]["dev_micro"]["f1"]
    print(f"{mode}　去重验证微 F1 {score:.2%}")
for row in history["history"]:
    print(f"完成第 {row['epoch']} 轮　验证微 F1 {row['f1']:.2%}　数值 F1 {row['pv_f1']:.2%}")
best = max(history["history"], key=lambda row: row["f1"])
lock = result("frozen")["tuned"]
assert best == lock["selection"]
assert modes["runs"][modes["selected"]]["locked_adapter"] == lock["adapter_sha"]
print("选择", modes["selected"], "第", best["epoch"], "轮")
```

## 5　重算测试结果

命中一条需要句子、关系名、方向、两端的实体出现位置都对。先把七篇文档的命中、错连、漏连相加，再算微 F1。用相同的输入对比量化基座和微调模型，也看单独调阈值与轻量级逻辑回归。

```{code-cell}
def strict(tag):
    m = result("test_" + tag)["metrics"]
    a = m["all"]
    f1 = 2 * a["tp"] / (2 * a["tp"] + a["fp"] + a["fn"])
    assert math.isclose(f1, a["f1"], abs_tol=1e-7)
    return f1, m["propertyValue"]["f1"], m["conditionProperty"]["f1"]

for name in ["base", "calibrated", "logit", "tuned"]:
    micro, pv, cond = strict(name)
    print(f"{name:12s}　整体 {micro:.2%}　数值 {pv:.2%}　条件 {cond:.2%}")
delta = strict("tuned")[0] - strict("base")[0]
print(f"相同输入下微调的整体变化 {delta * 100:+.2f} 个百分点")
```

**思考题**　如果业务只关心数字归属，选整体微 F1 最高的模型一定合适吗？回看数值列，再看下一节的错连率。各个子任务对误报和漏报的容忍度可能不同。

## 6　难题有用吗，换个领域还行吗

同值竞争对指某个数值已经有标注的指标，当前指标却未被标为它的归属。分三组训练，分别保留全部判断、在未标数值对里随机删 2,417 个、精确删光 2,417 个竞争对。比较后两组时训练判断数相同。三个种子得到的均值与样本标准差如下。

```{code-cell}
rep = result("test_seeds")["summary"]
for tag in ["tuned", "random_drop", "no_competitors"]:
    v = rep[tag]["competitive_fp"]
    print(f"{tag:16s} 竞争错连 {v['mean']:.2%} ± {v['sd']:.2%}　数值 F1 {rep[tag]['pv_f1']['mean']:.2%}")
print("未排除同领域、逐折排除同领域监督时的整体 F1")
for full, held in [("tuned", "lodo"), ("logit", "lodo_logit")]:
    print(f"{full:8s} {strict(full)[0]:.2%} → {strict(held)[0]:.2%}")
```

每个主题只有一篇测试论文。删掉某一主题的训练和选权样本也减少了监督量。结果是迁移诊断，不宜外推到所有材料论文。三次随机重复也没有增加测试论文数。下一格检查原文出处、误报和缓存差异是否能同时存在。

```{code-cell}
audit = result("test_audit")
evidence = audit["methods"]["tuned"]["provenance"]
errors = result("test_tuned")["metrics"]["all"]["fp"]
assert evidence["verified_accepted_endpoints"] == 2 * evidence["accepted"]
direct = result("test_direct")
assert direct["adapter_sha"] == lock["adapter_sha"]
print("被接受且可定位的边", evidence["accepted"], "其中误报", errors)
print("完整前向与缓存评测的不一致数", direct["tuned"]["cache_disagreements"])
print("完整前向微 F1", format(direct["tuned"]["metrics"]["all"]["f1"], ".2%"))
```

## 7　怎样从重放走到自己训练

前面是对已保存结果的重放。实际操作在项目目录的终端进行。环境、依赖、版本和硬件限制见成品目录中的 `README.md`，`METHODS.md` 给出候选、计分、量化、缓存和重载细节。原始数据源为 [MuLMS](https://huggingface.co/datasets/timo-pierre-schrader/MuLMS)，底座来自 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)。

- 先运行 `python -X utf8 lesson.py --guess ABBA`。想改自造句可编辑 `examples.jsonl` 的副本，在已有模型的环境用 `infer.py --input` 指向副本。不要修改配套的实测结果。
- 从头训练时，先完成 README 第 1、2 节，再依次运行 `bash run.sh extract` 和 `bash run.sh fit`。观察 `runs/smoke/report.json`、`runs/tuned/report.json` 和 `runs/frozen.json`。小样本损失下降只说明训练代码可以更新参数。
- 按 README 的顺序先完成需要的额外训练，再运行测试和完整模型复评。若已有相同版本的基座、适配器和转换数据，`bash run.sh evaluate` 可直接重测。
- 如果要挑战更真实的应用，可以在开发集加入实体检测，独立测量漏掉指标、数值边界改变各自的影响。当前分数限于给定实体和句内关系。
