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

# MemoryCritic · 面向智能体问答的长期记忆筛选模型

**Ling-3.0-tiny · Kaggle 双 T4 · 4-bit QLoRA**　｜　[English](memorycritic.ipynb)　｜　[模型权重](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA)　｜　[数据集](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1)

**MemoryCritic 是智能体的长期记忆筛选组件，位于记忆检索之后、生成回答之前。** 它在已有一组记忆的基础上，判断下一条候选能否补充回答所需的信息。

本教程用 LoCoMo 对话数据微调 Ling-3.0-tiny。在 391 条测试样本上，记忆筛选的 Macro-F1 从 **31.28%** 提升到 **84.57%**。

+++

## 1　为什么检索后还要筛选记忆？

智能体在回答用户问题前，通常会从历史对话中检索相关记忆。向量检索按相似度返回前几条结果，其中可能有用户上次问过的同一个问题，也可能有多段对话反复提到同一件事。把它们全部交给回答模型，既占用上下文，也可能让关键线索淹没在重复信息里。

一条记忆是否值得加入，取决于**当前还缺哪些作答要点**。例如，用户问「那场活动什么时候、在哪里举行？」如果已选记忆只给出了日期，下一条即使重复了日期，只要补上地点就值得保留。等时间和地点都齐了，再遇到只说日期的记忆，就可以跳过。

### MemoryCritic 如何逐条判断

验证集的 239 条候选中，只有 101 条应该加入，原始 [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) 却选了 237 条。为了让模型学会取舍，我们把整组记忆的选择拆成逐条判断。微调时，模型每次接收用户问题、已选记忆和一条候选，学习判断**下一条候选能否补充至少一个回答所需的要点**。

- **ADD**　候选补充了缺失的要点。把它加入本轮已选记忆，再判断下一条。
- **SKIP**　候选与问题无关，或有用信息已被覆盖。保留当前选择，继续看下一条，长期记忆库中的原始记录不变。

筛选结束后，智能体把问题和最终选出的记忆一起交给回答模型。

### 同一条候选，为什么一次加入、一次跳过？

用户问「**Dave 最喜欢哪几类车？**」候选记忆提到，Dave 上周末去了车展，对老爷车和汽车工程很感兴趣。

![同一条车展记忆在两种上下文中分别得到 ADD 和 SKIP](figures/workflow-zh.png)

测试集第 179 行的已选记忆只说 Dave 喜欢改装汽车，候选首次给出了「老爷车」这个车型，所以选 **ADD**。第 227 行已经提到他喜欢老爷车，逛车展虽然是新经历，却没有补充其他车型，所以选 **SKIP**。

两次的问题和候选完全相同，单看它们的向量相似度会得到同一个分数。**换了已选记忆，同一条候选对回答的作用就变了。**

+++

## 2　准备运行环境

- **离线复算**　从教程所在目录打开 Notebook，保留 `RUN_GPU = False`，运行全部单元。只需要 Python 标准库和随附的 `results/`。
- **试跑样例**　把本教程导入新的 Kaggle GPU 会话，打开 Internet。在第 4 节把 `RUN_GPU` 改为 `True`，依次运行该节代码。样例只用 GPU 0。
- **复现训练和评测**　选择 Kaggle T4 ×2。第 4 节的三个独立 Notebook 各用一个新会话，保留预装的 CUDA 版 PyTorch，其余依赖由 Notebook 安装。

本次实验使用 PyTorch 2.11.0+cu130、Triton 3.6.0、Transformers 4.57.6、PEFT 0.18.1、BitsAndBytes 0.49.2、Accelerate 1.15.0 和 FLA 0.4.2。

+++

## 3　把 LoCoMo 转为训练样本

从 [LoCoMo](https://github.com/snap-research/locomo) 的 6 段对话中选取 140 个问题。用 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 按余弦相似度从同一段对话的摘要中召回前 10 条。检索时不使用答案，未标注的候选也不会自动记为负例。

每条样本包含 `query`、`selected_memories`（0～2 条）和 `candidate_memory`（1 条）。每条记忆都带有时间和文本。根据[作答要点](critic/facts.tsv)生成监督标签，推理时只提供自然语言问题和记忆。

| 候选对回答的贡献 | 目标输出 |
| --- | --- |
| 至少补充一个尚未覆盖的要点，即使其他内容重复 | `{"decision":"ADD"}` |
| 无关，或所有有用信息都已覆盖 | `{"decision":"SKIP"}` |

按完整对话划分数据，同一问题的所有变体留在同一分区。

| 分区 | 对话编号 | 问题 | ADD | SKIP | 判断数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练 | 26、30、41 | 87 | 441 | 541 | 982 |
| 验证 | 44 | 18 | 101 | 138 | 239 |
| 测试 | 48、50 | 35 | 160 | 231 | 391 |

共 **1,612 条**判断。只有训练集包含受控改写，验证和测试使用原始摘要。标注有 AI 辅助，未经过独立人工复标。详见[数据构建说明](DATASET.md)。

+++

## 4　训练、推理与评测

### 在 Kaggle 上复现实验

下载[训练包](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1/resolve/c0b5c6a6a7e0a580b91d8cbf019e7a6ae4145fb6/memorycritic-sft.zip)和[评测包](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/memorycritic-eval-v1.zip)，分别作为私有 Dataset 添加到对应 Notebook 的 Input。只想复测公开权重，可以直接运行 03。

| 步骤 | 挂载与操作 | 输出 |
| --- | --- | --- |
| [01 检查原始模型](notebooks/01_baseline.ipynb) | 挂载训练包。先看 10 条预览，再把末格 `RUN_FULL` 改为 `True` | 239 条验证预测 |
| [02 双卡微调](notebooks/02_qlora_ddp.ipynb) | 挂载训练包。设置 `PER_GPU = 8`、`RUN_FULL = True`，运行全部单元 | `memorycritic-ddp-qlora.zip` 和续训断点 |
| [03 独立评测](notebooks/03_evaluation.ipynb) | 只挂载评测包，运行全部单元，同时评测原始 Ling 和包内适配器 | `memorycritic-evaluation.zip` |

为节省 T4 显存，训练采用 QLoRA。底座以 4-bit NF4 量化并冻结，只更新注意力层 q、k、v、o 投影上的 **2,064,384** 个 LoRA 参数。损失只计算助手输出的决策 JSON 和结束符。

计算精度为 FP16，LoRA 秩为 8，alpha 为 16，dropout 为 0.05。两卡同步梯度，每次通常处理 16 条。AdamW 峰值学习率为 0.0002，预热 10 步后余弦衰减。每轮更新 62 次，训练 3 轮。详细设置见[训练配置](config/train.json)。

03 默认使用已发布的第 3 轮适配器。首次下载底座约需 16 GB 磁盘空间。

<details>
<summary>如何评测自己训练的适配器</summary>

1. 从 02 的 `/kaggle/working/` 下载 `memorycritic-ddp-qlora.zip`，放入本地教程目录的 `output/`。另存 `memorycritic-ddp-resume.pt` 供续训。
2. 按[数据说明](DATASET.md)重建检索缓存和审计记录，备份并移走旧评测包，在教程目录运行 [`python build_evaluation.py`](build_evaluation.py)。脚本按本次第 3 轮最佳的配置校验。若选中其他轮次，保留实际选模结果，并同步调整打包脚本和 03 的校验。
3. 确认数据划分和模型配置后，在本地计算新包内清单的 SHA-256。

```python
import hashlib
import zipfile

with zipfile.ZipFile("output/memorycritic-eval-v1.zip") as z:
    print(hashlib.sha256(z.read("memorycritic-eval.json")).hexdigest())
```

4. 将结果填入 03 首节的 `MANIFEST_SHA`，只挂载新包。运行结束后下载 `/kaggle/working/memorycritic-evaluation.zip`。复测公开权重时保留原校验值。

</details>

<details>
<summary>双卡训练和评测中断后如何恢复</summary>

- **02 显示 Writing**　脚本已写入，继续执行到第 7 节才会启动双卡训练。显存不足时换一个 `RUN_NAME`，将 `PER_GPU` 设为 4，脚本会累积两步。
- **02 训练中断**　确认旧进程已退出，同一会话重跑第 7 节。新会话需挂载自己的断点，在首格设置 `RESUME_FROM` 后从头执行。
- **03 推理中断**　备份 `memorycritic-progress-*/` 下的 JSON 和日志。进度仍在更新时避免重复启动。GPU 0、1 分别完成 392 和 390 条记录且变量仍在时，从第 7 节的合并校验格继续。内核重启后，若原进度目录仍在 working 且配置未变，从头运行可复用预测。

</details>

### 用公开适配器试跑 Dave 的两条样本

在本教程的首个代码单元打开 `RUN_GPU`。程序自动下载并校验评测包，只读取适配器和测试输入。加载底座会执行 `trust_remote_code=True`，请先查看[固定版本的模型代码](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)。

<details>
<summary>复现漏选案例或单独下载权重</summary>

将下方 `SAMPLE_LINES` 改为 `(179, 227, 134)`，即可同时试跑[实验记录](RESULTS.md)中的 Calvin 案例。单独加载适配器时，请把[权重](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/adapter_model.safetensors)与[配置](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/adapter_config.json)放在同一目录。权重 SHA-256 为 `a0ec2e8010321d6fcec756299e16ae383e0740a1a8a4b8a1bca36ab52b8bc745`。

</details>

```{code-cell} ipython3
RUN_GPU = False
from pathlib import Path
import csv, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
from importlib.metadata import version
from urllib.request import urlopen
```

```{code-cell} ipython3
EVAL_URL = "https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/memorycritic-eval-v1.zip"
EVAL_SHA = "b9c3a107c1b247ee037dd04450b63f94bc80760555ea89800ebcd2b9f21ec32e"
BASE_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
SAMPLE_LINES = (179, 227)

def load_bundle(blob, adapter_dir):
    if hashlib.sha256(blob).hexdigest() != EVAL_SHA:
        raise ValueError("Expected the published v1 evaluation bundle")
    with zipfile.ZipFile(io.BytesIO(blob)) as bundle:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (adapter_dir / name).write_bytes(bundle.read("adapter/" + name))
        inputs = [json.loads(line) for line in bundle.read("test-inputs.jsonl").splitlines()]
    messages = {r["line"]: r["messages"] for r in inputs if r["line"] in SAMPLE_LINES}
    assert set(messages) == set(SAMPLE_LINES)
    assert all([m["role"] for m in chat] == ["system", "user"] for chat in messages.values())
    first, second = (json.loads(messages[i][1]["content"]) for i in (179, 227))
    assert first["query"] == second["query"]
    assert first["candidate_memory"] == second["candidate_memory"]
    assert first["selected_memories"] != second["selected_memories"]
    return messages

if RUN_GPU:
    adapter_dir = Path(tempfile.mkdtemp(prefix="memorycritic-adapter-"))
    with urlopen(EVAL_URL, timeout=120) as stream:
        examples = load_bundle(stream.read(), adapter_dir)
    print(json.loads(examples[179][1]["content"]))
```

```{code-cell} ipython3
if RUN_GPU:
    deps = [
        "transformers==4.57.6", "peft==0.18.1", "accelerate==1.15.0",
        "bitsandbytes==0.49.2", "huggingface-hub==0.36.2", "einops>=0.8,<1",
        "flash-linear-attention==0.4.2", "fla-core==0.4.2",
        "torch==" + version("torch").split("+")[0],
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *deps])
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    from fla.ops.kda import fused_recurrent_kda

    assert torch.cuda.is_available(), "Select a GPU runtime"
    torch.cuda.set_device(0)
    folder = snapshot_download(BASE_ID, revision=REVISION, max_workers=3,
        allow_patterns=["*.json", "chat_template.jinja", "model*.safetensors",
                        "configuration_bailing_moe_v3.py", "modeling_bailing_moe_v3.py"])
    cfg = AutoConfig.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        folder, config=cfg, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        quantization_config=quant, dtype=torch.float16, device_map={"": 0},
        attn_implementation="eager", low_cpu_mem_usage=True).eval()
    layers = [m for m in base.modules() if type(m).__name__ == "BailingMoeV3KimiDeltaAttention"]
    assert len(layers) == 18 and base.is_loaded_in_4bit
    for layer in layers:
        layer.mode = "fused_recurrent"
    model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True,
                                      is_trainable=False).eval()
    assert model.get_model_status().enabled is True
```

```{code-cell} ipython3
def parse_decision(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=tuple)
    except (ValueError, TypeError):
        return "INVALID"
    for label in ("ADD", "SKIP"):
        if obj == (("decision", label),):
            return label
    return "INVALID"

assert parse_decision('{"decision":"ADD","decision":"SKIP"}') == "INVALID"
assert parse_decision('{"decision":"SKIP"}') == "SKIP"

def predict(chat):
    ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            do_sample=False, num_beams=1, use_cache=True, max_new_tokens=24,
            eos_token_id=cfg.eos_token_id, pad_token_id=cfg.pad_token_id)
    tail = output[0, ids.shape[1]:].tolist()
    if tail and tail[-1] == cfg.eos_token_id:
        tail.pop()
    raw = tok.decode(tail, skip_special_tokens=False).strip()
    return raw, parse_decision(raw)

if RUN_GPU:
    for line in SAMPLE_LINES:
        raw, decision = predict(examples[line])
        print(line, raw, decision)
```

本次实测第 179 行输出 `{"decision":"ADD"}`，第 227 行输出 `{"decision":"SKIP"}`。问题和候选保持不变，只有已选记忆不同。

**可选 · 换成自己的记忆**　完成上面的 GPU 推理后，将下一格的 `RUN_CUSTOM` 设为 `True`，即可替换问题和记忆。示例沿用原系统指令。已知 Mina 加入棋社，候选补充了徒步社，按标注规则应选 `ADD`。这是自拟示例，未计入测试成绩。

```{code-cell} ipython3
RUN_CUSTOM = False

def judge(query, selected_memories, candidate_memory):
    payload = {"query": query, "selected_memories": selected_memories,
               "candidate_memory": candidate_memory}
    user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    chat = [examples[179][0], {"role": "user", "content": user}]
    raw, decision = predict(chat)
    if decision == "INVALID":
        raise ValueError(f"Unexpected model output: {raw!r}")
    return {"decision": decision}

if RUN_CUSTOM:
    if not RUN_GPU:
        raise RuntimeError("Enable RUN_GPU and run the preceding cells in section 4 first.")
    selected = [{"time": "2026-04-12", "text": "Mina joined the chess club."}]
    candidate = {"time": "2026-04-15", "text": "Mina joined the chess and hiking clubs."}
    answer = judge("Which clubs did Mina join?", selected, candidate)
    if answer["decision"] == "ADD":
        selected.append(candidate)
    print(answer)
```

## 5　微调后，筛选效果提升了多少？

**先用验证集选模型。** 三轮训练共 186 步，平均损失从 0.11884 降到 0.02456。第 3 轮验证集 Macro-F1 最高，达到 **85.94%**，因此用这一轮做测试。

![训练损失与三轮验证集 Macro-F1](figures/training-zh.png)

**再用同一批 391 条测试样本比较五种方法。** 向量相似度和 MiniLM 重排器在验证集上选阈值。准确率统计判对的比例，Macro-F1 则给 ADD 和 SKIP 两类的 F1 相同权重。

![微调比原始 Ling 多判对 170 条，准确率提升 43.48 个百分点，Macro-F1 提升 53.28 个百分点](figures/benchmark-zh.png)

- **微调效果**　应该跳过却被选入的记忆从 226 条降到 18 条，应该选入却被漏掉的记忆从 1 条增至 39 条。模型更擅长排除干扰，也会错过一些有用证据。
- **已选记忆的作用**　本次微调的核心特点是将记忆集合选择转化为逐步决策任务，让模型在已有一组记忆的基础上，评估下一条候选记忆能否为回答当前问题提供新的有效信息。为验证这一能力，我们固定同一份适配器和测试标签，隐藏已选记忆时 Macro-F1 为 80.92%，恢复后达到 **84.57%**，提高 **3.65 个百分点**。这一结果表明，**已选记忆能够帮助模型更准确地判断候选记忆的有效性**。

测试集仅覆盖两段对话的 35 个问题，衡量的是单条记忆的筛选效果，尚未验证最终问答质量。

下面从[逐条预测](results/predictions.csv)离线复算图中的五组分数。

```{code-cell} ipython3
paths = [Path("results"), Path("guide/finetuning/ling-3.0-tiny/memorycritic/results")]
results = next((p for p in paths if (p / "predictions.csv").is_file()), None)
if results:
    with (results / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 391 and {int(r["line"]) for r in rows} == set(range(1, 392))
    print(f"{'Method':18} {'Correct':>8} {'Accuracy':>10} {'Macro-F1':>10}")
    for key in ("cosine", "reranker", "base", "without_memory", "critic"):
        hits = sum(r[key] == r["decision"] for r in rows)
        f1 = []
        for tag in ("ADD", "SKIP"):
            tp = sum(r[key] == r["decision"] == tag for r in rows)
            total = sum((r[key] == tag) + (r["decision"] == tag) for r in rows)
            f1.append(2 * tp / total)
        print(f"{key:18} {hits:8} {hits/len(rows):10.2%} {sum(f1)/2:10.2%}")
else:
    print("Offline scores skipped. Open this notebook next to results/predictions.csv.")
```

[详细实验结果](RESULTS.md) · [完整复算脚本](audit_results.py) · [AI 使用说明](AI_USAGE.md)

本项目由 [@huoyiit](https://github.com/huoyiit) 贡献。数据基于 [Maharana 等人的 LoCoMo](https://aclanthology.org/2024.acl-long.747/) 改编，遵循 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 的署名与非商业条件。请保留[数据来源与改动声明](critic/NOTICE.txt)，并查阅 [Ling-3.0-tiny 基座说明](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)。
