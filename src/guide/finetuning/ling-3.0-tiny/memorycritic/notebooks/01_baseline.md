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

# MemoryCritic 01 · Ling-3.0-tiny 微调前评测

第一次运行保留最后一格的 `RUN_FULL = False`，点击 **Run All**。先查看 10 条原始输出，确认模型和数据能正常工作。完成后把最后一格改成 `True`，只运行那一格，补齐 239 条验证记录。这里不会训练模型或读取测试样本。

- 在 Kaggle 的 **Input** 中添加私有数据集 `memorycritic-sft.zip`，保留 ZIP 或自动解压均可。打开 **Internet**，选择 **T4 ×2**。单模型放到 GPU 0 即可。
- 首次运行需下载约 16 GB 原始权重，加载时量化成 NF4。缓存放在临时目录，会话销毁后可能需要重新下载。请在结束前保存或下载输出。
- 本笔记本会执行 [inclusionAI 官方仓库的指定版本代码](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)。该模型公开可读，无需把访问令牌写进笔记本。参考 [Ling Cookbook 的 T4 示例](https://github.com/inclusionAI/ling-cookbook/blob/main/guide/finetuning/ling-3.0-tiny/agent-tool-safety-qlora/agent-tool-safety-qlora.ipynb)。

+++

## 1　检查验证集和显卡

只匹配 MemoryCritic v1 的验证集。若第一格报找不到文件，请检查右侧 **Input** 是否已挂载数据。先解决这里的报错，避免下载完权重才发现数据不对。

```{code-cell}
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
CACHE = Path("/kaggle/temp/ling-hub")
VAL_SHA = "6d56caaf5a0abf9da4fd4cc12e0e596dd20d76e1294cde068fe3e82e462b301a"

def find_validation(root):
    for path in sorted(root.rglob("validation.jsonl")):
        if path.stat().st_size < 1_000_000:
            yield str(path), path.read_bytes()
    for path in sorted(root.rglob("*.zip")):
        if path.stat().st_size > 10_000_000 or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if Path(item.filename).name == "validation.jsonl" and item.file_size < 1_000_000:
                    yield f"{path} / {item.filename}", archive.read(item)

def load_validation(root):
    for origin, raw in find_validation(root):
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        if hashlib.sha256(text.encode()).hexdigest() != VAL_SHA:
            continue
        data = [json.loads(line)["messages"] for line in text.splitlines()]
        assert len(data) == 239
        assert all([part["role"] for part in row] == ["system", "user", "assistant"] for row in data)
        prompts = [row[:2] for row in data]
        labels = [json.loads(row[2]["content"])["decision"] for row in data]
        assert Counter(labels) == {"ADD": 101, "SKIP": 138}
        print(origin, len(data), dict(Counter(labels)))
        return prompts, labels
    raise FileNotFoundError("未匹配到 MemoryCritic v1 验证集。请在 Input 添加原版 memorycritic-sft.zip。")

prompts, gold = load_validation(INPUT)
print("只向模型传入", [message["role"] for message in prompts[0]])
```

```{code-cell}
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
CACHE.mkdir(parents=True, exist_ok=True)
print("临时目录可用空间 %.1f GiB" % (shutil.disk_usage(CACHE).free / 2**30))
import torch
if not torch.cuda.is_available():
    raise RuntimeError("请在 Kaggle 的 Session options 中选择 GPU T4 ×2 并启动会话。")
for i in range(torch.cuda.device_count()):
    free, total = torch.cuda.mem_get_info(i)
    print(f"GPU {i} · {torch.cuda.get_device_name(i)} · 可用 {free/2**30:.1f} / {total/2**30:.1f} GiB")
DEVICE = 0
torch.cuda.set_device(DEVICE)
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "选用 GPU", DEVICE)
```

## 2　准备运行环境

沿用 Kaggle 自带的 CUDA 版 PyTorch。若此会话已加载过不同版本的 Transformers 或 Hugging Face Hub，请重启内核，然后从头运行。

```{code-cell}
from importlib.metadata import version

packages = [
    "transformers==4.57.6", "accelerate>=1.6,<2", "bitsandbytes==0.49.2",
    "flash-linear-attention==0.4.2", "fla-core==0.4.2", "einops>=0.8,<1",
    "huggingface-hub>=0.34,<1", "torch==" + version("torch").split("+")[0]
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])

import transformers
import huggingface_hub
if (transformers.__version__ != version("transformers")
        or huggingface_hub.__version__ != version("huggingface-hub")):
    raise RuntimeError("当前内核仍在使用旧依赖，请重启内核并从第一格重新执行。")
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from fla.ops.kda import fused_recurrent_kda
from tqdm.auto import tqdm
versions = {name: version(name) for name in (
    "torch", "triton", "transformers", "huggingface-hub", "bitsandbytes",
    "accelerate", "flash-linear-attention", "fla-core"
)}
print(versions)
```

## 3　拉取模型、检查模板并加载权重

先拉取小文件，核对聊天模板和依赖。关闭思考模式并使用贪心解码，便于微调前后对比。下面的下载格在同一会话里可以重试，已完成的分片会复用。

```{code-cell}
MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
source = dict(repo_id=MODEL_ID, revision=REVISION, cache_dir=str(CACHE), max_workers=3)
folder = snapshot_download(**source, allow_patterns=[
    "*.json", "chat_template.jinja", "configuration_bailing_moe_v3.py", "modeling_bailing_moe_v3.py"
])
config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=True)

def encode_prompt(messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )

encoded = [encode_prompt(messages) for messages in prompts]
lengths = sorted(map(len, encoded))
print("输入 token 数，中位数 / 最大值", lengths[len(lengths)//2], max(lengths))
print("模板结尾", repr(tokenizer.decode(encoded[0][-18:])))
print("模型架构", config.architectures, "结束符", tokenizer.convert_ids_to_tokens(config.eos_token_id))
```

```{code-cell}
print("从 Hugging Face 获取原始权重。下载完成后，下一格会在 GPU 0 上量化加载。")
snapshot_download(**source, allow_patterns=["model*.safetensors"])
index = json.loads((Path(folder) / "model.safetensors.index.json").read_text())
shards = {Path(folder) / name for name in index["weight_map"].values()}
assert all(p.is_file() for p in shards), "分片不完整，请重跑本格。"
print(f"权重就绪 · {len(shards)} 个分片 · {sum(p.stat().st_size for p in shards)/1e9:.2f} GB")
```

```{code-cell}
import gc
if "model" in globals():
    del model
gc.collect()
torch.cuda.empty_cache()
quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    folder, config=config, local_files_only=True, trust_remote_code=True,
    use_safetensors=True, quantization_config=quant, device_map={"": DEVICE},
    dtype=torch.float16, attn_implementation="eager", low_cpu_mem_usage=True
).eval()
# T4 上使用模型内置的递归 KDA 推理路径，避开长输入的分块内核。微调训练应使用训练路径。
kda_layers = [m for m in model.modules() if type(m).__name__ == "BailingMoeV3KimiDeltaAttention"]
assert len(kda_layers) == 18
for layer in kda_layers:
    layer.mode = "fused_recurrent"
assert getattr(model, "is_loaded_in_4bit", False)
print(f"模型加载成功 · GPU {DEVICE} · 显存已分配 {torch.cuda.memory_allocated(DEVICE)/2**30:.2f} GiB")
```

## 4　先跑 10 条

首条会编译 GPU 算子，可能较慢。下表的行号对应验证集原文件，包含两组只更换已有记忆的对照。预测只使用前两条消息。第三条消息中的参考标签只参与评分。

输出必须是单个 JSON 对象，且仅含 `decision`，值为 `ADD` 或 `SKIP`。格式错误记为 `INVALID` 并计入总样本数。

```{code-cell}
from time import perf_counter

def parse_decision(text):
    try:
        # 保留键的出现次数，拒绝同一键重复两次的输出。
        obj = json.loads(text, object_pairs_hook=lambda pairs: tuple(pairs))
    except (ValueError, TypeError):
        return "INVALID"
    for label in ("ADD", "SKIP"):
        if obj == (("decision", label),):
            return label
    return "INVALID"

MAX_NEW = 24
@torch.inference_mode()
def predict(ids):
    tokens = torch.tensor([ids], device=f"cuda:{DEVICE}", dtype=torch.long)
    result = model.generate(
        input_ids=tokens, attention_mask=torch.ones_like(tokens),
        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW, use_cache=True,
        eos_token_id=config.eos_token_id, pad_token_id=config.pad_token_id
    )
    new = result[0, tokens.shape[1]:].tolist()
    if new and new[-1] == config.eos_token_id:
        new.pop()
    return tokenizer.decode(new, skip_special_tokens=False).strip()

def run_line(line):
    ids = encoded[line-1]
    start = perf_counter()
    raw = predict(ids)
    return dict(line=line, pred=parse_decision(raw), raw=raw, input_tokens=len(ids),
                seconds=round(perf_counter()-start, 3))
```

```{code-cell}
preview_lines = [1, 2, 3, 4, 5, 6, 9, 113, 59, 66]
preview = {}
for line in preview_lines:
    row = run_line(line)
    preview[line] = row
    print(f"{line:3}  参考 {gold[line-1]:4}  预测 {row['pred']:7}  {row['seconds']:6.2f}s  {row['raw']!r}")
print("预跑完成", dict(Counter(r["pred"] for r in preview.values())))
print("峰值显存 %.2f GiB" % (torch.cuda.max_memory_allocated(DEVICE) / 2**30))
```

## 5　评测完整验证集

确认预跑结果后把最后一格的 `RUN_FULL` 改为 `True`，只重跑该格。预跑中的 10 条会复用。若在同一内核中断，再次执行最后一格可以从已保存的预测继续。更改模型或解码方式后请重新运行第 4 节并指定新的输出目录。

- ADD 作为正类。无法解析的输出也计错。另报只预测 SKIP 时的准确率供参考。
- 30 组翻转对照考察模型是否会随已有证据改变决策，59 组稳定对照考察增加干扰项后能否保持判断。每组须两条均答对才得分。行号来自本地 `audit.jsonl` 和 `pairs.jsonl`，仅用于评分。
- 验证集由 18 个原问题派生，其中 7 个有翻转对照。结果用于开发，不能代替独立的最终测试或 LoCoMo 官方问答成绩。

```{code-cell}
# 固定 v1 验证集的文件摘要已在第 1 节校验。以下行号从 1 开始。
PAIRS = {
    "flip": [
        (59, 66), (97, 214), (9, 113), (35, 164), (32, 57), (148, 217), (23, 212),
        (39, 92), (49, 153), (37, 47), (159, 219), (62, 124), (132, 216), (101, 192),
        (116, 202), (22, 141), (11, 213), (129, 194), (162, 183), (131, 152), (8, 160),
        (78, 121), (165, 224), (65, 107), (24, 209), (72, 79), (7, 102), (12, 43),
        (71, 80), (100, 179)
    ],
    "stable": [
        (25, 208), (2, 118), (20, 144), (28, 187), (1, 16), (60, 154), (172, 238),
        (114, 230), (29, 204), (66, 214), (9, 35), (17, 77), (112, 190), (38, 149),
        (31, 76), (45, 87), (36, 73), (32, 217), (23, 39), (37, 49), (75, 81),
        (151, 185), (52, 140), (62, 159), (192, 216), (141, 202), (11, 194), (50, 70),
        (123, 139), (108, 197), (41, 82), (177, 193), (182, 225), (142, 189), (152, 183),
        (78, 160), (13, 93), (135, 236), (107, 224), (56, 127), (4, 88), (54, 232),
        (24, 79), (7, 43), (150, 156), (58, 115), (18, 220), (21, 120), (84, 99),
        (203, 229), (170, 171), (80, 179), (64, 89), (226, 231), (27, 198), (19, 51),
        (138, 184), (146, 161), (68, 125)
    ]
}

def score(records, labels):
    assert set(records) == set(range(1, len(labels)+1))
    preds = [records[i]["pred"] for i in range(1, len(labels)+1)]
    hits = [p == g for p, g in zip(preds, labels)]
    tp = sum(p == g == "ADD" for p, g in zip(preds, labels))
    n = len(labels)
    metrics = {
        "n": n, "accuracy": sum(hits)/n, "all_skip_accuracy": labels.count("SKIP")/n,
        "precision_add": tp/max(1, preds.count("ADD")), "recall_add": tp/labels.count("ADD"),
        "f1_add": 2*tp/(preds.count("ADD")+labels.count("ADD")),
        "valid_json_decision_rate": 1-preds.count("INVALID")/n,
        "prediction_counts": dict(Counter(preds)),
    }
    for name, pairs in PAIRS.items():
        assert all((labels[a-1] != labels[b-1]) == (name == "flip") for a,b in pairs)
        both = sum(hits[a-1] and hits[b-1] for a,b in pairs)
        metrics[name] = {"both_correct": both, "pairs": len(pairs), "accuracy": both/len(pairs)}
    return metrics

assert score({i: {"pred": g} for i,g in enumerate(gold,1)}, gold)["flip"]["accuracy"] == 1
assert score({i: {"pred": "SKIP"} for i in range(1,240)}, gold)["flip"]["accuracy"] == 0
```

```{code-cell}
def evaluate(out):
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "predictions.jsonl"
    config_path = out / "run.json"
    settings = dict(model=MODEL_ID, revision=REVISION, validation_sha=VAL_SHA,
                    gpu=torch.cuda.get_device_name(DEVICE), versions=versions,
                    quantization="double NF4 / fp16", kda="fused_recurrent",
                    enable_thinking=False, do_sample=False, max_new_tokens=MAX_NEW)
    if results_path.exists() and (not config_path.exists() or json.loads(config_path.read_text()) != settings):
        raise RuntimeError("已存在其他实验的结果，请为本次实验更换目录名。")
    config_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    records = {}
    if results_path.exists():
        for text in results_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(text)
            assert row["line"] not in records and row["pred"] == parse_decision(row["raw"])
            records[row["line"]] = row
    with results_path.open("a", encoding="utf-8") as stream:
        for line in tqdm(range(1, len(gold)+1), desc="验证集"):
            if line in records:
                continue
            row = preview[line] if line in preview else run_line(line)
            records[line] = row
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    metrics = score(records, gold)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("请保留结果包", shutil.make_archive(str(out), "zip", root_dir=out))
```

```{code-cell}
RUN_FULL = False   # 预跑成功后改成 True，单独再执行本格
if RUN_FULL:
    evaluate(OUTPUT / "memorycritic-baseline")
else:
    print("当前只预跑 10 条。完整验证请把本格 RUN_FULL 设为 True 并运行本格。")
```

**完整评测的输出** 可从右侧文件区的 `/kaggle/working/memorycritic-baseline.zip` 下载。保留 `run.json`、`predictions.jsonl` 和 `metrics.json`，分别用于复现实验、逐行分析和微调前后对比。该包不含模型权重。

本实验使用 [LoCoMo](https://github.com/snap-research/locomo) 的派生标注，限非商业用途。原始来源与改编说明见数据包中的 `NOTICE.txt`。
