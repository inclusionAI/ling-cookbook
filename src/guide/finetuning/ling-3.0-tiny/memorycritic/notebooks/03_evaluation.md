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

# MemoryCritic 03 · 独立测试与记忆消融

**运行方式**　在新 Kaggle Notebook 里挂载私有数据包 `memorycritic-eval-v1.zip`，打开 Internet，选择 T4 ×2，然后点击 **Run All**。不必挂载原始训练集、断点或基线结果。评测时冻结第 3 轮适配器。数据包由项目中的 `build_evaluation.py` 生成。

| 方法 | 输入与规则 |
|---|---|
| 向量相似度 | 复用原始 Top-10 检索时的 MiniLM 余弦分数 |
| Cross-Encoder | 用 MS MARCO MiniLM 对问题与候选文本打分 |
| 原始 Ling | 完整提示词，未加载适配器 |
| 微调 Ling · 无已选记忆 | 仅将 selected_memories 置为空列表，保留原标签 |
| 微调 Ling · 完整输入 | 加载与上一项相同的 LoRA，使用完整提示词 |

验证集 239 条只用于两个分数基线的阈值选择。测试集来自 conv-48 与 conv-50，共 391 条，待所有预测结束后再读取独立评分文件。这里衡量已召回候选的 ADD / SKIP 决策，不能直接代表端到端问答或检索召回率。

下载的 [Ling 指定版本](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) 包含自定义模型代码。另使用 [MiniLM Cross-Encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) 和 [原检索器](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)。数据由 LoCoMo 改编，限非商业用途，见包内 NOTICE.txt。

+++

## 1　定位数据包，核对适配器

可保留原 ZIP，也可由 Kaggle 自动解压。这里只读取白名单文件。测试评分文件在最后一节才参与计分。

```{code-cell}
import os, sys, math, csv, io, time, hashlib, json, subprocess, zipfile, shutil
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from importlib.metadata import version

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/temp/memorycritic-eval")
CACHE = Path("/kaggle/temp/ling-hub")
NAME = "memorycritic-eval.json"
MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
ADAPTER = ("adapter/adapter_config.json", "adapter/adapter_model.safetensors")
FILES = (*ADAPTER, "NOTICE.txt", "validation-inputs.jsonl", "test-inputs.jsonl",
         "validation-labels.json", "cosine.json", "test-scoring.json")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def bundles(root):
    for path in sorted(root.rglob(NAME)):
        yield path, None
    for path in sorted(root.rglob("*.zip")):
        if path.stat().st_size > 40_000_000 or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as z:
            for f in z.namelist():
                if PurePosixPath(f).name == NAME:
                    yield path, PurePosixPath(f).parent

def read_item(bundle, name):
    path, base = bundle
    if base is None:
        return (path.parent / name).read_bytes()
    with zipfile.ZipFile(path) as z:
        return z.read(str(base / name))

MANIFEST_SHA = "1ffbc15ddea6f97054ce03589a666706378b2c66b9d4fda7ec191c604d71f411"
bundle = next((b for b in bundles(INPUT) if sha(read_item(b, NAME)) == MANIFEST_SHA), None)
if bundle is None:
    raise FileNotFoundError("找不到指定版本的 memorycritic-eval-v1.zip，请挂载配套评测包，勿单独上传训练数据。")
raw_manifest = read_item(bundle, NAME)
manifest = json.loads(raw_manifest)
run = manifest["run"]
assert manifest["schema"] == "memorycritic-eval/1" and set(manifest["sha256"]) == set(FILES)
assert manifest["test_sha"] == "28d43c5844a64d725d8c8be80b7a9a80fdd144ddc537623cd2dd3f595575d64a"
assert (run["model"], run["revision"], run["best_epoch"]) == (MODEL_ID, REVISION, 3)
assert (run["max_new_tokens"], run["enable_thinking"], run["do_sample"]) == (24, False, False)
def verified(name):
    data = read_item(bundle, name)
    if sha(data) != manifest["sha256"][name]:
        raise ValueError(f"{name} 校验失败，请重新上传评测包。")
    return data

TMP.mkdir(exist_ok=True, parents=True)
for name in ADAPTER:
    dest = TMP / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(verified(name))
cfg = json.loads(verified(ADAPTER[0]))
assert cfg["base_model_name_or_path"] == MODEL_ID and cfg["revision"] == REVISION
assert cfg["r"] == 8 and set(cfg["target_modules"]) == set(run["targets"])
def load_inputs(split, n):
    rows = list(map(json.loads, verified(split+"-inputs.jsonl").splitlines()))
    assert [r["line"] for r in rows] == list(range(1, n+1))
    assert all([x["role"] for x in r["messages"]] == ["system","user"] for r in rows)
    return [r["messages"] for r in rows]

validation = load_inputs("validation", 239)
test = load_inputs("test", 391)
val_gold = json.loads(verified("validation-labels.json"))
assert Counter(val_gold) == {"ADD":101, "SKIP":138}
def content(chat):
    return json.loads(chat[1]["content"])
assert {content(x)["query"] for x in validation}.isdisjoint(content(x)["query"] for x in test)
print("输入包", bundle[0], "验证",len(validation), "测试", len(test), "最佳轮次",run["best_epoch"])
```

## 2　复用训练环境并准备模型缓存

首次下载 Ling 原始权重约 16 GB。两卡共用本地分片，各自处理不同输入。建议新开干净内核，不要同时在当前进程加载训练模型。

```{code-cell}
if "model" in globals() or "backbone" in globals():
    raise RuntimeError("请先重启旧训练内核，释放 GPU。")
gpus = subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.free",
                                "--format=csv,noheader,nounits"],text=True).strip().splitlines()
print(*gpus, sep="\n")
assert len(gpus) == 2, "本版用两张卡独立推理，请选择 T4 ×2。"
packages = [
    "transformers==4.57.6", "accelerate==1.15.0", "peft==0.18.1", "bitsandbytes==0.49.2",
    "flash-linear-attention==0.4.2", "fla-core==0.4.2", "einops>=0.8,<1",
    "huggingface-hub==0.36.2", "torch==" + version("torch").split("+")[0]
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])


versions = {name: version(name) for name in run["versions"]}
print("运行环境", versions)
if versions != run["versions"]:
    print("与训练版本不同的包", [k for k in versions if versions[k] != run["versions"]])
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
CACHE.mkdir(parents=True, exist_ok=True)
print("临时目录可用空间 %.1f GiB" % (shutil.disk_usage(CACHE).free / 2**30))
os.environ.update(USE_TF="0", USE_FLAX="0")
from huggingface_hub import snapshot_download
rank_folder = snapshot_download(repo_id=RERANK_ID, revision=RERANK_REV, cache_dir=str(CACHE),
    allow_patterns=["config.json","model.safetensors","tokenizer*.json","vocab.txt","special_tokens_map.json"])
assert (Path(rank_folder)/"model.safetensors").is_file()
```

## 3　为两种打分方法选阈值

两种方法都只看问题和候选文本。向量分数来自构造 Top-10 时的原始缓存，Cross-Encoder 使用单一相关性 logit。相同的文本对只需评分一次。按验证集 **Macro-F1 最大**、准确率更高、阈值更高的顺序打破平局。分数达到阈值时判 ADD。

指标与训练阶段对齐。格式错误记作 INVALID，计入总数并判错。Macro-F1 是 ADD 和 SKIP 两类 F1 的算术平均。

```{code-cell}
def classification(gold, pred):
    n = len(gold)
    assert len(pred) == n > 0 and set(gold) == {"ADD", "SKIP"}
    assert set(pred) <= {"ADD", "SKIP", "INVALID"}
    hits = [p == y for p,y in zip(pred,gold)]
    m = dict(n=n, correct=sum(hits), accuracy=sum(hits)/n,
             all_skip_accuracy=gold.count("SKIP")/n, prediction_counts=dict(Counter(pred)),
             invalid=pred.count("INVALID"), valid_json_decision_rate=1-pred.count("INVALID")/n)
    for label in ("ADD","SKIP"):
        tp = sum(p == y == label for p,y in zip(pred,gold))
        name = label.lower()
        m["precision_"+name] = tp / max(1,pred.count(label))
        m["recall_"+name] = tp / gold.count(label)
        m["f1_"+name] = 2*tp / (pred.count(label) + gold.count(label))
    m["macro_f1"] = (m["f1_add"] + m["f1_skip"])/2
    m["balanced_accuracy"] = (m["recall_add"] + m["recall_skip"])/2
    return m

def decide(scores, threshold):
    assert all(map(math.isfinite, scores))
    return ["ADD" if s >= threshold else "SKIP" for s in scores]

def calibrate(scores, labels):
    # 加上一个全部拒绝的候选阈值，覆盖所有不拆分同分样本的截断点。
    choices = sorted(set(scores)) + [math.nextafter(max(scores), math.inf)]
    def objective(t):
        m = classification(labels, decide(scores, t))
        return m["macro_f1"], m["accuracy"], t
    cut = max(choices, key=objective)
    return {"threshold": cut, "validation": classification(labels, decide(scores, cut))}

assert calibrate([.1, .2], ["SKIP", "ADD"])["threshold"] == .2
assert classification(["SKIP", "ADD"], ["INVALID", "ADD"])["accuracy"] == .5
```

```{code-cell}
import gc, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.set_num_threads(2)
rank_tok = AutoTokenizer.from_pretrained(rank_folder, local_files_only=True)
rank_model = AutoModelForSequenceClassification.from_pretrained(
    rank_folder, local_files_only=True, use_safetensors=True).cpu().eval()
assert rank_model.config.num_labels == 1
@torch.inference_mode()
def rerank(chats):
    examples = [(content(c)["query"], content(c)["candidate_memory"]["text"]) for c in chats]
    unique = list(dict.fromkeys(examples))
    logits = []
    for i in range(0, len(unique), 32):
        q, d = zip(*unique[i:i+32])
        batch = rank_tok(list(q),list(d), padding=True, truncation=True, max_length=512, return_tensors="pt")
        logits.extend(rank_model(**batch).logits[:,0].float().tolist())
    assert len(logits) == len(unique)
    table = dict(zip(unique, logits))
    return [table[k] for k in examples]

cosines = json.loads(verified("cosine.json"))
val_scores = {"cosine":cosines["validation"], "reranker":rerank(validation)}
calibration = {k:calibrate(v, val_gold) for k,v in val_scores.items()}
for name, spec in calibration.items():
    print(f"{name:10}  阈值 {spec['threshold']:.8g}  验证集 Macro-F1 {spec['validation']['macro_f1']:.2%}")
scores = {"cosine":cosines["test"], "reranker":rerank(test)}
assert all(len(s) == len(test) for s in scores.values())
baselines = {k:decide(s, calibration[k]["threshold"]) for k,s in scores.items()}
del rank_model, rank_tok
gc.collect()
print("分数基线已就绪。")
```

## 4　建立完整输入与去记忆输入的对应关系

每条样本将 `selected_memories` 置空，保留其他字段、指令和格式。核对完整提示词后，直接查找该输入在原测试集中的行号。所有去记忆输入都已包含在完整输入里，因此两种 Ling 各运行 391 次即可。消融评分仍与原始 391 条的标签比较，用于测量遮掉已选记忆的影响。

```{code-cell}
def prompt_id(chat):
    return sha(json.dumps(chat, sort_keys=True, ensure_ascii=False).encode("utf8"))

def mask_memory(chat):
    item = content(chat)
    item["selected_memories"] = []
    user = json.dumps(item, ensure_ascii=False, separators=(",",":"))
    return [chat[0], {**chat[1], "content":user}]

lookup = {prompt_id(c):i for i,c in enumerate(test)}
assert len(lookup) == len(test)
masked = [lookup[prompt_id(mask_memory(c))] for c in test]
assert all(mask_memory(c) == test[j] for c,j in zip(test,masked))
sizes = [len(content(c)["selected_memories"]) for c in test]
assert Counter(sizes) == {0:113, 1:121, 2:157}
changed = [i for i,n in enumerate(sizes) if n]
assert len(set(masked)) == 113 and all((j == i) == (sizes[i] == 0) for i,j in enumerate(masked))
assert all(s[i] == s[j] for s in scores.values() for i,j in enumerate(masked))
(TMP/"prompts.json").write_text(json.dumps(test,ensure_ascii=False), encoding="utf8")
print(f"去记忆后复用 {len(set(masked))} 条完全相同的输入，实际改变输入 {len(changed)} 条。")
```

## 5　下载固定版本的 Ling

下载在父进程完成，两张卡读取相同的分片。若下载超时，重新执行本格可复用已下载的文件。

```{code-cell}
source = dict(repo_id=MODEL_ID, revision=REVISION, cache_dir=str(CACHE), max_workers=3)
folder = snapshot_download(**source, allow_patterns=[
    "*.json", "chat_template.jinja", "configuration_bailing_moe_v3.py", "modeling_bailing_moe_v3.py"
])
snapshot_download(**source, allow_patterns=["model*.safetensors"])
index = json.loads((Path(folder) / "model.safetensors.index.json").read_text())
shards = {Path(folder) / name for name in index["weight_map"].values()}
assert all(p.is_file() for p in shards), "分片不完整，请重跑本格。"
print(f"权重就绪 · {len(shards)} 个分片 · {sum(p.stat().st_size for p in shards)/1e9:.2f} GB")
```

## 6　准备双卡推理脚本

这一格只生成脚本。下一格启动两个独立进程，每张卡先跑未微调模型，再加载冻结的 LoRA。沿用 01、02 的聊天模板、NF4 量化、KDA 递归推理、贪心解码和 JSON 解析。每个进程只接收 system 和 user 消息。

```{code-cell}
program = r'''import json, os, sys
from pathlib import Path
rank, folder, temp, cache = sys.argv[1:]
rank = int(rank)
temp, cache = Path(temp), Path(cache)
os.environ.update(HF_MODULES_CACHE=str(temp/f"modules-{rank}"), HF_HUB_OFFLINE="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
chats = json.loads((temp/"prompts.json").read_bytes())
path = cache/f"gpu{rank}.json"
rows = json.loads(path.read_bytes()) if path.exists() else {}
indices = list(range(rank, len(chats), 2))
keys = {f"{mode}-{i+1}" for mode in ("base","critic") for i in indices}
assert set(rows) <= keys
if set(rows) == keys:
    print("本卡推理已完成，复用相同版本的结果。")
    sys.exit(0)

import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from fla.ops.kda import fused_recurrent_kda
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

# 启动时已限制每个进程只看到自己的 GPU，因此本进程设备号为 0。
DEVICE = 0
assert torch.cuda.device_count() == 1
torch.cuda.set_device(DEVICE)
torch.manual_seed(42)
print(torch.cuda.get_device_name(DEVICE), "加载模型，已缓存",len(rows),"/",len(keys))
config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=True)

def encode_prompt(messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )

quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    folder, config=config, local_files_only=True, trust_remote_code=True,
    use_safetensors=True, quantization_config=quant, device_map={"": DEVICE},
    dtype=torch.float16, attn_implementation="eager", low_cpu_mem_usage=True
).eval()

assert getattr(model, "is_loaded_in_4bit", False)
layers = [m for m in model.modules() if type(m).__name__ == "BailingMoeV3KimiDeltaAttention"]
assert len(layers) == 18
for layer in layers:
    layer.mode = "fused_recurrent"
model.config.use_cache = True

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

def save():
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)

for mode in ("base", "critic"):
    pending = [i for i in indices if f"{mode}-{i+1}" not in rows]
    if not pending:
        continue
    if mode == "critic":
        adapter = temp/"adapter"
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True).eval()
        # 逐项核对加载后的 144 个 LoRA 张量，防止错用空适配器。
        saved = load_file(str(adapter/"adapter_model.safetensors"), device="cpu")
        loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
        assert set(saved) == set(loaded) and len(saved) == 144
        assert all(torch.equal(loaded[k].detach().cpu(), w) for k,w in saved.items())
        assert model.get_model_status().enabled is True and not any(p.requires_grad for p in model.parameters())
        del loaded, saved
        print("最佳 LoRA 校验通过。")
    print(mode, "待推理", len(pending))
    start = perf_counter()
    try:
        for n,i in enumerate(pending,1):
            ids = encode_prompt(chats[i])
            assert len(ids) + MAX_NEW <= config.max_position_embeddings
            before = perf_counter()
            raw = predict(ids)
            rows[f"{mode}-{i+1}"] = dict(raw=raw,pred=parse_decision(raw),tokens=len(ids),
                                        seconds=round(perf_counter()-before,4),gpu=rank)
            if n == 1 or n%5 == 0:
                save()
            if n == 1 or n%10 == 0 or n == len(pending):
                print(f"{mode} {n}/{len(pending)}  本卡合计 {len(rows)}/{len(keys)}  "
                      f"平均 {(perf_counter()-start)/n:.1f} 秒/条")
    finally:
        save()
assert set(rows) == keys
print("本卡全部完成，峰值显存 %.2f GiB" % (torch.cuda.max_memory_allocated()/2**30))
'''
worker = TMP / "predict.py"
worker.write_text(program, encoding="utf8")
print("推理脚本已就绪", worker)
```

## 7　正式推理

两张卡各处理一半样本。日志会显示每张卡的进度。下载后首次编译和加载可能较慢。只要当前会话的 `/kaggle/working` 还保留进度文件，重新执行本格就能跳过已保存的预测。中断时两个进程都会停止。

```{code-cell}
import threading

fingerprint = sha(raw_manifest + worker.read_bytes() + (TMP/"prompts.json").read_bytes()
                  + json.dumps(versions, sort_keys=True).encode())
state = WORK / ("memorycritic-progress-" + fingerprint[:16])
state.mkdir(parents=True, exist_ok=True)

def stream_log(rank, proc):
    with (state/f"gpu{rank}.log").open("a", encoding="utf8") as log:
        for message in proc.stdout:
            log.write(message)
            log.flush()
            # 保留完整日志，避免分片加载进度和相同警告刷屏。
            if "Loading checkpoint shards" not in message and "torch._check_is_size" not in message:
                print(f"[GPU {rank}] {message.rstrip()}", flush=True)

def launch():
    processes, readers = [], []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    assert len(visible) >= 2 and visible[0] != visible[1], "请启用两张可见 GPU。"
    try:
        for rank in range(2):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[rank].strip(), PYTHONUNBUFFERED="1")
            p = subprocess.Popen([sys.executable,"-u",str(worker),str(rank),str(folder),str(TMP),str(state)],
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT, text=True,errors="replace",env=env)
            processes.append(p)
            thread = threading.Thread(target=stream_log, args=(rank,p),daemon=True)
            thread.start()
            readers.append(thread)
        while True:
            codes = [p.poll() for p in processes]
            if any(c not in (None,0) for c in codes):
                raise RuntimeError(f"推理进程异常 {codes}，请检查上方报错及 {state} 中的日志。")
            if codes == [0,0]:
                break
            time.sleep(1)
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for thread in readers:
            thread.join()
launch()
print("双卡推理结束。")
```

```{code-cell}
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

def collect():
    data = {}
    for rank in range(2):
        chunk = json.loads((state/f"gpu{rank}.json").read_bytes())
        expected = {f"{mode}-{i+1}" for mode in ("base","critic") for i in range(rank,len(test),2)}
        assert set(chunk) == expected
        assert all(r["pred"] == parse_decision(r["raw"]) and r["gpu"] == rank for r in chunk.values())
        data.update(chunk)
    return {mode:[data[f"{mode}-{i+1}"] for i in range(len(test))] for mode in ("base","critic")}

generated = collect()
predictions = dict(baselines)
predictions["base"] = [r["pred"] for r in generated["base"]]
predictions["without_memory"] = [generated["critic"][i]["pred"] for i in masked]
predictions["critic"] = [r["pred"] for r in generated["critic"]]
assert all(len(p) == len(test) for p in predictions.values())
print("预测核对完成", {name:len(rows) for name,rows in predictions.items()})
```

## 8　读取测试评分文件并比较五种方法

- **Flip 双对率**　同一问题、同一候选，已选记忆改变后正确决策应翻转。只有两端都答对才得分。忽略已有记忆的方法两端输入相同，确定性打分下这项必为零。
- **Stable 双对率**　已选记忆变化但正确决策不变，同样要求两端都答对。可用来检查模型是否过于容易改变判断。
- **消融净收益**　只对输入确实改变的 278 条统计恢复已有记忆后改对、改错的数量。其余 113 条作为相同输入的对照。
- 测试样本只来自两段对话、35 个问题。行之间共享问题或候选，不能把 391 行当作 391 个独立问题。另给出问题等权准确率。

```{code-cell}
def groups(values):
    result = defaultdict(list)
    for i,v in enumerate(values):
        result[v].append(i)
    return dict(result)

def accuracy_at(pred, gold, idx):
    return sum(pred[i] == gold[i] for i in idx)/len(idx)

def pair_score(pred, gold, pairs):
    both = sum(pred[a-1] == gold[a-1] and pred[b-1] == gold[b-1] for a,b in pairs)
    return dict(both_correct=both,pairs=len(pairs),accuracy=both/len(pairs))

def compare_context(full, empty, gold, idx):
    gain = sum(empty[i] != gold[i] and full[i] == gold[i] for i in idx)
    loss = sum(empty[i] == gold[i] and full[i] != gold[i] for i in idx)
    a,b = accuracy_at(full,gold,idx),accuracy_at(empty,gold,idx)
    delta = (gain-loss)/len(idx)
    assert math.isclose(a-b,delta,abs_tol=1e-12)
    return dict(n=len(idx),full_accuracy=a,without_memory_accuracy=b,
                corrected=gain,regressed=loss,accuracy_delta=delta)

assert len(predictions) == 5 and all(len(p) == len(test) for p in predictions.values())
key = json.loads(verified("test-scoring.json"))
meta, pairs = key["rows"], key["pairs"]
assert [m["line"] for m in meta] == list(range(1,len(test)+1))
gold = [m["decision"] for m in meta]
assert Counter(gold) == {"ADD":160,"SKIP":231}
question_ids = [m["question_id"] for m in meta]
by_q = groups(question_ids)
assert len(by_q) == 35
by_reason = groups([m["reason"] for m in meta])
by_count = groups(sizes)
by_conv = groups([q.split("/")[0] for q in question_ids])
assert {k:len(v) for k,v in pairs.items()} == {"flip":36, "stable":103}
for mode, ps in pairs.items():
    for a,b in ps:
        assert 1 <= a < b <= len(test) and masked[a-1] == masked[b-1]
        assert (gold[a-1] != gold[b-1]) == (mode == "flip")
        assert question_ids[a-1] == question_ids[b-1]

def report(pred):
    result = classification(gold,pred)
    for k,ps in pairs.items():
        result[k] = pair_score(pred,gold,ps)
    result["question_macro_accuracy"] = sum(accuracy_at(pred,gold,idx) for idx in by_q.values())/len(by_q)
    for k,bins in [("reason",by_reason),("selected_count",by_count),("conversation",by_conv),("question",by_q)]:
        result[k] = {str(field):dict(n=len(idx),accuracy=accuracy_at(pred,gold,idx)) for field,idx in bins.items()}
    return result

results = {name:report(p) for name,p in predictions.items()}
for name in ("cosine","reranker","without_memory"):
    assert results[name]["flip"]["both_correct"] == 0
full, empty = predictions["critic"], predictions["without_memory"]
assert all(full[i] == empty[i] for i in by_count[0])
ablation = {name:compare_context(full,empty,gold,idx) for name,idx in
            [("all",range(len(test))), ("nonempty",changed), ("one",by_count[1]), ("two",by_count[2])]}
ablation["nonempty_by_reason"] = {k:compare_context(full,empty,gold,ix)
    for k,ids in by_reason.items() if (ix := [i for i in ids if sizes[i]])}
metrics = dict(methods=results,ablation=ablation,questions=len(by_q),
               flip_questions=len({question_ids[a-1] for a,b in pairs["flip"]}))
print("测试行数",len(test), "独立问题",len(by_q),"Flip 涉及问题数", metrics["flip_questions"])
print(f"{'Method':<16} {'Acc':>8} {'MacroF1':>8} {'ADD-P':>8} {'ADD-R':>8} {'ADD-F1':>8} "
      f"{'Flip':>8} {'Stable':>8} {'Q-Acc':>8} {'Invalid':>8}")
for name,r in results.items():
    flip = "{both_correct}/{pairs}".format(**r["flip"])
    stable = "{both_correct}/{pairs}".format(**r["stable"])
    print(f"{name:<16} {r['accuracy']:8.2%} {r['macro_f1']:8.2%} {r['precision_add']:8.2%} "
          f"{r['recall_add']:8.2%} {r['f1_add']:8.2%} {flip:>8} {stable:>8} "
          f"{r['question_macro_accuracy']:8.2%} {r['invalid']:8d}")
print("\n完整输入相比去掉已选记忆，准确率变化")
for k,label in [("all","全部"),("nonempty","原本有记忆"),("one","已有一条"),("two","已有两条")]:
    v = ablation[k]
    print(f"{label} {v['n']} 条，改对 {v['corrected']}，改错 {v['regressed']}，"
          f"净变化 {v['accuracy_delta']*100:+.2f} 个百分点")
print("\n各类别准确率")
for reason,idx in sorted(by_reason.items()):
    print(f"{reason:16} n={len(idx):3}", "  ".join(
        f"{name} {accuracy_at(p,gold,idx):.1%}" for name,p in predictions.items()))
```

## 9　导出评测结果

下载 **memorycritic-evaluation.zip**。压缩包中的 `metrics.json` 保存汇总与分组指标，`predictions.csv` 可按题号、类别、是否改对筛选，`pairs.csv` 对照两端预测，`predictions.jsonl` 保留原始生成内容。行号从 1 开始，与原 test.jsonl 对齐。

```{code-cell}
def pretty(data):
    return json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)

def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")

def comparison(i):
    if not sizes[i]:
        return "unchanged_input"
    if full[i] == empty[i]:
        return "same_prediction"
    if full[i] == gold[i]:
        return "corrected"
    return "regressed" if empty[i] == gold[i] else "both_wrong"

rows, detail, pair_rows = [], [], []
for i,m in enumerate(meta):
    item = dict(**m,selected_count=sizes[i],masked_line=masked[i]+1,effect=comparison(i),
                cosine_score=scores["cosine"][i],reranker_logit=scores["reranker"][i],
                **{name:p[i] for name,p in predictions.items()})
    rows.append(item)
    detail.append(dict(**item,generation={k:v[i] for k,v in generated.items()}))
for mode,ps in pairs.items():
    for a,b in ps:
        row = dict(mode=mode,question_id=question_ids[a-1],line_a=a,line_b=b,gold_a=gold[a-1],gold_b=gold[b-1])
        for method,p in predictions.items():
            row[method+"_a"],row[method+"_b"] = p[a-1],p[b-1]
            row[method+"_both"] = (p[a-1] == gold[a-1] and p[b-1] == gold[b-1])
        pair_rows.append(row)
info = dict(schema="memorycritic-results/1", manifest_sha256=sha(raw_manifest), cache_key=fingerprint,
            versions=versions, gpu=gpus, reranker=RERANK_ID, reranker_revision=RERANK_REV,
            scoring="ADD if score >= validation threshold. Maximize macro F1, accuracy, threshold.",
            ablation="Replace selected_memories with [], reuse exact prompt, keep original reference.",
            inference="2 independent GPUs, greedy generation, same parameters as manifest.run",
            manifest=manifest)
files = {"metrics.json":pretty(metrics), "calibration.json":pretty(calibration), "run.json":pretty(info),
         "predictions.csv":csv_bytes(rows), "pairs.csv":csv_bytes(pair_rows),
         "predictions.jsonl":"".join(json.dumps(d,ensure_ascii=False,allow_nan=False)+"\n" for d in detail),
         "NOTICE.txt":verified("NOTICE.txt")}
out = WORK / "memorycritic-evaluation.zip"
temp_zip = out.with_suffix(".tmp")
with zipfile.ZipFile(temp_zip,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items():
        z.writestr(name,data)
with zipfile.ZipFile(temp_zip) as z:
    assert z.testzip() is None and len(z.read("predictions.jsonl").splitlines()) == len(test)
    assert json.loads(z.read("metrics.json")) == metrics
temp_zip.replace(out)
print("结果已保存，请下载",out)
from IPython.display import FileLink, display
display(FileLink(os.path.relpath(out)))
```

**解读结果时**，先看完整微调与原始 Ling 的 Macro-F1 差值，再看 278 条非空记忆的消融净收益、Flip 和 Stable 双对率。若 Flip 提升但 Stable 下降，检查 `pairs.csv` 里哪些原本应保持判断的样本被改错。测试结果用于最终报告，后续调参继续使用验证集。
