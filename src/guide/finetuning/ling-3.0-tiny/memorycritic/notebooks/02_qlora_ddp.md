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

# MemoryCritic 02 · 双 T4 并行微调与验证

在 **独立的 Kaggle Notebook** 里选择 T4 ×2、打开 Internet、挂载原来的私有数据包 `memorycritic-sft.zip`。若当前内核中已加载单卡模型，请先重启内核释放显存。不要同时运行两份训练。

**默认 Run All 会先执行两步双卡试训，检查通过后自动训练 3 轮。** 只想测试通信和显存时，把下一格的 `RUN_FULL` 改为 `False`。评测会对比已记录的原始模型基线，测试集保持封存。

- 每卡 8 条、累积 1 步，两卡一次更新 16 条。第 62 次更新每卡处理剩余的 3 条。每轮 982 条，共 186 次更新。
- 每轮验证由两卡分别生成 120 与 119 条结果，主进程按行号合并、检查并评分。最佳轮次按宏平均 F1 选择，同分参考翻转和稳定对照。
- 两卡共同读取同一份 [Ling-3.0-tiny 权重与自定义代码](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481)。训练采用 [PyTorch DDP](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html)，每份量化基座各自在一张卡上，LoRA 梯度在两卡之间同步。

```{code-cell}
RUN_FULL = True
PER_GPU = 8   # 如 T4 显存不足，可改为 4，自动累积 2 步；另取实验名
RUN_NAME = "memorycritic-ddp"
RESUME_FROM = ""  # 新会话续训时填入自己保存并重新挂载的双卡 .pt 文件路径
assert PER_GPU in (4, 8) and isinstance(RUN_FULL, bool)
import os, sys, subprocess, re
from pathlib import Path
assert re.fullmatch(r"[a-zA-Z0-9_-]+", RUN_NAME)
if RESUME_FROM:
    assert Path(RESUME_FROM).is_file(), "请检查双卡断点路径"
if "model" in globals() or "backbone" in globals():
    raise RuntimeError("检测到旧模型变量。请重启内核，直接运行双卡版。")
gpu_list = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total",
                                    "--format=csv,noheader,nounits"], text=True).strip().splitlines()
print("显卡序号、型号、空闲与总显存（MiB）", *gpu_list, sep="\n")
assert len(gpu_list) == 2, "请在 Kaggle 选择 GPU T4 ×2"
print("运行计划", "双卡试训 + 正式训练" if RUN_FULL else "仅双卡试训")
PARTS = Path("/kaggle/temp/memorycritic-ddp-src")
PARTS.mkdir(parents=True, exist_ok=True)
```

## 1　检查数据和依赖

先检查两份输入的 SHA-256，再下载权重。保留 Kaggle 自带 CUDA 版 PyTorch，依赖与单卡实验一致。

```{code-cell}
import gc, hashlib, json, math, os, random, shutil, subprocess, sys, zipfile
from collections import Counter
from pathlib import Path
from time import perf_counter

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
CACHE = Path("/kaggle/temp/ling-hub")
TRAIN_SHA = "3c80b70f9004067ffc360faef229c7746038a6910716446688446b11438012f8"
VAL_SHA = "6d56caaf5a0abf9da4fd4cc12e0e596dd20d76e1294cde068fe3e82e462b301a"

def data_sources(name):
    for path in sorted(INPUT.rglob(name)):
        if path.stat().st_size < 2_000_000:
            yield str(path), path.read_bytes()
    for path in sorted(INPUT.rglob("*.zip")):
        if path.stat().st_size > 10_000_000 or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                if Path(member.filename).name == name and member.file_size < 2_000_000:
                    yield f"{path} / {member.filename}", z.read(member)

def load_split(name, sha, counts):
    for origin, raw in data_sources(name):
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        if hashlib.sha256(text.encode()).hexdigest() != sha:
            continue
        data = [json.loads(line)["messages"] for line in text.splitlines()]
        assert all([m["role"] for m in row] == ["system","user","assistant"] for row in data)
        labels = [json.loads(row[-1]["content"])["decision"] for row in data]
        assert Counter(labels) == counts
        print(origin, len(data), dict(Counter(labels)))
        return data, labels
    raise FileNotFoundError(f"缺少匹配的 {name}，请挂载原版 memorycritic-sft.zip。")

train_messages, train_gold = load_split("train.jsonl", TRAIN_SHA, {"ADD":441, "SKIP":541})
validation, gold = load_split("validation.jsonl", VAL_SHA, {"ADD":101, "SKIP":138})
prompts = [x[:2] for x in validation]
questions = lambda rows: {json.loads(r[1]["content"])["query"].strip().casefold() for r in rows}
assert questions(train_messages).isdisjoint(questions(prompts))

from importlib.metadata import version

packages = [
    "transformers==4.57.6", "accelerate==1.15.0", "peft==0.18.1", "bitsandbytes==0.49.2",
    "flash-linear-attention==0.4.2", "fla-core==0.4.2", "einops>=0.8,<1",
    "huggingface-hub==0.36.2", "torch==" + version("torch").split("+")[0]
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
```

```{code-cell}
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
CACHE.mkdir(parents=True, exist_ok=True)
print("临时目录可用空间 %.1f GiB" % (shutil.disk_usage(CACHE).free / 2**30))
from huggingface_hub import snapshot_download
MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
source = dict(repo_id=MODEL_ID, revision=REVISION, cache_dir=str(CACHE), max_workers=3)
folder = snapshot_download(**source, allow_patterns=[
    "*.json", "chat_template.jinja", "configuration_bailing_moe_v3.py", "modeling_bailing_moe_v3.py"
])
print("从 Hugging Face 获取原始权重。下载完成后，两进程会复用缓存并分别量化加载。")
snapshot_download(**source, allow_patterns=["model*.safetensors"])
index = json.loads((Path(folder) / "model.safetensors.index.json").read_text())
shards = {Path(folder) / name for name in index["weight_map"].values()}
assert all(p.is_file() for p in shards), "分片不完整，请重跑本格。"
print(f"权重就绪 · {len(shards)} 个分片 · {sum(p.stat().st_size for p in shards)/1e9:.2f} GB")
```

## 2　数据、分词与进程初始化

第 2–6 节只写入脚本，看到 `Writing` 或 `Overwriting` 即正常。第 7 节才会启动两个独立进程。每个进程独立核对提示词边界，仅监督回复 JSON 与结束符。

```{code-cell}
%%writefile /kaggle/temp/memorycritic-ddp-src/part1.py
"""MemoryCritic · 单机双进程，配套 02_qlora_ddp.ipynb。"""
import os, sys, math, json, time, shutil, warnings, random, gc, zipfile, hashlib, subprocess
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext
from datetime import timedelta
from importlib.metadata import version
from collections import Counter

PROC = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
DEVICE = int(os.environ["LOCAL_RANK"])
assert WORLD == 2 and PROC == DEVICE, "本次配置需要一台主机和两张 GPU"
MAIN = PROC == 0
os.environ["HF_MODULES_CACHE"] = f"/kaggle/temp/ling-modules-{PROC}"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
warnings.filterwarnings("once", message=r".*_check_is_size.*", category=FutureWarning)
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
torch.cuda.set_device(DEVICE)
DEV = torch.device("cuda", DEVICE)
dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=DEV)

def say(*args):
    if MAIN:
        print(*args, flush=True)

def gather(value):
    parts = [None]*WORLD
    dist.all_gather_object(parts, value)
    return parts

def unanimous(ok):
    status = torch.tensor(int(ok), device=DEV, dtype=torch.int32)
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    return bool(status.item())

print(f"进程 {PROC} 已绑定 GPU {DEVICE} · {torch.cuda.get_device_name(DEVICE)}", flush=True)
assert gather(PROC) == [0, 1]
say("双卡通信检查通过。开始加载分词器、数据和模型。")
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from fla.ops.kda import fused_recurrent_kda
from peft import LoraConfig, TaskType, get_peft_model
import torch.nn.functional as F
versions = {name: version(name) for name in (
    "torch", "triton", "peft", "transformers", "huggingface-hub", "bitsandbytes",
    "accelerate", "flash-linear-attention", "fla-core"
)}
say(versions)

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
CACHE = Path("/kaggle/temp/ling-hub")
TRAIN_SHA = "3c80b70f9004067ffc360faef229c7746038a6910716446688446b11438012f8"
VAL_SHA = "6d56caaf5a0abf9da4fd4cc12e0e596dd20d76e1294cde068fe3e82e462b301a"

def data_sources(name):
    for path in sorted(INPUT.rglob(name)):
        if path.stat().st_size < 2_000_000:
            yield str(path), path.read_bytes()
    for path in sorted(INPUT.rglob("*.zip")):
        if path.stat().st_size > 10_000_000 or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                if Path(member.filename).name == name and member.file_size < 2_000_000:
                    yield f"{path} / {member.filename}", z.read(member)

def load_split(name, sha, counts):
    for origin, raw in data_sources(name):
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        if hashlib.sha256(text.encode()).hexdigest() != sha:
            continue
        data = [json.loads(line)["messages"] for line in text.splitlines()]
        assert all([m["role"] for m in row] == ["system","user","assistant"] for row in data)
        labels = [json.loads(row[-1]["content"])["decision"] for row in data]
        assert Counter(labels) == counts
        say(origin, len(data), dict(Counter(labels)))
        return data, labels
    raise FileNotFoundError(f"缺少匹配的 {name}，请挂载原版 memorycritic-sft.zip。")

train_messages, train_gold = load_split("train.jsonl", TRAIN_SHA, {"ADD":441, "SKIP":541})
validation, gold = load_split("validation.jsonl", VAL_SHA, {"ADD":101, "SKIP":138})
prompts = [x[:2] for x in validation]
questions = lambda rows: {json.loads(r[1]["content"])["query"].strip().casefold() for r in rows}
assert questions(train_messages).isdisjoint(questions(prompts))

MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
folder = os.environ["MC_FOLDER"]
config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=True)

def encode_prompt(messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )

encoded = [encode_prompt(messages) for messages in prompts]
lengths = sorted(map(len, encoded))
say("输入 token 数，中位数 / 最大值", lengths[len(lengths)//2], max(lengths))
say("模板结尾", repr(tokenizer.decode(encoded[0][-18:])))
say("模型架构", config.architectures, "结束符", tokenizer.convert_ids_to_tokens(config.eos_token_id))

MAX_LENGTH = 512
SEED, EPOCHS = 42, 3
MICRO_BATCH = int(os.environ.get("MC_BATCH", "8"))
assert MICRO_BATCH in (4, 8)
ACCUM = 16 // (WORLD * MICRO_BATCH)
LR, WARMUP, SAVE_EVERY = 2e-4, 10, 10
RANK, ALPHA, DROPOUT = 8, 16, 0.05
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
assert MICRO_BATCH >= 1 and ACCUM >= 1 and EPOCHS >= 1
GROUP = MICRO_BATCH * ACCUM * WORLD
assert GROUP == 16 and len(train_messages) % WORLD == 0
STEPS_PER_EPOCH = math.ceil(len(train_messages)/GROUP)
TOTAL = STEPS_PER_EPOCH * EPOCHS

def encode_train(messages):
    prompt = encode_prompt(messages[:2])
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
    assert full[:len(prompt)] == prompt, "训练对话与生成前缀不一致"
    answer = full[len(prompt):]
    assert len(answer) > 1 and answer[-1] == config.eos_token_id, "未检测到正确的结束符"
    assert tokenizer.decode(answer[:-1], skip_special_tokens=False) == messages[-1]["content"]
    return full, [-100]*len(prompt) + answer

samples = [encode_train(row) for row in train_messages]
longest = max(len(ids) for ids,_ in samples)
assert longest <= MAX_LENGTH, f"实际最长 {longest}，请调整 MAX_LENGTH 后重跑本格"
assert min(len(ids) for ids,_ in samples) > 64, "Ling 的训练路径要求输入长度超过 64"
for label in ["ADD", "SKIP"]:
    target = samples[train_gold.index(label)][1]
    say(label, "参与损失的 token", repr(tokenizer.decode([x for x in target if x != -100])))
say("最长训练序列", longest, "每轮更新", STEPS_PER_EPOCH, "计划更新", TOTAL)

def batch(indices):
    n = max(len(samples[i][0]) for i in indices)
    token_rows, mask_rows, label_rows = [], [], []
    for i in indices:
        ids, labels = samples[i]
        pad = n - len(ids)
        token_rows.append(ids + [config.pad_token_id]*pad)
        mask_rows.append([1]*len(ids) + [0]*pad)
        label_rows.append(labels + [-100]*pad)
    return tuple(torch.tensor(x, dtype=torch.long, device=DEV)
                 for x in (token_rows, mask_rows, label_rows))
```

## 3　4-bit 量化、LoRA 和 KDA 内核预检

预检会分别测试两张卡的 KDA 前向和反向。如果任一卡的分块内核不兼容，两卡共同使用相同的参考实现，并记录在 run.json。训练用 chunk，验证切回原基线的 fused_recurrent。

```{code-cell}
%%writefile /kaggle/temp/memorycritic-ddp-src/part2.py
quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
)
backbone = AutoModelForCausalLM.from_pretrained(
    folder, config=config, local_files_only=True, trust_remote_code=True,
    use_safetensors=True, quantization_config=quant, device_map={"": DEVICE},
    dtype=torch.float16, attn_implementation="eager", low_cpu_mem_usage=True
).eval()

assert getattr(backbone, "is_loaded_in_4bit", False)
backbone.requires_grad_(False)
backbone.config.use_cache = False
backbone.enable_input_require_grads()
backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
assert backbone.is_gradient_checkpointing
torch.manual_seed(SEED)
adapter_spec = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT,
                          target_modules=TARGETS, bias="none", task_type=TaskType.CAUSAL_LM)
model = get_peft_model(backbone, adapter_spec)
# 保存时使用可移植的基座名称，避免写入当前 Kaggle 缓存的绝对路径。
model.peft_config["default"].base_model_name_or_path = MODEL_ID
model.peft_config["default"].revision = REVISION
kda_layers = [m for m in model.modules() if type(m).__name__ == "BailingMoeV3KimiDeltaAttention"]
trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
assert len(kda_layers) == 18 and len(trainable) == 18*len(TARGETS)*2
assert all(".lora_" in n and p.device == DEV for n,p in trainable.items())
params = list(trainable.values())
for param in params:
    param.data = param.data.float()
del param
if MAIN:
    model.print_trainable_parameters()

def switch(training):
    model.train(training)
    backbone.config.use_cache = not training
    for layer in kda_layers:
        layer.mode = "chunk" if training else "fused_recurrent"

switch(True)

from fla.ops.kda import chunk_kda
from fla.ops.kda.naive import naive_recurrent_kda
from fla.ops.kda.gate import naive_kda_lowerbound_gate

def reference_kda(q, k, v, g, beta, A_log, dt_bias, initial_state, output_final_state,
                  use_qk_l2norm_in_kernel, use_gate_in_kernel, safe_gate, lower_bound, cu_seqlens):
    # 仅适配当前固定版本的训练调用，右侧 padding 不改变前面 token 的因果输出。
    assert initial_state is None and cu_seqlens is None
    assert safe_gate and use_gate_in_kernel and use_qk_l2norm_in_kernel
    def norm(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
    decay = naive_kda_lowerbound_gate(g, A_log, dt_bias, lower_bound=lower_bound)
    return naive_recurrent_kda(norm(q), norm(k), v, decay, beta, output_final_state=output_final_state)

def check_kernel(kernel):
    layer = kda_layers[0]
    shape = (1, 129, layer.num_heads, layer.head_dim)
    xs = [torch.randn(shape, device=DEV, dtype=torch.float16, requires_grad=True) for _ in range(4)]
    beta = torch.full(shape[:3], .5, device=DEV)
    out, _ = kernel(*xs, beta=beta, A_log=layer.A_log, dt_bias=layer.dt_bias,
                    initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True, safe_gate=True, lower_bound=layer.lower_bound, cu_seqlens=None)
    out.float().square().sum().backward()
    if not all(x.grad is not None and torch.isfinite(x.grad).all() for x in xs):
        raise FloatingPointError("KDA 预检梯度异常")

def choose_kernel():
    try:
        check_kernel(chunk_kda)
        return chunk_kda
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        print("当前 GPU 的 FLA 分块预检失败，尝试参考实现。", type(exc).__name__, str(exc)[:350])
    gc.collect()
    torch.cuda.empty_cache()
    check_kernel(reference_kda)
    return reference_kda

training_kda = choose_kernel()
if not unanimous(training_kda is chunk_kda):
    if training_kda is not reference_kda:
        check_kernel(reference_kda)
    training_kda = reference_kda
sys.modules[type(kda_layers[0]).__module__].chunk_kda = training_kda
say("KDA 前后向预检通过", training_kda.__name__)
```

## 4　有效回复损失、梯度同步与试训

训练的整个损失计算都在 DDP 包裹的 forward 内执行。试训先覆盖最长样本，再用单卡性能测试的同一组 16 条计时。每步检查两卡权重一致，试训后恢复初值。

```{code-cell}
%%writefile /kaggle/temp/memorycritic-ddp-src/part3.py
def snapshot():
    return {name: p.detach().cpu().clone() for name,p in trainable.items()}

@torch.no_grad()
def restore(state):
    assert state.keys() == trainable.keys()
    for name, p in trainable.items():
        p.copy_(state[name])

def make_optimizer():
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=32, growth_interval=200)
    return opt, scaler

def lr_for(step):
    if step <= WARMUP:
        return LR * step / WARMUP
    progress = (step-WARMUP-1)/max(1, TOTAL-WARMUP)
    return LR*(1+math.cos(math.pi*progress))/2

class ReplyLoss(torch.nn.Module):
    """将回复部分的前向与损失一起放进 DDP，所有可训练参数都属于该模块。"""
    def __init__(self, peft_model):
        super().__init__()
        self.net = peft_model

    def forward(self, ids, mask, labels):
        # 已挂载适配器，保留基线的词表投影，仅对需预测的回复位置求 logits。
        net = self.net.get_base_model()
        out = net.get_decoder()(input_ids=ids, attention_mask=mask,
                                use_cache=False, return_dict=True)
        target = labels[:, 1:]
        keep = target.ne(-100)
        selected = out.last_hidden_state[:, :-1, :][keep]
        logits = net.get_output_embeddings()(selected).float()
        return F.cross_entropy(logits, target[keep], reduction="sum")

@torch.no_grad()
def sync_adapters(check_only=False):
    # 两份冻结的 NF4 基座均从同一份本地分片加载，只广播 FP32 LoRA。
    flat = torch.cat([p.detach().flatten() for p in params])
    ref = flat.clone()
    dist.broadcast(ref, src=0)
    if check_only:
        if not unanimous(torch.equal(flat, ref) and torch.isfinite(flat).all().item()):
            raise RuntimeError("两个进程的适配器权重不一致或包含非有限值")
    else:
        for p, chunk in zip(params, ref.split([p.numel() for p in params])):
            p.copy_(chunk.view_as(p))

def wrap_model():
    layouts = gather([(n, tuple(p.shape)) for n,p in trainable.items()])
    assert layouts[0] == layouts[1]
    sync_adapters()
    # 避免初始化时重复广播冻结的量化层；LoRA 已由进程 0 显式同步。
    return DDP(ReplyLoss(model), device_ids=[DEVICE] if DEV.type=="cuda" else None,
               broadcast_buffers=False, init_sync=False, find_unused_parameters=False)

def update(indices, opt, scaler, lr):
    # 两进程用相同顺序生成全局索引，每个进程仅计算自己那一半。
    assert 0 < len(indices) <= GROUP and len(indices) % WORLD == 0
    local = indices[PROC::WORLD]
    total_tokens = sum(sum(t != -100 for t in samples[i][1]) for i in indices)
    assert total_tokens > 0
    for group in opt.param_groups:
        group["lr"] = lr
    for attempt in range(5):
        opt.zero_grad(set_to_none=True)
        local_sum = torch.zeros((), device=DEV)
        for start in range(0, len(local), MICRO_BATCH):
            part = local[start:start+MICRO_BATCH]
            last = start+MICRO_BATCH >= len(local)
            with (nullcontext() if last else ddp.no_sync()):
                raw = ddp(*batch(part))
                if not unanimous(torch.isfinite(raw).item()):
                    raise FloatingPointError("损失非有限值，两个进程都已停止")
                local_sum.add_(raw.detach())
                # DDP 会对梯度取两卡平均。按全组有效回复 token 数还原总体均值。
                scaler.scale(raw * (WORLD / total_tokens)).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if unanimous(math.isfinite(norm)):
            if not unanimous(norm > 0):
                raise RuntimeError("未收到有效的 LoRA 梯度")
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            dist.all_reduce(local_sum)
            return dict(loss=local_sum.item()/total_tokens, grad_norm=norm, lr=lr,
                        tokens=total_tokens, scale=scaler.get_scale())
        scaler.update(new_scale=scaler.get_scale()/2)
        say("溢出，两卡同时降低缩放并重算", scaler.get_scale())
    raise FloatingPointError("连续 5 次梯度非有限，训练已中止")

def smoke_test():
    switch(True)
    initial = snapshot()
    opt, scaler = make_optimizer()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    # 第一次测试最长输入，第二次使用单卡性能测试计时的同一组样本。
    longest = sorted(range(len(samples)), key=lambda i:-len(samples[i][0]))[:GROUP]
    order = list(range(len(samples)))
    random.Random(SEED+1).shuffle(order)
    try:
        for step, ids in enumerate([longest, order[:GROUP]], 1):
            seen = gather(ids[PROC::WORLD])
            assert sorted(seen[0]+seen[1]) == sorted(ids) and len(set(ids)) == GROUP
            dist.barrier()
            tick = perf_counter()
            say(f"双卡试训 {step}/2 · 每卡 {len(ids)//WORLD} 条，首次编译可能较慢")
            row = update(ids, opt, scaler, lr_for(step))
            torch.cuda.synchronize(DEVICE)
            seconds = max(gather(perf_counter()-tick))
            sync_adapters(check_only=True)
            peaks = gather(round(torch.cuda.max_memory_allocated(DEVICE)/2**30, 2))
            say(f"loss {row['loss']:.5f} · 梯度 {row['grad_norm']:.4f} · "
                f"{seconds:.1f}s · {len(ids)/seconds:.3f} 条/秒 · 各卡峰值 {peaks} GiB")
            if step == 2:
                say(f"相对单卡同组 32.1 秒的速度比约 {32.1/seconds:.2f}×，仅供估时。")
        if not unanimous(any(not torch.equal(v,initial[k]) for k,v in snapshot().items())):
            raise RuntimeError("LoRA 参数未更新")
    finally:
        opt.zero_grad(set_to_none=True)
        restore(initial)
    assert unanimous(all(torch.equal(v,initial[k]) for k,v in snapshot().items()))
    say("双卡试训通过，已确认两卡 LoRA 一致并恢复试训前的权重。")
```

## 5　生成与基线指标

复用 01 的固定模板、贪心解码、输出长度、JSON 解析和配对行号。验证时按原始行号分配，不补齐重复样本。

```{code-cell}
%%writefile /kaggle/temp/memorycritic-ddp-src/part4.py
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
    tn = sum(p == g == "SKIP" for p,g in zip(preds,labels))
    f1_skip = 2*tn/(preds.count("SKIP")+labels.count("SKIP"))
    metrics.update(recall_skip=tn/labels.count("SKIP"), f1_skip=f1_skip,
                   macro_f1=(f1_skip+metrics["f1_add"])/2,
                   balanced_accuracy=(tn/labels.count("SKIP")+metrics["recall_add"])/2)
    return metrics

assert score({i: {"pred": g} for i,g in enumerate(gold,1)}, gold)["flip"]["accuracy"] == 1
assert score({i: {"pred": "SKIP"} for i in range(1,240)}, gold)["flip"]["accuracy"] == 0

# 使用已核验的 01 基线包统计值，无需另传基线 ZIP。
BASELINE = {
  "n": 239,
  "accuracy": 0.4309623430962343,
  "all_skip_accuracy": 0.5774058577405857,
  "precision_add": 0.42616033755274263,
  "recall_add": 1,
  "f1_add": 0.5976331360946746,
  "valid_json_decision_rate": 1,
  "prediction_counts": {
    "ADD": 237,
    "SKIP": 2
  },
  "flip": {
    "both_correct": 0,
    "pairs": 30,
    "accuracy": 0
  },
  "stable": {
    "both_correct": 31,
    "pairs": 59,
    "accuracy": 0.5254237288135594
  },
  "recall_skip": 0.014492753623188406,
  "f1_skip": 0.02857142857142857,
  "macro_f1": 0.3131022823330516,
  "balanced_accuracy": 0.5072463768115942
}
def rank_key(result):
    m = result["metrics"]
    return (m["macro_f1"], m["flip"]["accuracy"], m["stable"]["accuracy"])

def comparison(metrics):
    print("指标                       01 基线     当前轮       变化")
    for name in ("accuracy", "macro_f1", "precision_add", "recall_add", "recall_skip",
                 "flip", "stable", "valid_json_decision_rate"):
        def get(s):
            return s[name]["accuracy"] if name in ("flip", "stable") else s[name]
        a, b = get(BASELINE), get(metrics)
        print(f"{name:25} {a:7.2%}    {b:7.2%}    {(b-a)*100:+6.2f} pp")
    print("预测分布", metrics["prediction_counts"])
```

## 6　双卡验证、恢复与导出

只有主进程写文件。每 10 次训练更新、每轮训练结束、验证中每完成 24 条以及每轮验证结束保存双卡断点。若中断，只重跑第 7 节即可恢复；新会话需重新挂载自己的双卡断点。单卡版检查点与此版本分开保存。

```{code-cell}
%%writefile /kaggle/temp/memorycritic-ddp-src/part5.py
RUN_NAME = os.environ.get("MC_RUN","memorycritic-ddp")
RESUME_FROM = os.environ.get("MC_RESUME") or None
CHECKPOINT = OUTPUT / f"{RUN_NAME}-resume.pt"
OUT = OUTPUT / f"{RUN_NAME}-qlora"
SPEC = dict(schema=2, world_size=WORLD, strategy='DDP', model=MODEL_ID, revision=REVISION, train_sha=TRAIN_SHA,
            validation_sha=VAL_SHA, seed=SEED, epochs=EPOCHS, micro_batch=MICRO_BATCH,
            accumulation=ACCUM, max_length=MAX_LENGTH, lr=LR, warmup=WARMUP,
            r=RANK, alpha=ALPHA, dropout=DROPOUT, targets=TARGETS,
            kda_train=training_kda.__name__, kda_inference="fused_recurrent",
            quantization="double NF4 / fp16", enable_thinking=False,
            do_sample=False, max_new_tokens=MAX_NEW, versions=versions,
            optimizer="AdamW", weight_decay=0.01, max_grad_norm=1.0, schedule="cosine",
            gpu=torch.cuda.get_device_name(DEVICE))

def save_checkpoint(state, opt, scaler):
    # 每卡 dropout 用各自的随机数状态。适配器和优化器已同步，只保存进程 0 的一份。
    rng = gather((torch.get_rng_state(), torch.cuda.get_rng_state(DEVICE)))
    if MAIN:
        tmp = CHECKPOINT.with_suffix(".tmp")
        torch.save(dict(spec=SPEC, state=state, weights=snapshot(),
                        optimizer=opt.state_dict(), scaler=scaler.state_dict(), rng=rng), tmp)
        tmp.replace(CHECKPOINT)
    dist.barrier()

def begin(opt, scaler):
    path = CHECKPOINT if CHECKPOINT.is_file() else RESUME_FROM
    assert len(set(gather(str(path)))) == 1
    if not path:
        if OUT.exists():
            raise FileExistsError("已有同名结果，请改 RUN_NAME 或挂载配套的双卡断点。")
        torch.manual_seed(SEED + PROC)
        state = dict(step=0, logs=[], results=[], partial=[], best=None)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["spec"] != SPEC:
            keys = sorted(k for k in SPEC if ck["spec"].get(k) != SPEC[k])
            raise ValueError(f"只支持同配置双卡断点。以下字段有差异 {keys}")
        state = ck["state"]
        restore(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        cpu_rng, gpu_rng = ck["rng"][PROC]
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng, DEVICE)
        say("已恢复双卡断点", path, "更新", state["step"], "已评测", len(state["results"]), "轮")
    sync_adapters(check_only=True)
    save_checkpoint(state, opt, scaler)
    return state

def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def export_main(state):
    best = max(state["results"], key=rank_key)
    OUT.mkdir(parents=True, exist_ok=True)
    current = snapshot()
    try:
        restore(state["best"])
        model.save_pretrained(OUT / "adapter", safe_serialization=True, save_embedding_layers=False)
    finally:
        restore(current)
    assert (OUT / "adapter/adapter_model.safetensors").stat().st_size > 0
    write_json("run.json", dict(**SPEC, best_epoch=best["epoch"], criterion="macro_f1, flip, stable"))
    write_json("baseline.json", BASELINE)
    write_json("metrics.json", best["metrics"])
    write_json("training_log.json", state["logs"])
    for result in state["results"]:
        prefix = f"epoch-{result['epoch']}"
        write_json(prefix+"-metrics.json", result["metrics"])
        with (OUT / (prefix+"-predictions.jsonl")).open("w", encoding="utf-8") as f:
            for row in result["predictions"]:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
    temp_zip = Path(shutil.make_archive(str(OUT)+"-tmp", "zip", root_dir=OUT))
    package = temp_zip.replace(OUT.with_suffix(".zip"))
    print("最佳轮次", best["epoch"], "结果包", package, "断点", CHECKPOINT)

def export(state):
    if MAIN:
        export_main(state)
    dist.barrier()

def validate(state, opt, scaler):
    # 各自调用推理模型，不通过 DDP forward。允许进程 0 最后一组多处理一条。
    switch(False)
    rows = state["partial"]
    assert [r["line"] for r in rows] == list(range(1, len(rows)+1))
    for offset in range(len(rows), len(gold), 24):
        end = min(offset+24, len(gold))
        local_rows = [run_line(i+1) for i in range(offset+PROC, end, WORLD)]
        merged = sorted((r for group in gather(local_rows) for r in group),key=lambda r:r["line"])
        assert [r["line"] for r in merged] == list(range(offset+1,end+1))
        rows.extend(merged)
        say(f"双卡验证 {end}/{len(gold)}")
        if end < len(gold):
            save_checkpoint(state, opt, scaler)
    return score({r["line"]:r for r in rows}, gold)

def train_and_validate():
    opt, scaler = make_optimizer()
    state = begin(opt, scaler)
    for epoch in range(len(state["results"])+1, EPOCHS+1):
        switch(True)
        order = list(range(len(samples)))
        random.Random(SEED+epoch).shuffle(order)
        assert len(set(gather(hashlib.sha256(json.dumps(order).encode()).hexdigest()))) == 1
        start = state["step"] - (epoch-1)*STEPS_PER_EPOCH
        assert 0 <= start <= STEPS_PER_EPOCH
        for j in range(start, STEPS_PER_EPOCH):
            ids = order[j*GROUP:(j+1)*GROUP]
            step = state["step"]+1
            tick = perf_counter()
            stats = update(ids, opt, scaler, lr_for(step))
            state["step"] = step
            elapsed = perf_counter()-tick
            state["logs"].append(dict(step=step, epoch=epoch, batch=len(ids),
                                      seconds=elapsed, **stats))
            say(f"训练 {epoch}/{EPOCHS} · {j+1:02d}/{STEPS_PER_EPOCH} · 每卡 {len(ids)//WORLD} 条"
                f" · loss {stats['loss']:.5f} · lr {stats['lr']:.2g} · {elapsed:.1f}s")
            if step % SAVE_EVERY == 0 or j == STEPS_PER_EPOCH-1:
                save_checkpoint(state, opt, scaler)
        logs = [r for r in state["logs"] if r["epoch"]==epoch]
        assert sum(r["batch"] for r in logs) == len(samples)
        avg = sum(r["loss"]*r["tokens"] for r in logs)/sum(r["tokens"] for r in logs)
        sync_adapters(check_only=True)
        say(f"第 {epoch} 轮平均训练损失 {avg:.5f}")
        metrics = validate(state, opt, scaler)
        result = dict(epoch=epoch, metrics=metrics, predictions=state["partial"])
        if not state["results"] or rank_key(result)>max(map(rank_key,state["results"])):
            state["best"] = snapshot()
        state["results"].append(result)
        state["partial"] = []
        save_checkpoint(state, opt, scaler)
        if MAIN:
            comparison(metrics)
        if epoch < EPOCHS:
            export(state)
    export(state)
    if MAIN:
        print("训练完成，最佳验证表现")
        comparison(max(state["results"],key=rank_key)["metrics"])

if __name__ == "__main__":
    try:
        ddp = wrap_model()
        torch.manual_seed(SEED+PROC)
        smoke_test()
        gc.collect()
        torch.cuda.empty_cache()
        if os.environ.get("MC_FULL") == "1":
            train_and_validate()
        else:
            say("仅试训模式，未启动正式训练。")
    finally:
        dist.destroy_process_group()
```

## 7　启动 torchrun

两个 GPU 进程启动后会打印显卡绑定信息，接着只由主进程打印进度。第一次编译可能较慢。若使用同一目录重跑，会自动续接对应实验名下的双卡断点。想从头开始请设置新的 `RUN_NAME`。

```{code-cell}
script = OUTPUT / "train_memorycritic_ddp.py"
source_code = "\n\n".join((PARTS / f"part{i}.py").read_text(encoding="utf-8") for i in range(1,6))
compile(source_code, str(script), "exec")
script.write_text(source_code, encoding="utf-8")
env = dict(os.environ, MC_FOLDER=str(folder), MC_RUN=RUN_NAME, MC_RESUME=str(RESUME_FROM),
           MC_BATCH=str(PER_GPU), MC_FULL=str(int(RUN_FULL)), OMP_NUM_THREADS="1",
           PYTHONUNBUFFERED="1", NCCL_DEBUG="WARN", NCCL_IB_DISABLE="1")
env.setdefault("NCCL_P2P_DISABLE", "1")  # 单机双 T4，使用主机共享内存通信
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
       "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0", str(script)]
print("启动双卡。若中断，已写入 working 的断点可用于续训。", flush=True)
import signal
log_path = OUTPUT / f"{RUN_NAME}.log"
with log_path.open("a", encoding="utf-8") as log:
    process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", bufsize=1, start_new_session=True)
    try:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
        raise
if code:
    raise RuntimeError(f"双卡进程退出码 {code}。请查看上方最早的异常及日志 {log_path}")
if RUN_FULL:
    for path in (OUTPUT/f"{RUN_NAME}-qlora.zip", OUTPUT/f"{RUN_NAME}-resume.pt"):
        assert path.is_file() and path.stat().st_size > 0
        print("请下载", path)
else:
    print("试训完成。正式训练可在第 7 节开头加 RUN_FULL = True 后单独重跑第 7 节。")
```

**结束会话前下载** `memorycritic-ddp-qlora.zip` 与 `memorycritic-ddp-resume.pt`。ZIP 包含最佳适配器、原始基线统计、每轮预测和训练日志。若需排查运行问题，可保存 `memorycritic-ddp.log`。数据来自 [LoCoMo](https://github.com/snap-research/locomo) 的派生标注，使用范围与来源见输入包 NOTICE.txt。
