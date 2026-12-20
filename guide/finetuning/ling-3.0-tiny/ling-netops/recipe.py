"""Run from the recipe directory. No GPU dependencies for data generation or reports."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

from netops import GROUPS, cases, compact, episode, summary, turn_score

CFG = json.loads(Path("config.json").read_text(encoding="utf8"))
RUN = Path("runs")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def build(teacher_file=None):
    data = Path("data")
    data.mkdir(exist_ok=True)
    manifest = {}
    for split in GROUPS:
        if split == "train" and teacher_file:
            from teacher import mix
            rows, manifest["teacher"] = mix(teacher_file)
        else:
            rows = [episode(c) for c in cases(split)]
        stats = summary(rows)
        if stats["success"] != 1 or stats["counts"].get("repeat", 0):
            raise ValueError("invalid reference traces")
        path = data / f"{split}.jsonl"
        # Only the conversational record is serialized, no simulator state.
        path.write_text("".join(compact({"messages": r["messages"]}) + "\n"
                                for r in rows), encoding="utf8")
        manifest[split] = dict(n=len(rows), calls=stats["counts"]["calls"],
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save(data / "manifest.json", manifest)
    print(manifest)


def download():
    from huggingface_hub import snapshot_download
    folder = snapshot_download(CFG["model"], revision=CFG["revision"], max_workers=3,
                               allow_patterns=["*.json", "*.jinja", "*.py", "*.safetensors"])
    print("Snapshot", folder)


def load_model(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("This recipe targets an Ampere or newer NVIDIA GPU with BF16.")
    opts = dict(revision=CFG["revision"], trust_remote_code=True, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(CFG["model"], **opts)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        CFG["model"], **opts, device_map={"": 0}, quantization_config=quant,
        attn_implementation="eager", dtype=torch.bfloat16)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return tok, model.eval()


def render(tok, messages, generation):
    return tok.apply_chat_template(messages, tokenize=False, enable_thinking=False,
                                   add_generation_prompt=generation)


def encode(tok, messages):
    """Mask headers, ticket, tools and observations. Supervise each action and its EOS."""
    ids, labels = [], []
    rendered = ""
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix = render(tok, messages[:i], True)
        full = render(tok, messages[:i + 1], False)
        if not prefix.startswith(rendered) or not full.startswith(prefix):
            raise ValueError("chat template changed at an assistant boundary")
        context = tok.encode(prefix[len(rendered):], add_special_tokens=False)
        target = tok.encode(full[len(prefix):], add_special_tokens=False)
        if not target or target[-1] != tok.eos_token_id:
            raise ValueError("assistant EOS missing")
        ids.extend(context + target)
        labels.extend([-100] * len(context) + target)
        rendered = full
    if not 64 < len(ids) <= CFG["max_length"] or messages[-1]["role"] != "assistant":
        raise ValueError(f"invalid trajectory length or termination: {len(ids)}")
    return ids, labels


def forward_loss(torch, model, sample):
    x, y = sample
    ids = torch.tensor([x], device="cuda")
    target = torch.tensor([y], device="cuda")
    return model(input_ids=ids, attention_mask=torch.ones_like(ids),
                 labels=target, use_cache=False).loss


def train(smoke=False):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    out = RUN / ("smoke" if smoke else "train")
    if not smoke and (out / "complete.json").exists():
        adapter_path()
        print("Reusing completed run. Archive runs/ for fresh training.")
        return
    if not smoke and (out / "log.jsonl").exists():
        raise FileExistsError("Incomplete training. Move runs/train aside before retraining.")
    set_seed(CFG["seed"])
    tok, base = load_model()
    base.config.use_cache = False
    base.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(task_type="CAUSAL_LM", r=CFG["rank"], lora_alpha=CFG["alpha"],
                      target_modules=CFG["targets"], lora_dropout=CFG["dropout"], bias="none")
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()
    params = []
    for key, param in model.named_parameters():
        if param.requires_grad:
            if "lora_" not in key:
                raise ValueError(f"Unexpected trainable tensor {key}")
            param.data = param.data.float()
            params.append(param)
    if not params:
        raise ValueError("No trainable LoRA matrices")

    def dataset(split):
        path = Path("data") / f"{split}.jsonl"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != load_json(Path("data/manifest.json"))[split]["sha256"]:
            raise ValueError("Data changed. Rebuild or verify the manifest.")
        return [encode(tok, json.loads(line)["messages"])
                for line in path.read_text(encoding="utf8").splitlines()]
    records = dataset("train")
    dev = dataset("dev")
    if smoke:
        records = [max(records, key=lambda item: len(item[0]))]
        dev = dev[:1]
    print("train/dev", len(records), len(dev), "max tokens", max(len(x) for x, _ in records))
    accum = CFG["accumulation"]
    opt = torch.optim.AdamW(params, lr=CFG["lr"])
    best, step = float("inf"), 0
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    save(out / "config.json", CFG)
    (out / "training_source.txt").write_text(source_hash(), encoding="utf8")
    save(out / "manifest.json", load_json(Path("data/manifest.json")))
    for epoch in range(1, (1 if smoke else CFG["epochs"]) + 1):
        model.train()
        random.shuffle(records)
        for i in range(0, len(records), accum):
            batch = records[i:i + accum]
            opt.zero_grad(set_to_none=True)
            value = 0.0
            for record in batch:
                loss = forward_loss(torch, model, record) / len(batch)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError("nonfinite loss")
                loss.backward()
                value += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 0 and norm.item() == 0:
                raise RuntimeError("first LoRA gradient was zero")
            opt.step()
            step += 1
            row = dict(step=step, epoch=epoch, loss=value, grad_norm=norm.item(),
                       seconds=round(time.monotonic() - start, 2),
                       peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
            with (out / "log.jsonl").open("a", encoding="utf8") as f:
                print(compact(row), file=f)
            if step == 1 or step % 5 == 0:
                print(row, flush=True)
        model.eval()
        with torch.no_grad():
            val = sum(forward_loss(torch, model, x).item() for x in dev) / len(dev)
        if not math.isfinite(val):
            raise FloatingPointError("nonfinite validation loss")
        print("dev trajectory-mean assistant loss", val, flush=True)
        if val < best:
            best = val
            model.save_pretrained(out / "adapter")
            save(out / "best.json", dict(epoch=epoch, dev_loss=val))
    save(out / "complete.json", dict(steps=step, best_dev_loss=best))


def generator(tok, model):
    import torch
    cache = {}

    @torch.no_grad()
    def generate(history):
        prompt = render(tok, history, True)
        if prompt in cache:
            return cache[prompt]
        ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        n = ids.shape[1]
        if n + CFG["max_new_tokens"] > CFG["max_length"]:
            return "{}"
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             do_sample=False, num_beams=1, max_new_tokens=CFG["max_new_tokens"],
                             use_cache=CFG["use_cache"], pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
        generated = out[0, n:].tolist()
        if generated and generated[-1] == tok.eos_token_id:
            generated.pop()
        raw = tok.decode(generated, skip_special_tokens=False).strip()
        cache[prompt] = raw
        return raw
    return generate


def adapter_path():
    train_dir = RUN / "train"
    if not (train_dir / "complete.json").exists():
        raise ValueError("No completed training run.")
    if (train_dir / "training_source.txt").read_text(encoding="utf8") != source_hash():
        raise ValueError("Training source changed. Use matching code and settings.")
    if load_json(train_dir / "config.json") != CFG:
        raise ValueError("Restore training config before evaluation.")
    if load_json(train_dir / "manifest.json") != load_json(Path("data/manifest.json")):
        raise ValueError("Dataset differs from training manifest.")
    return train_dir / "adapter"


def source_hash():
    h = hashlib.sha256()
    for name in ("recipe.py", "config.json", "netops.py", "requirements.txt"):
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def evaluate(tuned, split, groups, demo=False):
    from transformers import set_seed
    set_seed(CFG["seed"])
    adapter = adapter_path() if tuned else None
    selected = list(cases(split))[:groups * 8]
    if demo:
        tok, model = load_model(adapter)
        policy = generator(tok, model)
        for case in selected[:2]:
            print(json.dumps(episode(case, policy, CFG["budget"]), ensure_ascii=False, indent=2))
        return
    root = RUN / f"{split}-{groups}" / ("tuned" if tuned else "base")
    fingerprint = hashlib.sha256(source_hash().encode())
    sources = []
    if adapter:
        sources.extend([adapter / "adapter_model.safetensors", adapter / "adapter_config.json"])
    for source in sources:
        fingerprint.update(source.read_bytes())
    meta = dict(split=split, n=len(selected), source=source_hash(),
                fingerprint=fingerprint.hexdigest(), config=CFG)
    signature = root / "signature.json"
    if signature.exists() and load_json(signature) != meta:
        raise ValueError(f"Archive {root} before changing evaluation settings.")
    save(signature, meta)
    turns = Counter()
    results = []
    policy = None
    for i, case in enumerate(selected):
        path = root / "traces" / f"{i:04}.json"
        if not path.exists():
            if policy is None:
                tok, model = load_model(adapter)
                policy = generator(tok, model)
            rollout = episode(case, policy, CFG["budget"])
            counts = turn_score(episode(case), policy)
            save(path, dict(rollout=rollout, gold_prefix=counts))
        record = load_json(path)
        results.append(record["rollout"])
        turns.update(record["gold_prefix"])
        print(i + 1, "/", len(selected), results[-1]["outcome"], flush=True)
    stats = summary(results)
    stats.update(tool_accuracy=turns["tool_correct"] / turns["turns"],
                 exact_call=turns["exact"] / turns["turns"],
                 argument_accuracy=(turns["exact"] / turns["tool_correct"]
                                    if turns["tool_correct"] else None),
                 gold_prefix=dict(turns))
    save(root / "metrics.json", stats)
    print(stats)


def report(split, groups):
    root = RUN / f"{split}-{groups}"
    items = [load_json(root / key / "metrics.json") for key in ("base", "tuned")]
    signatures = [load_json(root / key / "signature.json") for key in ("base", "tuned")]
    if any(s["config"] != CFG or s["n"] != groups * 8 or s["source"] != source_hash()
           for s in signatures):
        raise ValueError("Incompatible evaluation runs")
    lines = [f"## {split}, n={items[0]['n']}", "", "| Metric | Base NF4 | NF4 + LoRA |",
             "|---|---:|---:|"]
    for key in ("success", "pair_success", "tool_accuracy", "argument_accuracy",
                "exact_call", "valid_rate", "mean_calls_success"):
        fmt = ".2f" if key == "mean_calls_success" else ".2%"
        vals = ["n/a" if m[key] is None else format(m[key], fmt) for m in items]
        lines.append(f"| {key} | {vals[0]} | {vals[1]} |")
    text = "\n".join(lines) + "\n"
    (root / "comparison.md").write_text(text, encoding="utf8")
    print(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "download", "smoke", "train",
                                         "demo", "eval", "report"])
    parser.add_argument("--teacher-file", help="Optional verified action bundle for build only")
    parser.add_argument("--tuned", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--groups", type=int)
    args = parser.parse_args()
    groups = GROUPS[args.split] if args.groups is None else args.groups
    if not 1 <= groups <= GROUPS[args.split]:
        parser.error("choose a positive number of complete eight-case groups within the split")
    if args.teacher_file and args.mode != "build":
        parser.error("--teacher-file applies only to build")
    if args.mode == "build":
        build(args.teacher_file)
    elif args.mode == "download":
        download()
    elif args.mode in ("smoke", "train"):
        train(smoke=args.mode == "smoke")
    elif args.mode == "report":
        report(args.split, groups)
    else:
        evaluate(args.tuned, args.split, groups, args.mode == "demo")


if __name__ == "__main__":
    main()
