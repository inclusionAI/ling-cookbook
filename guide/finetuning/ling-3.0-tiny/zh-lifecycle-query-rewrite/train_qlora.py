# /// script
# requires-python = ">=3.10"
# dependencies = ["loguru==0.7.3", "typer==0.20.0"]
# ///
"""Single-GPU QLoRA for standalone Chinese lifecycle queries."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import typer
from loguru import logger

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "Ling-3.0-tiny"
MODEL_REVISION = "0a9ee734a409577fa0cff0ff48b48df008e7d8d4"
APP = typer.Typer(pretty_exceptions_enable=False)
SYSTEM_PROMPT = (
    "你负责把中文多轮对话的最后一个追问改写成可单独用于检索的查询。"
    "保留对话给出的软件名、版本、时间范围和所问的生命周期事件。"
    "只输出一条查询，不回答问题，不补写对话未提供的事实。"
)
TARGETS = (
    r".*\.attention\."
    r"(?:q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|dense)"
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def messages(row):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            *row["history"], {"role": "user", "content": row["follow_up"]}]


def prompt_ids(tokenizer, row):
    return tokenizer.apply_chat_template(
        messages(row), tokenize=True, add_generation_prompt=True, enable_thinking=False
    )


def tokenize_pair(tokenizer, row, max_length):
    prompt = prompt_ids(tokenizer, row)
    completion = tokenizer.encode(row["rewrite"], add_special_tokens=False)
    ids = prompt + completion + [tokenizer.eos_token_id]
    if not prompt or not completion or len(ids) > max_length:
        raise ValueError(f"Training record {row['id']} has invalid token length {len(ids)}")
    return ids, [-100] * len(prompt) + completion + [tokenizer.eos_token_id]


def record(log_path, **metrics):
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(
            {"time": datetime.now().astimezone().isoformat(timespec="seconds"), **metrics},
            ensure_ascii=False, sort_keys=True,
        ) + "\n")


def setup_gpu(expected_uuid):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_uuid:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must select the configured physical GPU by UUID")

    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected exactly one visible CUDA device with BF16 support")
    return torch


def load_base(model_path=MODEL):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    role_end = tokenizer.convert_tokens_to_ids("<|role_end|>")
    if tokenizer.eos_token_id != role_end:
        raise ValueError(f"Model chat EOS {role_end} differs from tokenizer EOS {tokenizer.eos_token_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model.config.use_cache = False
    if not model.is_loaded_in_4bit:
        raise RuntimeError("Expected a 4-bit NF4 model")
    return model, tokenizer


def save_adapter(model, path):
    partial = path.with_name(path.name + ".partial")
    model.save_pretrained(partial, safe_serialization=True)
    partial.rename(path)


def reload_check(model, path):
    import torch
    from peft import get_peft_model_state_dict

    expected = {name: tensor.detach().cpu().clone()
                for name, tensor in get_peft_model_state_dict(model).items()}
    model.load_adapter(str(path), adapter_name="reload_check", is_trainable=False)
    restored = get_peft_model_state_dict(model, adapter_name="reload_check")
    if expected.keys() != restored.keys() or any(
        not torch.equal(expected[name], tensor.detach().cpu()) for name, tensor in restored.items()
    ):
        raise RuntimeError("Adapter changed across save and reload")


@APP.command()
def train(config: Path = typer.Option(..., exists=True, dir_okay=False),
          run_dir: Path = typer.Option(..., file_okay=False),
          model_dir: Path = typer.Option(MODEL, "--model", exists=True, file_okay=False),
          data_dir: Path = typer.Option(ROOT / "data", exists=True, file_okay=False)):
    """Train with a frozen data snapshot and save adapter checkpoints."""
    logger.remove()
    logger.add(sys.stdout, format="{time:YYYY-MM-DD HH:mm:ss} {level} {message}")
    settings = json.loads(config.read_text(encoding="utf-8"))
    selected_device = settings.get("gpu_uuid") or os.environ.get("CUDA_VISIBLE_DEVICES", "")
    torch = setup_gpu(selected_device)

    import bitsandbytes
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(settings["seed"])
    random.seed(settings["seed"])
    source = data_dir / "train.jsonl"
    data_manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf-8"))
    train_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if data_manifest["sha256"]["train.jsonl"] != train_digest:
        raise ValueError("Training data changed after the split was frozen")
    examples = read_jsonl(source)
    if settings["mode"] == "smoke":
        examples = examples[:settings["gradient_accumulation"] * 2]

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir()
    metrics_file = run_dir / "metrics.jsonl"
    runtime = {lib: version(lib) for lib in (
        "torch", "triton", "transformers", "peft", "bitsandbytes",
        "fla-core", "accelerate", "loguru", "typer",
    )}
    metadata = {
        **settings, "model_revision": MODEL_REVISION, "model_path": str(model_dir.resolve()),
        "cuda_visible_devices": selected_device,
        "train_data_sha256": train_digest, "runtime": runtime,
        "python": sys.version.split()[0], "cuda": torch.version.cuda,
        "targets": TARGETS, "system_prompt": SYSTEM_PROMPT,
        "quantization": {"bits": 4, "type": "nf4", "double_quantization": True, "compute": "bfloat16"},
    }
    (run_dir / "config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("{} pid={} gpu={} uuid={} examples={} runtime={}", settings["mode"],
                os.getpid(), torch.cuda.get_device_name(), selected_device, len(examples), runtime)
    record(metrics_file, event="initializing", examples=len(examples))

    model, tokenizer = load_base(model_dir)
    pairs = [tokenize_pair(tokenizer, row, settings["max_length"]) for row in examples]
    targets = [name for name, module in model.named_modules()
               if re.fullmatch(TARGETS, name) and isinstance(module, bitsandbytes.nn.Linear4bit)]
    covered_layers = {name.rsplit(".attention.", 1)[0] for name in targets}
    if len(covered_layers) != model.config.num_hidden_layers:
        raise RuntimeError(f"Missing quantized attention targets: {len(covered_layers)} layers covered")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", target_modules=TARGETS, r=settings["rank"],
        lora_alpha=settings["alpha"], lora_dropout=settings["dropout"], bias="none",
    ))
    names_and_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not names_and_params or any(".lora_" not in name for name, _ in names_and_params):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    parameters = [parameter for _, parameter in names_and_params]
    track = [p for name, p in names_and_params if ".lora_B." in name]
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"], weight_decay=0.0)
    accumulation = settings["gradient_accumulation"]
    steps_total = settings["epochs"] * math.ceil(len(pairs) / accumulation)
    logger.info("model_ready targets={} trainable_parameters={} max_tokens={} total_steps={}",
                len(targets), sum(p.numel() for p in parameters), max(len(ids) for ids, _ in pairs), steps_total)
    record(metrics_file, event="model_ready", total_steps=steps_total, targets=len(targets),
           trainable_parameters=sum(p.numel() for p in parameters))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    started = time.monotonic()

    for epoch in range(settings["epochs"]):
        indices = list(range(len(pairs)))
        random.Random(settings["seed"] + epoch).shuffle(indices)
        for offset in range(0, len(indices), accumulation):
            group = indices[offset:offset + accumulation]
            group_loss = 0.0
            for index in group:
                ids, labels = pairs[index]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = model(
                        input_ids=torch.tensor([ids], device="cuda"),
                        labels=torch.tensor([labels], device="cuda"),
                        use_cache=False,
                    ).loss
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite loss on example {examples[index]['id']}")
                (loss / len(group)).backward()
                group_loss += value / len(group)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1:
                delta = torch.stack([p.detach().abs().max() for p in track]).max().item()
                if delta <= 0 or not math.isfinite(delta):
                    raise RuntimeError("First optimizer step did not update a LoRA B weight")
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            record(metrics_file, event="optimizer_step", step=step, epoch=epoch + 1,
                   loss=group_loss, grad_norm=grad_norm.item(), peak_gib=peak_gib,
                   seconds=round(time.monotonic() - started, 3),
                   **({"lora_b_first_step_max_abs": delta} if step == 1 else {}))
            logger.info("optimizer_step={} epoch={} loss={:.5f} grad_norm={:.5f} peak_gib={:.2f}",
                        step, epoch + 1, group_loss, grad_norm.item(), peak_gib)
            if step % settings["checkpoint_steps"] == 0:
                save_adapter(model, checkpoints / f"step-{step:04d}")
    final = checkpoints / "final"
    save_adapter(model, final)
    if settings["mode"] == "smoke":
        reload_check(model, final)
        record(metrics_file, event="adapter_reloaded", path=str(final))
        logger.info("adapter_reloaded {}", final)
    record(metrics_file, event="complete", steps=step, path=str(final))
    logger.info("complete steps={} adapter={}", step, final)


if __name__ == "__main__":
    APP()
