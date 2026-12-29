"""Local, fixed-revision Ling-3.0-tiny. Freeze the prefix upstream of the final MLA output."""

from __future__ import annotations

import contextlib
import json
import subprocess
import threading
import time
from importlib import metadata
from pathlib import Path

from corpus import sha

REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
TARGET = "model.layers.23.attention.dense"
ROOT = Path(__file__).resolve().parent


def gpu():
    cmd = ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
    free, util = map(
        int, subprocess.check_output(cmd, text=True, timeout=8).strip().splitlines()[0].split(",")
    )
    return free, util


class Guard:
    def __init__(self, minimum=10700):
        for index in range(3):
            if index:
                time.sleep(4)
            free, busy = gpu()
            print("Start probe, free MiB, busy %", free, busy, flush=True)
            if busy > 18 or free < minimum:
                raise SystemExit("GPU_BUSY")
        self.time = 0
        self.initial = free

    def watch(self, force=False):
        if not force and time.monotonic() - self.time < 3:
            return
        import torch

        free, util = gpu()
        own = torch.cuda.memory_reserved() / 2**20
        if free < 1100 or (free + own < self.initial - 2000):
            print("Yielding GPU. Free MiB", free, "own reserved MiB", int(own), flush=True)
            raise SystemExit("GPU_YIELD")
        self.time = time.monotonic()

    @contextlib.contextmanager
    def during_load(self):
        # Loading many little experts may take longer than a batch. Interrupt only this Python process.
        import _thread

        finished = threading.Event()

        def monitor():
            while not finished.wait(3):
                try:
                    self.watch(force=True)
                except (Exception, SystemExit) as reason:
                    print("GPU_YIELD during model load", reason, flush=True)
                    _thread.interrupt_main()
                    return

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            yield
        finally:
            finished.set()
            thread.join(timeout=10)


def verify(model, full=False):
    manifest = json.loads((ROOT / "model_files.json").read_text("utf-8"))
    for name, d in manifest.items():
        f = Path(model) / name
        if not f.is_file() or f.stat().st_size != d["bytes"]:
            raise ValueError("Missing/malformed file " + name)
        if (full or not name.endswith(".safetensors")) and sha(f) != d["sha256"]:
            raise ValueError("Hash failed: " + name)


def identity():
    return dict(
        revision=REVISION,
        classes=["A", "B"],
        quantization="NF4-double-bf16",
        target=TARGET,
        versions={
            k: metadata.version(k)
            for k in (
                "torch",
                "triton",
                "transformers",
                "bitsandbytes",
                "peft",
                "accelerate",
                "fla-core",
                "flash-linear-attention",
            )
        },
    )


def load_model(folder, guard):
    verify(folder)
    from unittest.mock import patch

    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, modeling_utils

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    print(
        "GPU",
        torch.cuda.get_device_name(),
        torch.cuda.get_device_capability(),
        torch.version.cuda,
        flush=True,
    )
    torch.set_num_threads(2)
    guard.watch(force=True)
    cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    start = time.monotonic()
    # 4.57.6 may pin a large warm-up allocation for the whole run. Skip only the
    # optional allocator warm-up while constructing this model in this process.
    # The weight loader, dtype casts and NF4 quantizer are left untouched.
    with guard.during_load(), patch.object(
        modeling_utils, "caching_allocator_warmup", lambda *args, **kwargs: None
    ):
        model = AutoModelForCausalLM.from_pretrained(
            str(Path(folder).resolve()),
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="eager",
            quantization_config=cfg,
            low_cpu_mem_usage=True,
        )
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False
    # Return the temporary allocator blocks from loading and quantization to the driver.
    torch.cuda.empty_cache()
    if len(model.model.layers) != 24 or model.model.layers[-1].attention_layer_type != "attention":
        raise ValueError("Unexpected backbone")
    guard.watch(force=True)
    print(
        "Loaded in %.1fs, reserved MiB %.1f, allocated MiB %.1f"
        % (
            time.monotonic() - start,
            torch.cuda.memory_reserved() / 2**20,
            torch.cuda.memory_allocated() / 2**20,
        ),
        flush=True,
    )
    return model


def head(model):
    """The only two legal single-token continuations are A and B."""
    return model.lm_head.weight.detach()[[32, 33]].float()


def projection_last(model, inputs, lengths, need_cache=True):
    import torch

    layer = model.model.layers[-1]
    idx = torch.arange(len(lengths), device=inputs.device)
    end = torch.as_tensor(lengths, device=inputs.device) - 1
    storage = {}
    hooks = []

    def capture(name):
        def hook(module, args):
            storage[name] = args[0][idx, end].detach().contiguous()

        return hook

    if need_cache:
        hooks.append(layer.register_forward_pre_hook(capture("residual")))
        hooks.append(layer.attention.dense.register_forward_pre_hook(capture("pre_dense")))
    try:
        with torch.no_grad():
            # Right padding occurs after every retained position, never before it.
            # The frozen network is causal and cannot attend to suffix tokens.
            hs = model.model(input_ids=inputs, use_cache=False, return_dict=True).last_hidden_state[
                idx, end
            ]
            storage["logits"] = hs.float() @ head(model).T
    finally:
        for hook in hooks:
            hook.remove()
    if not torch.isfinite(storage["logits"]).all():
        raise FloatingPointError("Nonfinite logits")
    return storage


def tail(model, residual, pre_dense, grad):
    """Run exactly the tokenwise suffix. MoE eval dispatch detaches gradients in the upstream code."""
    import torch

    layer = model.model.layers[-1]
    y = residual + layer.attention.dense(pre_dense)
    z = layer.post_attention_layernorm(y).unsqueeze(1)
    mlp = layer.mlp
    if grad:
        # Group assigned inputs like the reference inference dispatch, but keep autograd active.
        # No upstream weight or routing rule is changed.
        ids, w, _ = mlp.gate(z)
        order = ids.flatten().argsort()
        counts = torch.bincount(ids.flatten(), minlength=len(mlp.experts)).tolist()
        packed = z[:, 0][order // ids.shape[-1]]
        routed = []
        pos = 0
        for expert, count in zip(mlp.experts, counts, strict=True):
            if count:
                routed.append(expert(packed[pos : pos + count]))
                pos += count
        vals = torch.cat(routed)[order.argsort()].view(*ids.shape, -1)
        h = (vals.to(w.dtype) * w.unsqueeze(-1)).sum(dim=1).to(z.dtype)
        if mlp.config.num_shared_experts is not None:
            h = h + mlp.shared_experts(z)[:, 0]
    else:
        h = mlp(z)[0][:, 0]
    last = model.model.norm(y + h)
    return last.float() @ head(model).T


def attach(model, rank=8, alpha=16, dropout=0.05):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[TARGET],
        bias="none",
        inference_mode=False,
    )
    peft = get_peft_model(model, cfg)
    params = {k: p for k, p in peft.named_parameters() if p.requires_grad}
    if len(params) != 2 or any(TARGET + ".lora_" not in k for k in params):
        raise ValueError("Unexpected trainable parameters")
    print(
        "Trainable",
        [(name, tuple(p.shape)) for name, p in params.items()],
        sum(p.numel() for p in params.values()),
        flush=True,
    )
    return peft, list(params.values())


def vram():
    import torch

    return {
        k: round(v() / 2**30, 4)
        for k, v in [
            ("peak_allocated_GiB", torch.cuda.max_memory_allocated),
            ("peak_reserved_GiB", torch.cuda.max_memory_reserved),
        ]
    }
