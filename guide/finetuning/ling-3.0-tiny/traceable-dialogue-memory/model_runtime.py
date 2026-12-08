"""Local Transformers + PEFT runtime for the pinned Ling checkpoint."""
from pathlib import Path
import json
import os
import signal
import subprocess
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList

from memory import message_pair, stable_json

ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("MEMORY_BASE_MODEL_DIR", ROOT / "models" / "Ling-3.0-tiny"))
PAUSE_FILE = Path(os.environ.get("MEMORY_PAUSE_FILE", ROOT / "runs" / "pause"))
GPU = os.environ.get("MEMORY_GPU", "0")

class YieldGPU(Exception):
    """The shared GPU is in use or a pause has been requested."""

def gpu_query(query, application=False):
    group = "compute-apps" if application else "gpu"
    return subprocess.check_output(
        ["nvidia-smi", "-i", GPU, f"--query-{group}={query}", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip()

class GPUWatch:
    def __init__(self):
        self.last_check = 0
        self.requested = False
        signal.signal(signal.SIGUSR1, self._request)
        signal.signal(signal.SIGTERM, self._request)
        signal.signal(signal.SIGINT, self._request)

    def _request(self, signum, frame):
        self.requested = True

    def check(self, force=False, free_min=None):
        if self.requested or PAUSE_FILE.exists():
            raise YieldGPU("pause requested")
        if force or time.monotonic() - self.last_check >= 20:
            self.last_check = time.monotonic()
            pids = [pid.strip() for pid in gpu_query("pid", application=True).splitlines()
                    if pid.strip()]
            if any(pid != str(os.getpid()) for pid in pids):
                raise YieldGPU("another process is using the GPU")
            if free_min is not None and int(gpu_query("memory.free")) < free_min:
                raise YieldGPU(f"GPU has less than {free_min} MiB available")

def load_runtime(precision, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {
        "trust_remote_code": True, "local_files_only": True, "torch_dtype": torch.bfloat16,
        "device_map": {"": 0}, "attn_implementation": "eager", "low_cpu_mem_usage": True,
    }
    if precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    return tokenizer, model

def prompt_ids(tokenizer, payload):
    ids = tokenizer.apply_chat_template(
        message_pair(payload), tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    if not isinstance(ids, list):
        raise ValueError("unexpected tokenizer output")
    return ids

def training_row(tokenizer, row, max_length):
    prompt = prompt_ids(tokenizer, row["input"])
    target = tokenizer.encode(stable_json(row["expected"]), add_special_tokens=False)
    target.append(tokenizer.eos_token_id)
    ids = prompt + target
    if len(ids) > max_length:
        raise ValueError(f"{row['id']} uses {len(ids)} tokens, limit {max_length}; no evidence was truncated")
    return ids, [-100] * len(prompt) + target

def first_complete_object(raw):
    """Locate the boundary of the leading JSON object, if it is complete."""
    text = raw.lstrip()
    if not text.startswith("{"):
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        return None
    return text[:end] if isinstance(value, dict) else None

class CompleteObjectStop(StoppingCriteria):
    def __init__(self, tokenizer, prefix_length):
        self.tokenizer = tokenizer
        self.prefix_length = prefix_length

    def __call__(self, input_ids, scores, **kwargs):
        outputs = self.tokenizer.batch_decode(input_ids[:, self.prefix_length:], skip_special_tokens=True)
        return torch.tensor([first_complete_object(item) is not None for item in outputs],
                            dtype=torch.bool, device=input_ids.device)

@torch.inference_mode()
def generate_one(model, tokenizer, payload, max_new_tokens=256):
    return generate_batch(model, tokenizer, [payload], max_new_tokens)[0]

@torch.inference_mode()
def generate_batch(model, tokenizer, payloads, max_new_tokens=256):
    prompts = [prompt_ids(tokenizer, payload) for payload in payloads]
    width = max(map(len, prompts))
    if max(map(len, prompts)) > 2048:
        raise ValueError("input prompt exceeds 2048 tokens")
    masks = [[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts]
    padded = [[tokenizer.pad_token_id] * (width - len(ids)) + ids for ids in prompts]
    inputs = torch.tensor(padded, device="cuda", dtype=torch.long)
    attention = torch.tensor(masks, device="cuda", dtype=torch.long)
    started = time.monotonic()
    generated = model.generate(
        input_ids=inputs, attention_mask=attention, do_sample=False, max_new_tokens=max_new_tokens,
        stopping_criteria=StoppingCriteriaList([CompleteObjectStop(tokenizer, width)]),
        # The pinned checkpoint produced divergent incremental logits in the
        # CUDA decode probe. Use full-prefix decoding for both evaluation arms.
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=False,
    )
    elapsed = time.monotonic() - started
    results = []
    for seq in generated:
        decoded = tokenizer.decode(seq[width:], skip_special_tokens=True)
        results.append({"raw": first_complete_object(decoded) or decoded,
                        "raw_model_output": decoded, "elapsed_s": elapsed / len(prompts)})
    return results

def save_json(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
