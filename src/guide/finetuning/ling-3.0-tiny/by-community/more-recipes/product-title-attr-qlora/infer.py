#!/usr/bin/env python3
"""Inference demo for product-title attribute extraction with Ling-3.0-tiny QLoRA."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.build_dataset import SYSTEM_PROMPT

END_TOKEN = "<|role_end|>"

DEMO_TITLES = [
    "【官方正品】小米 Redmi K80 5G手机 16+512G 白色 长续航 游戏手机",
    "伊利 全脂纯牛奶 250mlx12盒 整箱装 早餐奶 日期新鲜 新西兰奶源",
    "波司登 羽绒服 XL码 白鸭绒 含绒量90% 180g 秋冬款 加厚保暖",
    "索尼 WH-1000XM5 头戴式 蓝牙5.3 ANC主动降噪 续航30h IPX4 黑色",
    "格力 空调 1.5P 新一级能效 壁挂式 15-20㎡ 白色",
]


def stop_token_ids(tokenizer):
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    role_end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    if role_end_id is not None and role_end_id != getattr(tokenizer, "unk_token_id", None) and role_end_id not in ids:
        ids.append(role_end_id)
    return ids if ids else None


def generate_title(model, tokenizer, title: str, max_new_tokens: int) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": title},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {key: value.to(model.device) for key, value in inputs.items() if key in ("input_ids", "attention_mask")}
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_token_ids(tokenizer),
        )
    return tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run product-title attribute extraction with Ling-3.0-tiny + QLoRA.")
    parser.add_argument("--model-id", default="inclusionAI/Ling-3.0-tiny", help="Base model ID or local path")
    parser.add_argument("--adapter", default="runs/ling/adapter", help="Directory containing the saved PEFT adapter")
    parser.add_argument("--title", default=None, help="Single product title to extract (runs demo titles if omitted)")
    parser.add_argument("--base", action="store_true", help="Run the unmodified base model without the LoRA adapter")
    parser.add_argument("--max-new-tokens", type=int, default=320, help="Maximum generated tokens per title")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    major, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    if args.base:
        model = base_model
        mode = "Base"
    else:
        model = PeftModel.from_pretrained(base_model, args.adapter)
        mode = "QLoRA"
    model.eval()
    model.config.use_cache = True

    titles = [args.title] if args.title else DEMO_TITLES
    print(f"Mode: {mode} | compute_dtype={compute_dtype}")
    for title in titles:
        raw = generate_title(model, tokenizer, title, args.max_new_tokens)
        print(f"Title: {title}")
        try:
            parsed = json.loads(raw)
            print(f"JSON: {json.dumps(parsed, ensure_ascii=False)}\n")
        except Exception:
            print(f"RAW: {raw}\n")


if __name__ == "__main__":
    main()
