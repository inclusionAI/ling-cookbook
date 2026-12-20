from transformers import StoppingCriteria, StoppingCriteriaList
"""批量对比基座与 LoRA，或用 --mode demo --input_file case.txt 做单条 4-bit 推理。"""
import argparse
import json
import time
from pathlib import Path

from common import MODEL, ROOT, encode_chat, read_jsonl


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    options = dict(trust_remote_code=True, device_map="auto", dtype=torch.bfloat16,
                   attn_implementation="eager")
    if args.mode == "demo":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **options)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter))
    return model.eval(), tokenizer



class JsonDone(StoppingCriteria):
    def __init__(self, tok, prompt_len):
        self.tok=tok; self.prompt_len=prompt_len
    def __call__(self, input_ids, scores, **kw):
        text=self.tok.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        return text.count('{')>0 and text.count('{')==text.count('}')

def generate(model, tokenizer, user, max_new_tokens):
    import torch

    inputs = encode_chat(tokenizer, user, return_tensors="pt").to(model.device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, stopping_criteria=StoppingCriteriaList([JsonDone(tokenizer, inputs["input_ids"].shape[1])]),
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    # 只解码新增 token，拷回 CPU 后 GPU 计算已完成
    tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    return tokenizer.decode(tokens, skip_special_tokens=True), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["baseline", "lora", "demo"], required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path, help="demo 可选，lora 默认 outputs/lora")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.jsonl")
    parser.add_argument("--input_file", type=Path, help="demo 使用的 DDL、SQL、EXPLAIN 纯文本")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()
    if args.mode == "baseline" and args.adapter:
        parser.error("baseline 模式不能挂载 Adapter")
    if args.mode == "lora" and not args.adapter:
        args.adapter = ROOT / "outputs/lora"
    if args.mode == "demo":
        user = (args.input_file.read_text(encoding="utf-8") if args.input_file
                else next(read_jsonl(args.test))["user"])
        model, tokenizer = load_model(args)
        print(generate(model, tokenizer, user, args.max_new_tokens)[0])
        return

    from tqdm import tqdm
    filename = "baseline_preds.jsonl" if args.mode == "baseline" else "finetuned_preds.jsonl"
    out = args.out or ROOT / "outputs" / filename
    if out.resolve() == args.test.resolve():
        parser.error("输出文件不能覆盖测试集")
    model, tokenizer = load_model(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(tqdm(read_jsonl(args.test))):
            raw, latency = generate(model, tokenizer, row["user"], args.max_new_tokens)
            record = {"id": idx, "gold": row["assistant"], "raw_output": raw, "latency_ms": latency}
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
