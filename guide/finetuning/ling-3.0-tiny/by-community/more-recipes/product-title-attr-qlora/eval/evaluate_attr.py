#!/usr/bin/env python3
"""Evaluate base Ling-3.0-tiny vs. QLoRA adapter on product-title attribute extraction."""

import argparse
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.build_dataset import CATEGORIES, SPEC_KEYS, SYSTEM_PROMPT

TOP_FIELDS = ["category", "brand", "model", "color"]
END_TOKEN = "<|role_end|>"


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_prompt(tokenizer, title: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": title},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_json_output(raw: str):
    text = strip_code_fence(raw or "")
    try:
        value = json.loads(text)
    except Exception:
        return None, False
    return value, True


def normalize_scalar(value):
    if value is None:
        return None
    if isinstance(value, str):
        return unicodedata.normalize("NFKC", value).strip()
    return value


def is_schema_valid(parsed) -> bool:
    if not isinstance(parsed, dict):
        return False
    if set(parsed.keys()) != {"category", "brand", "model", "color", "specs"}:
        return False
    category = parsed.get("category")
    if category not in SPEC_KEYS:
        return False
    for field in ["brand", "model", "color"]:
        value = parsed.get(field)
        if value is not None and not isinstance(value, str):
            return False
    specs = parsed.get("specs")
    if not isinstance(specs, dict):
        return False
    if set(specs.keys()) != set(SPEC_KEYS[category]):
        return False
    for value in specs.values():
        if value is not None and not isinstance(value, str):
            return False
    return True


def flatten_expected(expected: dict) -> dict:
    flat = {}
    for field in TOP_FIELDS:
        flat[field] = normalize_scalar(expected.get(field))
    specs = expected.get("specs", {})
    for key in SPEC_KEYS[expected["category"]]:
        flat["specs." + key] = normalize_scalar(specs.get(key))
    return flat


def flatten_prediction(parsed, expected_category: str) -> dict:
    flat = {}
    source = parsed if isinstance(parsed, dict) else {}
    for field in TOP_FIELDS:
        flat[field] = normalize_scalar(source.get(field))
    specs = source.get("specs") if isinstance(source.get("specs"), dict) else {}
    for key in SPEC_KEYS[expected_category]:
        flat["specs." + key] = normalize_scalar(specs.get(key))
    return flat


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if fn == 0 else 0.0
    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall = 1.0 if fp == 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return precision, recall, f1


def score_record(parsed, json_valid: bool, expected: dict) -> dict:
    category = expected["category"]
    gold = flatten_expected(expected)
    pred = flatten_prediction(parsed, category)
    schema_valid = is_schema_valid(parsed) if json_valid else False
    field_equal = {name: pred[name] == gold[name] for name in gold}
    exact_match = bool(schema_valid and all(field_equal.values()))
    tp = fp = fn = 0
    for name in gold:
        gold_val = gold[name]
        pred_val = pred[name]
        if gold_val is not None:
            if pred_val == gold_val:
                tp += 1
            else:
                fn += 1
                if pred_val is not None:
                    fp += 1
        elif pred_val is not None:
            fp += 1
    precision, recall, f1 = prf(tp, fp, fn)
    if tp == 0 and fp == 0 and fn == 0:
        f1 = 1.0
    return {
        "json_valid": bool(json_valid),
        "schema_valid": schema_valid,
        "exact_match": exact_match,
        "field_equal": field_equal,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def summarize(rows: list[dict], raw_outputs: list[str]) -> tuple[dict, list[dict], list[dict]]:
    n = len(rows)
    json_valid = schema_valid = exact = tp = fp = fn = 0
    macro_f1_sum = 0.0
    predictions = []
    error_samples = []
    per_category = {}
    for row, raw in zip(rows, raw_outputs):
        parsed, is_json_valid = parse_json_output(raw)
        scored = score_record(parsed, is_json_valid, row["output"])
        json_valid += int(scored["json_valid"])
        schema_valid += int(scored["schema_valid"])
        exact += int(scored["exact_match"])
        tp += scored["tp"]
        fp += scored["fp"]
        fn += scored["fn"]
        macro_f1_sum += scored["f1"]
        category = row["category"]
        bucket = per_category.setdefault(
            category,
            {"total": 0, "json_valid": 0, "schema_valid": 0, "exact_match": 0, "tp": 0, "fp": 0, "fn": 0, "macro_f1_sum": 0.0},
        )
        bucket["total"] += 1
        bucket["json_valid"] += int(scored["json_valid"])
        bucket["schema_valid"] += int(scored["schema_valid"])
        bucket["exact_match"] += int(scored["exact_match"])
        bucket["tp"] += scored["tp"]
        bucket["fp"] += scored["fp"]
        bucket["fn"] += scored["fn"]
        bucket["macro_f1_sum"] += scored["f1"]
        prediction = {
            "id": row["id"],
            "category": category,
            "prediction": parsed,
            "json_valid": scored["json_valid"],
            "schema_valid": scored["schema_valid"],
            "exact_match": scored["exact_match"],
            "wrong_fields": [name for name, ok in scored["field_equal"].items() if not ok],
        }
        predictions.append(prediction)
        if not scored["exact_match"] and len(error_samples) < 12:
            error_samples.append(
                {
                    "id": row["id"],
                    "category": category,
                    "title": row["title"],
                    "expected": row["output"],
                    "prediction": parsed,
                    "raw_output": raw,
                    "json_valid": scored["json_valid"],
                    "schema_valid": scored["schema_valid"],
                    "wrong_fields": prediction["wrong_fields"],
                }
            )

    micro_p, micro_r, micro_f1 = prf(tp, fp, fn)
    per_category_metrics = {}
    for category in sorted(per_category):
        bucket = per_category[category]
        c_p, c_r, c_f1 = prf(bucket["tp"], bucket["fp"], bucket["fn"])
        per_category_metrics[category] = {
            "total": bucket["total"],
            "json_valid_rate": round(bucket["json_valid"] / bucket["total"], 4),
            "schema_valid_rate": round(bucket["schema_valid"] / bucket["total"], 4),
            "record_exact_match": round(bucket["exact_match"] / bucket["total"], 4),
            "field_micro_f1": round(c_f1, 4),
            "field_micro_precision": round(c_p, 4),
            "field_micro_recall": round(c_r, 4),
            "field_macro_f1": round(bucket["macro_f1_sum"] / bucket["total"], 4),
            "counts": {
                "json_valid": bucket["json_valid"],
                "schema_valid": bucket["schema_valid"],
                "exact_match": bucket["exact_match"],
                "tp": bucket["tp"],
                "fp": bucket["fp"],
                "fn": bucket["fn"],
            },
        }
    metrics = {
        "total": n,
        "json_valid_rate": round(json_valid / n, 4) if n else 0.0,
        "schema_valid_rate": round(schema_valid / n, 4) if n else 0.0,
        "record_exact_match": round(exact / n, 4) if n else 0.0,
        "field_micro_precision": round(micro_p, 4),
        "field_micro_recall": round(micro_r, 4),
        "field_micro_f1": round(micro_f1, 4),
        "field_macro_f1": round(macro_f1_sum / n, 4) if n else 0.0,
        "counts": {
            "json_valid": json_valid,
            "schema_valid": schema_valid,
            "exact_match": exact,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        },
        "per_category": per_category_metrics,
    }
    return metrics, predictions, error_samples


def generate_raw_outputs(model, tokenizer, rows: list[dict], batch_size: int, max_new_tokens: int, label: str) -> list[str]:
    import torch

    model.eval()
    outputs_all = []
    start_time = time.time()
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        prompts = [build_prompt(tokenizer, row["title"]) for row in batch_rows]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = {key: value.to(model.device) for key, value in encoded.items() if key in ("input_ids", "attention_mask")}
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_stop_token_ids(tokenizer),
            )
        for index in range(len(batch_rows)):
            text = tokenizer.decode(generated[index][prompt_len:], skip_special_tokens=True).strip()
            outputs_all.append(text)
        done = min(start + batch_size, len(rows))
        if done == len(rows) or done % (batch_size * 10) == 0:
            elapsed = round(time.time() - start_time, 1)
            print(f"[{label}] {done}/{len(rows)} samples | {elapsed}s", flush=True)
    return outputs_all


def _stop_token_ids(tokenizer):
    ids = []
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        ids.append(eos_id)
    role_end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    if role_end_id is not None and role_end_id != getattr(tokenizer, "unk_token_id", None) and role_end_id not in ids:
        ids.append(role_end_id)
    return ids if ids else None


def run_self_test() -> int:
    rows = [
        {
            "id": "t0",
            "category": "牛奶",
            "title": "示例",
            "output": {
                "category": "牛奶",
                "brand": None,
                "model": None,
                "color": None,
                "specs": {"规格": "250ml*12盒", "类型": "全脂", "保质期": None, "产地": "新西兰"},
            },
        },
        {
            "id": "t1",
            "category": "手机",
            "title": "示例2",
            "output": {
                "category": "手机",
                "brand": "小米",
                "model": "Redmi K80",
                "color": "白色",
                "specs": {"存储容量": "512GB", "运行内存": "16GB", "网络": "5G", "屏幕尺寸": None},
            },
        },
    ]
    perfect = [
        "```json\n" + json.dumps(rows[0]["output"], ensure_ascii=False) + "\n```",
        json.dumps(rows[1]["output"], ensure_ascii=False),
    ]
    metrics, predictions, _ = summarize(rows, perfect)
    assert metrics["json_valid_rate"] == 1.0 and metrics["schema_valid_rate"] == 1.0
    assert metrics["record_exact_match"] == 1.0 and metrics["field_micro_f1"] == 1.0 and metrics["field_macro_f1"] == 1.0

    invalid = ["not json", "```json\n{bad}\n```"]
    metrics_invalid, _, _ = summarize(rows, invalid)
    assert metrics_invalid["json_valid_rate"] == 0.0 and metrics_invalid["schema_valid_rate"] == 0.0
    assert metrics_invalid["record_exact_match"] == 0.0 and metrics_invalid["field_micro_f1"] == 0.0

    partial = [
        json.dumps(
            {
                "category": "牛奶",
                "brand": "伊利",
                "model": None,
                "color": None,
                "specs": {"规格": "250ml*12盒", "类型": "全脂", "保质期": None, "产地": None},
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "category": "手机",
                "brand": "小米",
                "model": "Redmi K80",
                "color": "白色",
                "specs": {"存储容量": "256GB", "运行内存": "16GB", "网络": "5G", "屏幕尺寸": None, "extra": "x"},
            },
            ensure_ascii=False,
        ),
    ]
    metrics_partial, predictions_partial, errors_partial = summarize(rows, partial)
    assert metrics_partial["json_valid_rate"] == 1.0 and metrics_partial["schema_valid_rate"] == 0.5
    assert metrics_partial["record_exact_match"] == 0.0
    assert predictions_partial[1]["schema_valid"] is False
    assert len(errors_partial) == 2
    print(json.dumps({"perfect": metrics, "partial": {k: metrics_partial[k] for k in ["json_valid_rate", "schema_valid_rate", "record_exact_match", "field_micro_f1", "field_macro_f1", "counts"]}, "invalid": {k: metrics_invalid[k] for k in ["json_valid_rate", "schema_valid_rate", "record_exact_match", "field_micro_f1"]}}, ensure_ascii=False, indent=2))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base and QLoRA Ling-3.0-tiny on product-title attribute extraction.")
    parser.add_argument("--model-id", default="inclusionAI/Ling-3.0-tiny", help="Base model ID or local path")
    parser.add_argument("--adapter", default="runs/ling/adapter", help="Path to saved PEFT adapter")
    parser.add_argument("--test-file", default="data/test.jsonl", help="Test JSONL file")
    parser.add_argument("--out", default="results/eval_results.json", help="Output JSON report path")
    parser.add_argument("--batch-size", type=int, default=4, help="Evaluation batch size")
    parser.add_argument("--max-new-tokens", type=int, default=320, help="Maximum generated tokens per sample")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N samples (0 = all)")
    parser.add_argument("--self-test", action="store_true", help="Run pure-Python metric self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(run_self_test())

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    major, _ = torch.cuda.get_device_capability(0)
    use_bf16 = major >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU={torch.cuda.get_device_name(0)} | compute_dtype={compute_dtype}")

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
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.config.use_cache = True

    rows = load_jsonl(args.test_file)
    if args.limit > 0:
        rows = rows[: args.limit]

    start_time = time.time()
    lora_raws = generate_raw_outputs(model, tokenizer, rows, args.batch_size, args.max_new_tokens, "QLoRA")
    lora_metrics, lora_predictions, lora_errors = summarize(rows, lora_raws)
    lora_seconds = round(time.time() - start_time, 2)

    start_time = time.time()
    with model.disable_adapter():
        base_raws = generate_raw_outputs(model, tokenizer, rows, args.batch_size, args.max_new_tokens, "Base")
    base_metrics, base_predictions, base_errors = summarize(rows, base_raws)
    base_seconds = round(time.time() - start_time, 2)

    lora_metrics["elapsed_sec"] = lora_seconds
    base_metrics["elapsed_sec"] = base_seconds
    payload = {
        "meta": {
            "model_id": args.model_id,
            "adapter": args.adapter,
            "test_file": args.test_file,
            "total": len(rows),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "compute_dtype": str(compute_dtype).replace("torch.", ""),
            "gpu": torch.cuda.get_device_name(0),
            "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        },
        "metrics": {"base": base_metrics, "lora": lora_metrics},
        "predictions": {"base": base_predictions, "lora": lora_predictions},
        "error_samples": {"base": base_errors, "lora": lora_errors},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(
        "Base: "
        f"JSON={base_metrics['json_valid_rate']:.4f} Schema={base_metrics['schema_valid_rate']:.4f} "
        f"Exact={base_metrics['record_exact_match']:.4f} MicroF1={base_metrics['field_micro_f1']:.4f}"
    )
    print(
        "QLoRA: "
        f"JSON={lora_metrics['json_valid_rate']:.4f} Schema={lora_metrics['schema_valid_rate']:.4f} "
        f"Exact={lora_metrics['record_exact_match']:.4f} MicroF1={lora_metrics['field_micro_f1']:.4f}"
    )
    print(f"Saved evaluation report to {args.out}")


if __name__ == "__main__":
    main()
