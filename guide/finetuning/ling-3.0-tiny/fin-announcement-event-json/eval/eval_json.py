"""Evaluate baseline / QLoRA Ling-3.0-tiny on announcement event JSON extraction.

Same prompt and decoding for both: enable_thinking=False, greedy, max_new_tokens=512,
batch 8. Metrics: json_valid, event/company/impact accuracy, impact macro-F1,
key_numbers F1, evidence substring hit, field exact, per-event accuracy.
"""
import argparse, json, re, time
from collections import Counter, defaultdict
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "inclusionAI/Ling-3.0-tiny"
SYSTEM = ("你是金融公告事件抽取助手。只输出一个JSON对象，不要解释。"
          "字段：event_type, company, impact, key_numbers, evidence。"
          "event_type只能是：业绩、分红、股权、合同、回购、增减持、并购、风险、其他、none。"
          "impact只能是：positive、negative、neutral。"
          "key_numbers是与事件相关的数字表达数组；evidence必须逐字来自公告原文。")
EVENTS = ["业绩", "分红", "股权", "合同", "回购", "增减持", "并购", "风险", "其他", "none"]
IMPACTS = ["positive", "negative", "neutral"]

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None

def f1_from_counts(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

def score(rows, preds):
    n = len(rows)
    golds = [r.get("target") or r.get("output") or r.get("label") for r in rows]
    golds = [json.loads(g) if isinstance(g, str) else g for g in golds]
    texts = [r.get("text") or r.get("announcement") or r["input"] for r in rows]
    def acc(key):
        return sum(1 for g, p in zip(golds, preds) if p and p.get(key) == g.get(key)) / n
    macro = []
    for lab in IMPACTS:
        tp = sum(1 for g, p in zip(golds, preds) if p and g.get("impact") == lab and p.get("impact") == lab)
        fp = sum(1 for g, p in zip(golds, preds) if p and g.get("impact") != lab and p.get("impact") == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g.get("impact") == lab and (not p or p.get("impact") != lab))
        macro.append(f1_from_counts(tp, fp, fn))
    tp = fp = fn = 0
    for g, p in zip(golds, preds):
        gs, ps = set(g.get("key_numbers") or []), set((p or {}).get("key_numbers") or [])
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)
    per = defaultdict(lambda: [0, 0])
    for g, p in zip(golds, preds):
        per[g.get("event_type")][1] += 1
        per[g.get("event_type")][0] += int(bool(p) and p.get("event_type") == g.get("event_type"))
    return {
        "n": n,
        "json_valid": sum(1 for p in preds if p) / n,
        "event_accuracy": acc("event_type"),
        "company_accuracy": acc("company"),
        "impact_accuracy": acc("impact"),
        "impact_macro_f1": sum(macro) / len(macro),
        "key_numbers_f1": f1_from_counts(tp, fp, fn),
        "evidence_hit": sum(1 for t, p in zip(texts, preds)
                             if p and p.get("evidence") and p["evidence"] in t) / n,
        "field_exact": sum(1 for g, p in zip(golds, preds) if p == g) / n,
        "per_event_accuracy": {k: (v[0] / v[1] if v[1] else None) for k, v in per.items()},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-file", default="data/test100.jsonl")
    ap.add_argument("--adapter", default=None, help="omit for baseline")
    ap.add_argument("--output", default="results/ft100.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    rows = load_jsonl(args.test_file)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0},
        trust_remote_code=True, attn_implementation="eager")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": r.get("text") or r.get("announcement") or r["input"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    preds, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i:i + args.batch_size], return_tensors="pt",
                      padding=True, add_special_tokens=False).to("cuda")
            out = model.generate(**enc, max_new_tokens=512, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            for j in range(out.shape[0]):
                gen = out[j][enc["input_ids"].shape[1]:]
                preds.append(parse_json(tok.decode(gen, skip_special_tokens=True)))
            print(f"EVAL {min(i + args.batch_size, len(prompts))}/{len(prompts)}", flush=True)
    result = score(rows, preds)
    result["gen_seconds"] = round(time.time() - t0, 1)
    result["adapter"] = args.adapter
    print(json.dumps(result, ensure_ascii=False, indent=2))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"metrics": result, "predictions": preds}, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
