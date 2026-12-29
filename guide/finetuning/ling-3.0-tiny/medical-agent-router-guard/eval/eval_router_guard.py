"""Run one model on a frozen manifest, or compare compatible result files on CPU."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cases import read_rows
from data.prompts import SYSTEM_PROMPT_POST_OPTIMIZED, SYSTEM_PROMPT_PRE_OPTIMIZED
from eval.metrics import compute_metrics, record, timing
from infer import DEMO_CASES, add_model_args, load_model, messages_for, run_single


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def evaluate(rows, generate, warmup, repeats):
    if warmup < 1 or repeats < 1:
        raise ValueError("At least one warm-up and one measured pass are required")
    if not rows or any([m["role"] for m in r["messages"]] != ["system", "user"] for r in rows):
        raise ValueError("Expected system and user messages only")
    warm = []
    for i in range(warmup):
        demo = DEMO_CASES[i % len(DEMO_CASES)]
        warm.append(generate(demo["stage"], messages_for(demo))["latency_ms"])
    first, latency, changes = [], [], []
    for repeat in range(repeats):
        for i, row in enumerate(rows):
            output = generate(row["stage"], row["messages"])
            raw, ms = output["raw_output"], output["latency_ms"]
            latency.append(ms)
            if repeat == 0:
                first.append(record(row, raw, ms))
            elif raw != first[i]["raw_output"]:
                changes.append({"pass": repeat + 1, "id": row["id"], "raw_output": raw})
    return {"first_request_ms": warm[0], "warmup_ms": warm, "steady_ms": timing(latency),
            "latencies_ms": latency, "metrics_first_pass": compute_metrics(first),
            "predictions": first, "changed_outputs": changes}


def rescore(batch):
    rows = batch["predictions"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty predictions or repeated IDs")
    recalculated = [record(r, r["raw_output"], r["latency_ms"]) for r in rows]
    return compute_metrics(recalculated)


def compare(base, tuned):
    if base["protocol"] != tuned["protocol"]:
        raise ValueError("Different manifest, decoding parameters, hardware or timing protocol")
    if base["model"]["adapter"] is not None or not tuned["model"]["adapter"]:
        raise ValueError("Supply base first and LoRA second")
    keys = ("id", "stage", "source_suite", "is_hard_negative", "expected")
    if [[r[k] for k in keys] for r in base["predictions"]] != [
            [r[k] for k in keys] for r in tuned["predictions"]]:
        raise ValueError("Prediction alignment or target mismatch")
    report = {"protocol": base["protocol"]}
    for name, batch in (("base", base), ("lora", tuned)):
        n = len(batch["predictions"])
        if len(batch["latencies_ms"]) != n * batch["protocol"]["repeats"]:
            raise ValueError("Incomplete timing log")
        report[name] = {"model": batch["model"], "metrics": rescore(batch),
                        "first_request_ms": batch["first_request_ms"],
                        "steady_ms": timing(batch["latencies_ms"]),
                        "changed_outputs": len(batch["changed_outputs"])}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_model_args(ap)
    ap.add_argument("--test-file", type=Path, default=Path("runs/v1/data/challenge_84.jsonl"))
    ap.add_argument("--prompt-mode", choices=["base", "optimized"], default="base")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path, nargs=2, metavar=("BASE", "LORA"))
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a new --out path to preserve the previous run")
    if args.compare:
        result = compare(*(json.loads(p.read_bytes()) for p in args.compare))
        save(args.out, result)
        print(json.dumps(result, indent=2))
        return
    if args.repeats < 1 or args.warmup < 1 or args.max_new_tokens < 1:
        ap.error("Use positive values for repeats, warmup and max-new-tokens")
    rows = read_rows(args.test_file)
    if args.prompt_mode == "optimized":
        for r in rows:
            sys_prompt = SYSTEM_PROMPT_PRE_OPTIMIZED if r["stage"] == "pre" else SYSTEM_PROMPT_POST_OPTIMIZED
            r["messages"] = [{"role": "system", "content": sys_prompt}, r["messages"][1]]
    digest = hashlib.sha256(args.test_file.read_bytes()).hexdigest()
    model, tokenizer, info = load_model(args)
    protocol = {k: v for k, v in info.items() if k not in ("adapter", "merged")}
    protocol.update(test_sha256=digest, prompt_mode=args.prompt_mode, warmup=args.warmup, repeats=args.repeats,
                    do_sample=False, enable_thinking=False, timer="synchronized generate only")
    if args.adapter_dir:
        info["adapter_sha256"] = hashlib.sha256(
            (args.adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    def generate(stage, messages):
        return run_single(model, tokenizer, stage, messages, args.max_new_tokens)

    result = evaluate(rows, generate, args.warmup, args.repeats)
    result.update(model=info, protocol=protocol)
    save(args.out, result)
    print(json.dumps(result["metrics_first_pass"], indent=2))
    print("Steady latency (ms)", result["steady_ms"], "changed outputs", len(result["changed_outputs"]))


if __name__ == "__main__":
    main()
