import argparse
import contextlib
import json
import time
from collections import defaultdict
from pathlib import Path

from common import DATA, EVALUATION_DATA, append_json, config_digest, file_digest, generate, load_base, parse_plan, read_json, read_rows, write_json


def match(field, actual, expected):
    if field in ("tasks", "terms", "refs"):
        normalize = lambda xs: {str(x).strip().casefold() for x in xs}
        return normalize(actual) == normalize(expected)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().casefold() == expected.strip().casefold()
    return actual == expected


def metrics(rows, plan_key="plan"):
    result = defaultdict(float)
    true_positives = predicted_total = expected_total = 0
    for row in rows:
        actual, gold = row.get(plan_key), row["expected"]
        valid = actual is not None
        result["valid_json"] += int(valid)
        for field in ("action", "refs", "category", "limit", "compatibility_target"):
            result[field + "_accuracy"] += int(valid and match(field, actual[field], gold[field]))
        constraints = ("category", "audience", "shoe", "size", "size_system", "color", "max_price", "min_price", "price_exclusive", "budget_scope", "sort")
        result["constraints_exact"] += int(valid and all(match(k, actual[k], gold[k]) for k in constraints))
        if "focus" in row:
            result["focus_exact"] += int(valid and all(match(k, actual[k], gold[k]) for k in row["focus"]))
        actual_tasks, expected_tasks = set(actual["tasks"]) if valid else set(), set(gold["tasks"])
        overlap = len(actual_tasks & expected_tasks)
        empty_exact = valid and not actual_tasks and not expected_tasks
        precision = 1.0 if empty_exact else overlap / max(1, len(actual_tasks))
        recall = 1.0 if empty_exact else overlap / max(1, len(expected_tasks))
        result["task_macro_precision"] += precision
        result["task_macro_recall"] += recall
        result["task_macro_f1"] += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        true_positives += overlap
        predicted_total += len(actual_tasks)
        expected_total += len(expected_tasks)
    return {"samples": len(rows), "task_micro_f1": round(2 * true_positives / max(1, predicted_total + expected_total), 6),
            **{k: round(v / max(1, len(rows)), 6) for k, v in result.items()}}


def predict_plan(model, tokenizer, config, messages, expected):
    started = time.monotonic()
    raw = generate(model, tokenizer, messages, config)
    generation_ms = round((time.monotonic() - started) * 1000, 3)
    try:
        return raw, parse_plan(raw, expected), None, generation_ms
    except (ValueError, TypeError) as error:
        return raw, None, str(error), generation_ms


def main(args):
    from peft import PeftModel

    folder = Path(args.output)
    adapter = Path(args.adapter)
    config = read_json(adapter / "webshop-config.json")
    path = EVALUATION_DATA if args.split == "test" else DATA / (args.split + ".jsonl")
    paired = args.split == "test"
    generation_config = {**config, "prompt_token_limit": 4096} if paired else config
    rows = read_rows(path)
    if args.limit:
        rows = rows[:args.limit]
    fingerprints = {"evaluation_version": 4, "model_revision": config["model_revision"], "split": args.split,
                    "model_id": config["model_id"], "config_version": config_digest(config),
                    "data_sha256": file_digest(path),
                    "adapter_sha256": file_digest(adapter / "adapter_model.safetensors"), "limit": args.limit}
    manifest = folder / "evaluation-config.json"
    if manifest.exists() and read_json(manifest) != fingerprints:
        raise ValueError("The existing evaluation output uses a different model or dataset. Choose a fresh output directory.")
    write_json(manifest, fingerprints)
    model, tokenizer, _ = load_base(config)
    model = PeftModel.from_pretrained(model, adapter).eval()
    reports = {}
    for mode in ("base", "adapter"):
        output = folder / (mode + "-predictions.jsonl")
        previous = {p["id"]: p for p in read_rows(output)} if output.exists() else {}
        with model.disable_adapter() if mode == "base" else contextlib.nullcontext():
            for i, row in enumerate(rows):
                if row["id"] in previous:
                    continue
                start = time.monotonic()
                messages = row["messages"] if paired else row["messages"][:-1]
                raw, plan, error, generation_ms = predict_plan(model, tokenizer, generation_config, messages, row["expected"])
                pred = {"id": row["id"], "family": row["family"], "expected": row["expected"],
                        "raw": raw, "plan": plan, "generation_ms": generation_ms}
                if error is not None:
                    pred["parse_error"] = error
                if paired:
                    pred["focus"] = row["focus"]
                    raw, plan, error, generation_ms = predict_plan(model, tokenizer, generation_config,
                                                                   row["paraphrase_messages"], row["expected"])
                    pred.update(paraphrase_raw=raw, paraphrase_plan=plan, paraphrase_parse_error=error,
                                paraphrase_generation_ms=generation_ms)
                pred["elapsed_s"] = round(time.monotonic() - start, 2)
                previous[row["id"]] = pred
                append_json(output, pred)
                print(f"{mode} {i + 1}/{len(rows)} {row['id']} valid={pred['plan'] is not None}", flush=True)
        predictions = [previous[r["id"]] for r in rows]
        reports[mode] = metrics(predictions)
        if paired:
            reports[mode]["paraphrase_task_macro_f1"] = metrics(predictions, "paraphrase_plan")["task_macro_f1"]
    delta = {k: round(reports["adapter"][k]-reports["base"][k], 6)
             for k, value in reports["base"].items() if isinstance(value, float)}
    report = {**fingerprints, "smoke_adapter": config.get("smoke", False), **reports, "delta": delta}
    write_json(folder / "comparison.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    main(args)
