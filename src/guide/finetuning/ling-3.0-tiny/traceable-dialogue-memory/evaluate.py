"""Strict scoring, replay comparison, and a provenance inspection CLI."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import json

from data import json_rows
from memory import (active_value, apply_proposal, canonical_state, parse_proposal,
                    stable_json, validate_input, validate_proposal)

def operation_signature(op):
    return (op["kind"], op["reason"], op["target_id"], stable_json(op["memory"]))

def score(row, raw):
    payload = row["input"]
    expected = row["expected"]
    old = payload["memories"]
    expected_state = apply_proposal(payload, expected)
    summary = {"valid": 0, "state": 0, "operation": 0, "unsupported": 0,
               "wrong_overwrite": 0, "source_hits": 0,
               "source_total": len(expected["operations"])}
    try:
        predicted = parse_proposal(raw)
        actual_state = apply_proposal(payload, predicted)
    except (TypeError, KeyError, ValueError) as error:
        return summary, str(error)
    summary["valid"] = 1
    summary["state"] = int(canonical_state(actual_state) == canonical_state(expected_state))
    by_gold = {operation_signature(op): set(op["evidence_ids"])
               for op in expected["operations"]}
    by_pred = {operation_signature(op): set(op["evidence_ids"])
               for op in predicted["operations"]}
    summary["operation"] = int(predicted["status"] == expected["status"]
                               and set(by_gold) == set(by_pred))
    summary["source_hits"] = sum(by_pred.get(key) == evidence
                                 for key, evidence in by_gold.items())
    summary["unsupported"] = int(any(by_gold.get(key) != evidence
                                     for key, evidence in by_pred.items()))
    expected_by_id = {m["id"]: m for m in expected_state}
    actual_by_id = {m["id"]: m for m in actual_state}
    summary["wrong_overwrite"] = int(any(
        mem["scope"] == "durable" and actual_by_id.get(mem["id"]) != mem
        and actual_by_id.get(mem["id"]) != expected_by_id.get(mem["id"])
        for mem in old
    ))
    return summary, None

def totals(rows):
    n = len(rows)
    sums = Counter()
    for row in rows:
        sums.update(row["scores"])
    return {"n": n, "valid_json_and_schema": sums["valid"] / n,
            "state_accuracy": sums["state"] / n,
            "operation_accuracy": sums["operation"] / n,
            "wrong_overwrite_rate": sums["wrong_overwrite"] / n,
            "unsupported_change_rate": sums["unsupported"] / n,
            "evidence_exact_recall": sums["source_hits"] / sums["source_total"] if sums["source_total"] else None,
            "counts": dict(sums)}

def append_only(payload, predicted):
    # Keep all existing versions. New facts are appended, and removal requests
    # do not modify or hide previously stored facts in this baseline.
    memories = deepcopy(payload["memories"])
    used = {mem["id"] for mem in memories}
    number = 1
    for operation in predicted["operations"]:
        if operation["memory"] is None:
            continue
        while f"appended-{number}" in used:
            number += 1
        key = f"appended-{number}"
        used.add(key)
        memories.append({"id": key, **operation["memory"]})
    return memories

def metrics(data, traces):
    cases = list(json_rows(data))
    by_id = {row["id"]: row for row in json_rows(traces)}
    if len(by_id) != len(cases) or set(by_id) != {row["id"] for row in cases}:
        raise ValueError("traces are incomplete or belong to another dataset")
    by_case_type = defaultdict(list)
    results = []
    for row in cases:
        trace = by_id[row["id"]]
        scores, error = score(row, trace["raw"])
        record = {"id": row["id"], "case_type": row["case_type"], "scores": scores,
                  "raw": trace["raw"], "parse_error": error,
                  "elapsed_s": trace.get("elapsed_s")}
        results.append(record)
        by_case_type[row["case_type"]].append(record)
    return {"overall": totals(results), "by_case_type": {
        kind: totals(values) for kind, values in sorted(by_case_type.items())},
        "per_case": results}

def compare(base, tuned):
    a, b = base["overall"], tuned["overall"]
    delta = {key: b[key] - a[key] for key in (
        "state_accuracy", "operation_accuracy", "wrong_overwrite_rate", "unsupported_change_rate")}
    return {"base": a, "adapter": b, "delta": delta,
            "acceptance_met": delta["state_accuracy"] > 0
            and delta["wrong_overwrite_rate"] <= 0 and delta["unsupported_change_rate"] <= 0}

def load_with_gpu(args):
    from model_runtime import GPUWatch, load_runtime
    watch = GPUWatch()
    watch.check(force=True, free_min=20000)
    tokenizer, model = load_runtime(args.precision, args.adapter)
    model.eval()
    watch.check(force=True)
    return watch, tokenizer, model

def infer(args):
    from model_runtime import generate_one
    payload = json.loads(Path(args.input).read_text())
    validate_input(payload)
    watch, tokenizer, model = load_with_gpu(args)
    completion = generate_one(model, tokenizer, payload)
    result = parse_proposal(completion["raw"])
    final = apply_proposal(payload, result)
    by_id = {item["id"]: item for item in payload["messages"]}
    evidence = {ref: by_id[ref]["text"] for op in result["operations"] for ref in op["evidence_ids"]}
    print(json.dumps({"before": payload["memories"], "proposal": result, "after": final,
                      "evidence": evidence, "elapsed_s": completion["elapsed_s"]},
                     ensure_ascii=False, indent=2))

def run_evaluation(args):
    from model_runtime import generate_batch, save_json
    watch, tokenizer, model = load_with_gpu(args)
    cases = list(json_rows(args.data))
    traces = Path(args.traces)
    traces.parent.mkdir(parents=True, exist_ok=True)
    existing = {row["id"] for row in json_rows(traces)} if traces.exists() else set()
    remaining = [row for row in cases if row["id"] not in existing]
    with traces.open("a", encoding="utf-8", buffering=1) as stream:
        for i in range(0, len(remaining), args.batch_size):
            watch.check()
            batch = remaining[i:i + args.batch_size]
            results = generate_batch(model, tokenizer, [row["input"] for row in batch])
            for row, result in zip(batch, results):
                stream.write(json.dumps({"id": row["id"], **result}, ensure_ascii=False) + "\n")
            if i % (args.batch_size * 5) == 0:
                print(f"completed {len(existing) + min(i + args.batch_size, len(remaining))}/{len(cases)}")
    save_json(args.output, metrics(args.data, traces))

def replay(args):
    from model_runtime import generate_one
    watch, tokenizer, model = load_with_gpu(args)
    traces = Path(args.traces)
    traces.parent.mkdir(parents=True, exist_ok=True)
    existing = {row["id"] for row in json_rows(traces)} if traces.exists() else set()
    with traces.open("a", encoding="utf-8", buffering=1) as stream:
        for chain in json_rows(args.data):
            if chain["id"] in existing:
                continue
            state, steps, matches, count = [], [], 0, 0
            for row in chain["steps"]:
                watch.check()
                payload = {**row["input"], "memories": state}
                generated = generate_one(model, tokenizer, payload)
                try:
                    proposed = parse_proposal(generated["raw"])
                    validate_proposal(payload, proposed)
                    state = (append_only(payload, proposed) if args.append_only
                             else apply_proposal(payload, proposed))
                except (ValueError, KeyError, TypeError):
                    proposed = None
                actual = {key: active_value(state, key) for key in row["probes"]}
                correct = sum(actual[key] == value for key, value in row["probes"].items())
                matches += correct
                count += len(row["probes"])
                steps.append({"id": row["id"], "proposed": proposed, **generated,
                              "expected": row["probes"], "actual": actual})
            stream.write(json.dumps({"id": chain["id"], "hits": matches, "total": count,
                                     "steps": steps}, ensure_ascii=False) + "\n")
            print(f"replay {chain['id']} {matches}/{count}")
    records = list(json_rows(traces))
    hits, total = sum(row["hits"] for row in records), sum(row["total"] for row in records)
    print(json.dumps({"chains": len(records), "correct": hits, "probes": total,
                      "probe_accuracy": hits / total}))

def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    def gpu_cmd(name, function):
        cmd = commands.add_parser(name)
        cmd.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
        cmd.add_argument("--adapter")
        cmd.set_defaults(run=function)
        return cmd
    gpu_cmd("infer", infer).add_argument("--input", required=True)
    run = gpu_cmd("evaluate", run_evaluation)
    run.add_argument("--data", required=True)
    run.add_argument("--traces", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--batch-size", type=int, default=1)
    run = gpu_cmd("replay", replay)
    run.add_argument("--data", required=True)
    run.add_argument("--traces", required=True)
    run.add_argument("--append-only", action="store_true")
    run = commands.add_parser("compare")
    run.add_argument("--base", required=True)
    run.add_argument("--adapter", required=True)
    run.set_defaults(run=lambda args: print(json.dumps(
        compare(json.loads(Path(args.base).read_text()), json.loads(Path(args.adapter).read_text())),
        ensure_ascii=False, indent=2)))
    args = parser.parse_args()
    if args.command != "compare":
        from model_runtime import YieldGPU
        try:
            args.run(args)
        except YieldGPU as error:
            print(f"YIELD_GPU {error}")
            raise SystemExit(75)
    else:
        args.run(args)

if __name__ == "__main__":
    main()
