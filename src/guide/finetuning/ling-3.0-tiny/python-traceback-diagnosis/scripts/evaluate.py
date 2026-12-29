#!/usr/bin/env python3
"""Automated Base vs. QLoRA evaluator for Ling-3.0-tiny Traceback2Fix.

Evaluates 4 hard metrics on the held-out test split (150 samples):
  1. JSON Schema Compliance Rate (strict single JSON object + exact 5 keys + valid taxonomy)
  2. Root-Cause Classification Macro-F1 (20 canonical fine-grained root causes)
  3. Faulty Line Accuracy (exact 1-based faulty_line match)
  4. Sandbox Exec Pass@1 (applies predicted single-line patch and runs hidden unit tests)

Also supports `--mode score-only` for deterministic local unit testing without a GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

RECIPE_DIR = Path(__file__).resolve().parent.parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from scripts.common import (
    EXCEPTION_TYPES,
    ROOT_CAUSES,
    apply_single_line_patch,
    compute_macro_f1,
    detect_optimal_compute_dtype,
    extract_json_prediction,
    load_jsonl,
    patch_ling3_fast_lm_head,
    render_ling_chat_prompt,
    run_in_sandbox,
    validate_prediction_schema,
)


def _score_single_prediction(
    sample: dict[str, Any],
    raw_output: str,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Score one model prediction across schema, root cause, faulty line, and sandbox exec."""
    expected = sample["expected"]
    num_lines = len(sample["buggy_code"].rstrip("\n").splitlines())

    parsed, is_strict_json = extract_json_prediction(raw_output)
    schema_ok_extracted = False
    schema_errors: list[str] = []
    if parsed is not None:
        schema_ok_extracted, schema_errors = validate_prediction_schema(parsed, max_line=num_lines)
    else:
        schema_errors = ["no JSON object found"]

    # Hard metric 1: strict single-object JSON + valid 5-key schema
    is_schema_compliant = bool(is_strict_json and schema_ok_extracted)

    pred_exc = parsed.get("exception_type") if isinstance(parsed, dict) else None
    pred_rc = parsed.get("root_cause") if isinstance(parsed, dict) else None
    pred_line = parsed.get("faulty_line") if isinstance(parsed, dict) else None
    pred_fixed = parsed.get("fixed_line") if isinstance(parsed, dict) else None

    # Only credit classification / line / execution if the JSON object parsed validly
    exc_correct = isinstance(pred_exc, str) and pred_exc == expected["exception_type"]
    rc_correct = isinstance(pred_rc, str) and pred_rc == expected["root_cause"]
    line_correct = (
        isinstance(pred_line, int)
        and not isinstance(pred_line, bool)
        and pred_line == expected["faulty_line"]
    )

    exec_passed = False
    exec_error: str | None = None
    if (
        isinstance(pred_line, int)
        and not isinstance(pred_line, bool)
        and isinstance(pred_fixed, str)
        and pred_fixed.strip()
        and "\n" not in pred_fixed
        and "\r" not in pred_fixed
    ):
        patched_code, patch_err = apply_single_line_patch(
            sample["buggy_code"], pred_line, pred_fixed
        )
        if patch_err or patched_code is None:
            exec_error = patch_err
        else:
            sbx = run_in_sandbox(patched_code, sample["test_code"], timeout_sec=timeout_sec)
            exec_passed = sbx.passed
            if not sbx.passed:
                exec_error = sbx.exception_type or "AssertionError/RuntimeError"
    else:
        exec_error = "invalid or missing faulty_line/fixed_line"

    return {
        "id": sample["id"],
        "family_id": sample["family_id"],
        "expected_exception": expected["exception_type"],
        "expected_root_cause": expected["root_cause"],
        "expected_faulty_line": expected["faulty_line"],
        "predicted_exception": pred_exc if isinstance(pred_exc, str) else None,
        "predicted_root_cause": pred_rc if isinstance(pred_rc, str) else None,
        "predicted_faulty_line": pred_line if isinstance(pred_line, int) and not isinstance(pred_line, bool) else None,
        "predicted_fixed_line": pred_fixed if isinstance(pred_fixed, str) else None,
        "is_strict_json": is_strict_json,
        "is_schema_compliant": is_schema_compliant,
        "is_extracted_schema_valid": schema_ok_extracted,
        "schema_errors": schema_errors,
        "exception_correct": exc_correct,
        "root_cause_correct": rc_correct,
        "faulty_line_correct": line_correct,
        "exec_pass": exec_passed,
        "exec_error": exec_error,
        "raw_output": raw_output,
    }


def score_predictions(
    test_rows: list[dict[str, Any]],
    predictions_by_id: dict[str, str],
    eval_name: str,
    elapsed_gen_sec: float = 0.0,
    sandbox_workers: int = 8,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Compute all 4 hard metrics and per-exception breakdowns from raw model outputs."""
    t_score = time.perf_counter()
    traces_by_id: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=sandbox_workers) as pool:
        futs = {}
        for row in test_rows:
            raw_out = predictions_by_id.get(row["id"], "")
            futs[pool.submit(_score_single_prediction, row, raw_out, timeout_sec)] = row["id"]
        for fut in as_completed(futs):
            trace = fut.result()
            traces_by_id[trace["id"]] = trace

    traces = [traces_by_id[row["id"]] for row in test_rows]
    n = len(traces)
    if n == 0:
        raise ValueError("Empty test set cannot be scored.")

    strict_schema_cnt = sum(1 for t in traces if t["is_schema_compliant"])
    extracted_schema_cnt = sum(1 for t in traces if t["is_extracted_schema_valid"])
    exc_cnt = sum(1 for t in traces if t["exception_correct"])
    rc_cnt = sum(1 for t in traces if t["root_cause_correct"])
    line_cnt = sum(1 for t in traces if t["faulty_line_correct"])
    exec_cnt = sum(1 for t in traces if t["exec_pass"])

    y_true_rc = [t["expected_root_cause"] for t in traces]
    y_pred_rc = [t["predicted_root_cause"] for t in traces]
    rc_f1_info = compute_macro_f1(y_true_rc, y_pred_rc, ROOT_CAUSES)

    per_exception: dict[str, dict[str, Any]] = {}
    for exc_name in EXCEPTION_TYPES:
        sub = [t for t in traces if t["expected_exception"] == exc_name]
        if not sub:
            continue
        m = len(sub)
        per_exception[exc_name] = {
            "count": m,
            "schema_compliance_rate": round(sum(1 for t in sub if t["is_schema_compliant"]) / m, 4),
            "root_cause_accuracy": round(sum(1 for t in sub if t["root_cause_correct"]) / m, 4),
            "faulty_line_accuracy": round(sum(1 for t in sub if t["faulty_line_correct"]) / m, 4),
            "exec_pass_at_1": round(sum(1 for t in sub if t["exec_pass"]) / m, 4),
        }

    score_sec = round(time.perf_counter() - t_score, 2)
    metrics = {
        "eval_name": eval_name,
        "total": n,
        "schema_compliance_rate": round(strict_schema_cnt / n, 4),
        "extracted_schema_rate": round(extracted_schema_cnt / n, 4),
        "exception_type_accuracy": round(exc_cnt / n, 4),
        "root_cause_accuracy": round(rc_cnt / n, 4),
        "root_cause_macro_f1": rc_f1_info["macro_f1"],
        "faulty_line_accuracy": round(line_cnt / n, 4),
        "exec_pass_at_1": round(exec_cnt / n, 4),
        "counts": {
            "schema_compliant": strict_schema_cnt,
            "extracted_schema_valid": extracted_schema_cnt,
            "exception_correct": exc_cnt,
            "root_cause_correct": rc_cnt,
            "faulty_line_correct": line_cnt,
            "exec_pass": exec_cnt,
        },
        "elapsed_gen_sec": round(elapsed_gen_sec, 2),
        "elapsed_score_sec": score_sec,
        "per_exception": per_exception,
        "per_root_cause": rc_f1_info["per_class"],
    }
    return {"metrics": metrics, "traces": traces}


def render_comparison_markdown(base_metrics: dict[str, Any], qlora_metrics: dict[str, Any]) -> str:
    """Format a clean Base vs. QLoRA Markdown comparison table for README & reports."""
    def fmt_pct(val: float) -> str:
        return f"{val * 100:.2f}%"

    def fmt_delta(a: float, b: float) -> str:
        diff = (b - a) * 100
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.2f} pp"

    rows = [
        (
            "JSON Schema Compliance Rate ↑",
            fmt_pct(base_metrics["schema_compliance_rate"]),
            fmt_pct(qlora_metrics["schema_compliance_rate"]),
            fmt_delta(base_metrics["schema_compliance_rate"], qlora_metrics["schema_compliance_rate"]),
        ),
        (
            "Root-Cause Macro-F1 (20 classes) ↑",
            f"{base_metrics['root_cause_macro_f1']:.4f}",
            f"{qlora_metrics['root_cause_macro_f1']:.4f}",
            f"{qlora_metrics['root_cause_macro_f1'] - base_metrics['root_cause_macro_f1']:+.4f}",
        ),
        (
            "Faulty Line Accuracy ↑",
            fmt_pct(base_metrics["faulty_line_accuracy"]),
            fmt_pct(qlora_metrics["faulty_line_accuracy"]),
            fmt_delta(base_metrics["faulty_line_accuracy"], qlora_metrics["faulty_line_accuracy"]),
        ),
        (
            "Sandbox Exec Pass@1 ↑",
            fmt_pct(base_metrics["exec_pass_at_1"]),
            fmt_pct(qlora_metrics["exec_pass_at_1"]),
            fmt_delta(base_metrics["exec_pass_at_1"], qlora_metrics["exec_pass_at_1"]),
        ),
        (
            "Exception Type Accuracy (10 classes) ↑",
            fmt_pct(base_metrics["exception_type_accuracy"]),
            fmt_pct(qlora_metrics["exception_type_accuracy"]),
            fmt_delta(base_metrics["exception_type_accuracy"], qlora_metrics["exception_type_accuracy"]),
        ),
    ]

    lines = [
        f"### Base vs. QLoRA Comparison (Test Set N={qlora_metrics['total']})",
        "",
        "| Metric | Ling-3.0-tiny Base (4-bit) | Ling-3.0-tiny QLoRA (4-bit) | Improvement |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, b_val, q_val, delta in rows:
        lines.append(f"| {name} | {b_val} | {q_val} | {delta} |")

    lines.extend(
        [
            "",
            "#### Per-Exception Sandbox Exec Pass@1 Breakdown",
            "",
            "| Exception Type | N | Base Exec Pass@1 | QLoRA Exec Pass@1 | Improvement |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for exc_name in EXCEPTION_TYPES:
        b_exc = base_metrics.get("per_exception", {}).get(exc_name)
        q_exc = qlora_metrics.get("per_exception", {}).get(exc_name)
        if not b_exc or not q_exc:
            continue
        lines.append(
            f"| `{exc_name}` | {q_exc['count']} | {fmt_pct(b_exc['exec_pass_at_1'])} | "
            f"{fmt_pct(q_exc['exec_pass_at_1'])} | {fmt_delta(b_exc['exec_pass_at_1'], q_exc['exec_pass_at_1'])} |"
        )
    return "\n".join(lines) + "\n"


def is_complete_top_level_json(raw_text: str) -> bool:
    """Return True iff raw_text starts with a complete top-level JSON object.

    Unlike `extract_json_prediction`, this never scans into inner `{}` substrings
    (such as Python empty dict literals inside a `fixed_line` string value).
    """
    stripped = raw_text.lstrip()
    if not stripped.startswith("{"):
        return False
    try:
        val, _ = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(val, dict)


def generate_predictions_gpu(
    model: Any,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    batch_size: int = 4,
    max_new_tokens: int = 220,
    use_cache: bool = True,
) -> tuple[dict[str, str], float]:
    """Run deterministic greedy batched generation on Ling-3.0-tiny with early JSON stop."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class CompleteJsonStop(StoppingCriteria):
        def __init__(self, tok: Any, prefix_len: int):
            self.tok = tok
            self.prefix_len = prefix_len

        def __call__(self, input_ids, scores, **kwargs):
            decoded = self.tok.batch_decode(
                input_ids[:, self.prefix_len :], skip_special_tokens=True
            )
            done = [is_complete_top_level_json(text) for text in decoded]
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    model.eval()
    model.config.use_cache = use_cache
    tokenizer.padding_side = "left"

    preds: dict[str, str] = {}
    t0 = time.perf_counter()
    total = len(test_rows)

    for start in range(0, total, batch_size):
        batch = test_rows[start : start + batch_size]
        prompts = [
            render_ling_chat_prompt(row["messages"][:-1], tokenizer=tokenizer, add_generation_prompt=True)
            for row in batch
        ]
        toks = tokenizer(prompts, return_tensors="pt", padding=True)
        inputs = {
            k: v.to(model.device)
            for k, v in toks.items()
            if k in ("input_ids", "attention_mask")
        }
        prompt_len = inputs["input_ids"].shape[1]
        stop_list = StoppingCriteriaList([CompleteJsonStop(tokenizer, prompt_len)])

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=use_cache,
                stopping_criteria=stop_list,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for b_i, row in enumerate(batch):
            gen_ids = outputs[b_i][prompt_len:]
            preds[row["id"]] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        done_n = min(start + batch_size, total)
        if done_n % max(batch_size * 4, 16) == 0 or done_n == total:
            elapsed = time.perf_counter() - t0
            print(f"[Eval] Generated {done_n}/{total} ({elapsed:.1f}s)")

    return preds, time.perf_counter() - t0


def load_4bit_model(model_id: str, adapter_path: str | None = None):
    """Load 4-bit NF4 Ling-3.0-tiny with FastLMHead patch and optional PEFT adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = detect_optimal_compute_dtype("auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map={"": 0},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    patch_ling3_fast_lm_head(model)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Ling-3.0-tiny Base vs QLoRA on Traceback2Fix.")
    parser.add_argument(
        "--mode",
        choices=("base", "qlora", "compare", "score-only"),
        default="compare",
        help="Evaluation mode ('score-only' scores offline JSONL predictions without GPU)",
    )
    parser.add_argument("--model-id", default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--adapter", default=None, help="Path to trained PEFT LoRA adapter")
    parser.add_argument("--test-file", default=str(RECIPE_DIR / "data" / "test.jsonl"))
    parser.add_argument("--base-cache", default=None, help="Cached Base eval JSON from earlier `--mode base` run")
    parser.add_argument("--base-predictions", default=None, help="Offline Base predictions JSONL (for score-only)")
    parser.add_argument("--qlora-predictions", default=None, help="Offline QLoRA predictions JSONL (for score-only)")
    parser.add_argument("--out", default=str(RECIPE_DIR / "results" / "eval_results.json"))
    parser.add_argument("--table-out", default=str(RECIPE_DIR / "results" / "comparison_table.md"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on test samples (0 = all)")
    parser.add_argument("--no-use-cache", action="store_true", help="Disable KV/recurrent cache during decode")
    parser.add_argument("--sandbox-workers", type=int, default=8)
    args = parser.parse_args()

    test_rows = load_jsonl(args.test_file)
    if args.limit > 0:
        test_rows = test_rows[: args.limit]
    print(f"[Eval] Loaded {len(test_rows)} test samples from {args.test_file}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_cache = not args.no_use_cache

    if args.mode == "score-only":
        if not args.base_predictions or not args.qlora_predictions:
            raise ValueError("--mode score-only requires --base-predictions and --qlora-predictions")
        base_map = {r["id"]: r["raw_output"] for r in load_jsonl(args.base_predictions)}
        qlora_map = {r["id"]: r["raw_output"] for r in load_jsonl(args.qlora_predictions)}
        base_res = score_predictions(test_rows, base_map, "Base_4bit", sandbox_workers=args.sandbox_workers)
        qlora_res = score_predictions(test_rows, qlora_map, "QLoRA_4bit", sandbox_workers=args.sandbox_workers)
        table_md = render_comparison_markdown(base_res["metrics"], qlora_res["metrics"])
        payload = {"base": base_res, "qlora": qlora_res, "comparison_markdown": table_md}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        Path(args.table_out).write_text(table_md, encoding="utf-8")
        print(table_md)
        return

    if args.mode == "base":
        model, tokenizer = load_4bit_model(args.model_id, adapter_path=None)
        preds, gen_s = generate_predictions_gpu(
            model, tokenizer, test_rows, args.batch_size, args.max_new_tokens, use_cache=use_cache
        )
        res = score_predictions(test_rows, preds, "Base_4bit", gen_s, sandbox_workers=args.sandbox_workers)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
        del model
        gc.collect()
        return

    if args.mode == "qlora":
        if not args.adapter:
            raise ValueError("--mode qlora requires --adapter")
        model, tokenizer = load_4bit_model(args.model_id, adapter_path=args.adapter)
        preds, gen_s = generate_predictions_gpu(
            model, tokenizer, test_rows, args.batch_size, args.max_new_tokens, use_cache=use_cache
        )
        res = score_predictions(test_rows, preds, "QLoRA_4bit", gen_s, sandbox_workers=args.sandbox_workers)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res["metrics"], ensure_ascii=False, indent=2))
        del model
        gc.collect()
        return

    # compare mode
    if not args.adapter:
        raise ValueError("--mode compare requires --adapter")
    model, tokenizer = load_4bit_model(args.model_id, adapter_path=args.adapter)
    q_preds, q_sec = generate_predictions_gpu(
        model, tokenizer, test_rows, args.batch_size, args.max_new_tokens, use_cache=use_cache
    )
    qlora_res = score_predictions(test_rows, q_preds, "QLoRA_4bit", q_sec, sandbox_workers=args.sandbox_workers)

    if args.base_cache and Path(args.base_cache).is_file():
        print(f"[Eval] Reusing cached Base evaluation from {args.base_cache}")
        base_res = json.loads(Path(args.base_cache).read_text(encoding="utf-8"))
    else:
        print("[Eval] Switching to Base model via model.disable_adapter() ...")
        with model.disable_adapter():
            b_preds, b_sec = generate_predictions_gpu(
                model, tokenizer, test_rows, args.batch_size, args.max_new_tokens, use_cache=use_cache
            )
        base_res = score_predictions(test_rows, b_preds, "Base_4bit", b_sec, sandbox_workers=args.sandbox_workers)

    table_md = render_comparison_markdown(base_res["metrics"], qlora_res["metrics"])
    payload = {"base": base_res, "qlora": qlora_res, "comparison_markdown": table_md}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.table_out).write_text(table_md, encoding="utf-8")
    print(table_md)
    print(f"[Done] Saved evaluation report to {out_path} and Markdown table to {args.table_out}")


if __name__ == "__main__":
    main()
