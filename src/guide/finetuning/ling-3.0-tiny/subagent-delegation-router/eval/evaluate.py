#!/usr/bin/env python3
"""Evaluate Base vs Fine-Tuned Ling-3.0-tiny on the held-out OOD Subagent Delegation test set.

Features:
  - Resumable JSONL predictions (safe to interrupt/resume on cloud notebooks)
  - Measures bs=1 latency (mean/p95 ms/req, tok/s) alongside batched evaluation
  - Automatic OOM fallback to bs=1 on long prompts
  - Computes full deterministic metrics via `eval/metrics.py`
  - Writes `results/eval_summary.json` and `results/comparison.png`
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

EVAL_DIR = Path(__file__).resolve().parent
RECIPE_DIR = EVAL_DIR.parent
for _p in (EVAL_DIR, RECIPE_DIR, RECIPE_DIR / "train"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from metrics import aggregate_metrics, score_example
from model_loader import (
    DEFAULT_MODEL_ID,
    collect_stop_token_ids,
    load_ling3_model_and_tokenizer,
)
from plot_comparison import plot_comparison_chart
from prompts import build_messages


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def _format_prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    messages = build_messages(
        conversation_history=row["conversation_history"],
        context_items=row["context_items"],
        available_subagents=row["available_subagents"],
        user_request=row["user_request"],
        target_decision=None,
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.inference_mode()
def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    eos_ids: list[int],
    max_new_tokens: int,
    use_cache: bool,
) -> list[dict[str, Any]]:
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    prompt_width = input_ids.shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=use_cache,
        eos_token_id=eos_ids or None,
        pad_token_id=tokenizer.pad_token_id,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    for seq in out_ids:
        gen_tokens = seq[prompt_width:]
        # Strip trailing pad/eos tokens for accurate generated token count
        non_pad = [
            int(t)
            for t in gen_tokens.tolist()
            if t != tokenizer.pad_token_id and (not eos_ids or t not in eos_ids)
        ]
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        results.append(
            {
                "raw_output": raw_text,
                "gen_tokens": max(1, len(non_pad)),
                "batch_elapsed_ms": elapsed_ms,
                "batch_size": len(prompts),
            }
        )
    return results


def evaluate_arm(
    arm_name: str,
    test_rows: list[dict[str, Any]],
    pred_path: Path,
    model_id: str,
    source: str,
    precision: str,
    adapter_path: Path | None,
    batch_size: int,
    max_new_tokens: int,
    latency_probe_n: int,
    use_cache: bool,
    cache_dir: str | None,
    overwrite: bool,
) -> dict[str, Any]:
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if pred_path.exists() and not overwrite:
        for rec in _load_jsonl(pred_path):
            existing[rec["id"]] = rec
        print(
            f"[Eval:{arm_name}] Resuming from {len(existing)}/{len(test_rows)} cached predictions"
        )

    pending = [r for r in test_rows if r["id"] not in existing]
    model_meta: dict[str, Any] = {}
    probe_latencies_ms: list[float] = []
    probe_gen_tokens: list[int] = []

    if pending or (latency_probe_n > 0 and not existing):
        model, tokenizer, model_meta = load_ling3_model_and_tokenizer(
            model_id=model_id,
            source=source,
            precision=precision,
            adapter_path=str(adapter_path) if adapter_path else None,
            merge_adapter=(precision != "4bit"),
            for_training=False,
            cache_dir=cache_dir,
        )
        eos_ids = collect_stop_token_ids(tokenizer)

        # bs=1 latency probe on first N samples (warmup 1 sample first)
        probe_rows = test_rows[: min(latency_probe_n, len(test_rows))]
        if probe_rows:
            _ = _generate_batch(
                model,
                tokenizer,
                [_format_prompt(tokenizer, probe_rows[0])],
                eos_ids,
                min(32, max_new_tokens),
                use_cache=use_cache,
            )
            for row in probe_rows:
                out = _generate_batch(
                    model,
                    tokenizer,
                    [_format_prompt(tokenizer, row)],
                    eos_ids,
                    max_new_tokens,
                    use_cache=use_cache,
                )[0]
                probe_latencies_ms.append(out["batch_elapsed_ms"])
                probe_gen_tokens.append(out["gen_tokens"])

        # Run full pending set with OOM fallback
        with pred_path.open(
            "a" if existing and not overwrite else "w", encoding="utf-8"
        ) as fout:
            idx = 0
            total = len(pending)
            while idx < total:
                chunk = pending[idx : idx + batch_size]
                prompts = [_format_prompt(tokenizer, r) for r in chunk]
                try:
                    outs = _generate_batch(
                        model,
                        tokenizer,
                        prompts,
                        eos_ids,
                        max_new_tokens,
                        use_cache=use_cache,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(
                        f"[Eval:{arm_name}] OOM at batch_size={len(chunk)}; retrying bs=1"
                    )
                    outs = []
                    for single_prompt in prompts:
                        outs.extend(
                            _generate_batch(
                                model,
                                tokenizer,
                                [single_prompt],
                                eos_ids,
                                max_new_tokens,
                                use_cache=use_cache,
                            )
                        )

                for row, out in zip(chunk, outs):
                    scored = score_example(
                        pred_raw=out["raw_output"],
                        gold_decision=row["target_decision"],
                        available_subagents=row["available_subagents"],
                        context_annotations=row["context_annotations"],
                        example_id=row["id"],
                        domain=row["domain"],
                        language=row["language"],
                    )
                    record = {
                        "id": row["id"],
                        "domain": row["domain"],
                        "language": row["language"],
                        "raw_output": out["raw_output"],
                        "gen_tokens": out["gen_tokens"],
                        "per_req_ms_batched": round(
                            out["batch_elapsed_ms"] / out["batch_size"], 2
                        ),
                        "score": scored,
                    }
                    existing[row["id"]] = record
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                idx += len(chunk)
                if idx % max(batch_size * 4, 20) == 0 or idx == total:
                    print(
                        f"[Eval:{arm_name}] Progress: {len(existing)}/{len(test_rows)}"
                    )

        # Release GPU memory cleanly before loading the next arm
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ordered_records = [existing[r["id"]] for r in test_rows]
    scored_rows = [rec["score"] for rec in ordered_records]
    metrics = aggregate_metrics(scored_rows)

    all_gen_tokens = [rec["gen_tokens"] for rec in ordered_records]
    latency_stats = {
        "probe_samples": len(probe_latencies_ms),
        "bs1_mean_ms": round(sum(probe_latencies_ms) / len(probe_latencies_ms), 2)
        if probe_latencies_ms
        else None,
        "bs1_p95_ms": _percentile(probe_latencies_ms, 95.0)
        if probe_latencies_ms
        else None,
        "bs1_tok_per_sec": (
            round(sum(probe_gen_tokens) / (sum(probe_latencies_ms) / 1000.0), 2)
            if probe_latencies_ms and sum(probe_latencies_ms) > 0
            else None
        ),
        "mean_gen_tokens": round(sum(all_gen_tokens) / len(all_gen_tokens), 2),
    }

    return {
        "arm": arm_name,
        "adapter": str(adapter_path) if adapter_path else None,
        "model_meta": model_meta,
        "latency": latency_stats,
        "metrics": metrics,
        "predictions_file": str(pred_path),
    }


def print_comparison_table(summary: dict[str, Any]) -> None:
    if "base" not in summary or "finetuned" not in summary:
        return
    b = summary["base"]["metrics"]["overall"]
    f = summary["finetuned"]["metrics"]["overall"]
    rows = [
        ("JSON Valid Rate", b["json_valid_rate"], f["json_valid_rate"]),
        (
            "Route Action Accuracy",
            b["route_action_accuracy"],
            f["route_action_accuracy"],
        ),
        (
            "Execution Mode Accuracy",
            b["execution_mode_accuracy"],
            f["execution_mode_accuracy"],
        ),
        ("Target Subagent F1", b["target_subagent_f1"], f["target_subagent_f1"]),
        (
            "Hallucinated Subagent Rate (↓)",
            b["hallucinated_subagent_rate"],
            f["hallucinated_subagent_rate"],
        ),
        ("Context Isolation F1", b["context_isolation_f1"], f["context_isolation_f1"]),
        (
            "Context Leakage Rate (↓)",
            b["context_leakage_rate"],
            f["context_leakage_rate"],
        ),
        (
            "Sensitive Secret Leakage (↓)",
            b["sensitive_leakage_rate"],
            f["sensitive_leakage_rate"],
        ),
        (
            "Strict Decision Match",
            b["strict_decision_match"],
            f["strict_decision_match"],
        ),
    ]
    print(
        "\n=== Base vs Fine-Tuned OOD Test Comparison (n={}) ===".format(
            b["num_examples"]
        )
    )
    print(f"{'Metric':34s} | {'Base':>8s} | {'Fine-Tuned':>10s} | {'Delta':>9s}")
    print("-" * 70)
    for label, bv, fv in rows:
        delta = (fv - bv) * 100.0
        sign = "+" if delta >= 0 else ""
        print(
            f"{label:34s} | {bv * 100:7.2f}% | {fv * 100:9.2f}% | {sign}{delta:7.2f}pp"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate Ling-3.0-tiny Subagent Delegation Router."
    )
    ap.add_argument(
        "--mode", choices=["base", "finetuned", "compare"], default="compare"
    )
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument(
        "--source", choices=["modelscope", "huggingface"], default="modelscope"
    )
    ap.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--adapter", type=Path, default=RECIPE_DIR / "outputs" / "adapter")
    ap.add_argument(
        "--test-file", type=Path, default=RECIPE_DIR / "data" / "test.jsonl"
    )
    ap.add_argument("--out-dir", type=Path, default=RECIPE_DIR / "outputs")
    ap.add_argument("--results-dir", type=Path, default=RECIPE_DIR / "results")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--latency-probe-n", type=int, default=20)
    ap.add_argument(
        "--limit", type=int, default=0, help="Evaluate only first N examples (0=all)"
    )
    ap.add_argument("--no-kv-cache", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    test_rows = _load_jsonl(args.test_file)
    if args.limit > 0:
        test_rows = test_rows[: args.limit]
    print(f"[Eval] Loaded {len(test_rows)} test examples from {args.test_file}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.results_dir / "eval_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists() and not args.overwrite:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    summary["test_file"] = str(args.test_file)
    summary["num_test_examples"] = len(test_rows)

    if args.mode in ("base", "compare"):
        summary["base"] = evaluate_arm(
            arm_name="base",
            test_rows=test_rows,
            pred_path=args.out_dir / "preds_base.jsonl",
            model_id=args.model_id,
            source=args.source,
            precision=args.precision,
            adapter_path=None,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            latency_probe_n=args.latency_probe_n,
            use_cache=not args.no_kv_cache,
            cache_dir=args.cache_dir,
            overwrite=args.overwrite,
        )

    if args.mode in ("finetuned", "compare"):
        if not args.adapter.exists():
            raise FileNotFoundError(
                f"LoRA adapter directory not found at {args.adapter}. "
                "Run `python train/train_lora.py` first or pass `--adapter <path>`."
            )
        summary["finetuned"] = evaluate_arm(
            arm_name="finetuned",
            test_rows=test_rows,
            pred_path=args.out_dir / "preds_finetuned.jsonl",
            model_id=args.model_id,
            source=args.source,
            precision=args.precision,
            adapter_path=args.adapter,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            latency_probe_n=args.latency_probe_n,
            use_cache=not args.no_kv_cache,
            cache_dir=args.cache_dir,
            overwrite=args.overwrite,
        )

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[Eval] Saved evaluation summary to {summary_path}")

    if "base" in summary and "finetuned" in summary:
        print_comparison_table(summary)
        chart_path = plot_comparison_chart(summary, args.results_dir / "comparison.png")
        print(f"[Eval] Saved comparison chart to {chart_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
