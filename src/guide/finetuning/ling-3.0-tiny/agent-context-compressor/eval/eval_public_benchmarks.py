"""Evaluate Ling-Compress against public benchmarks (LongBench & RULER) and baselines.

Supports comparing:
- `none`: Raw context passed through unchanged
- `oracle`: Upper-bound reference using ground-truth `gold_blocks`
- `bm25`: Zero-GPU BM25 block retrieval baseline
- `head_tail`: Zero-GPU head+tail truncation baseline
- `ling_compress`: Ling-3.0-tiny (base / SFT / GRPO) via OpenAI-compatible server
- `llmlingua2`: Optional Microsoft LLMLingua-2 token-pruning baseline (`pip install llmlingua`)

Upgraded statistical guarantees:
- Word-boundary `safe_answer_survival` (excludes ambiguous short/boolean answers like `yes`/`no`).
- True micro token savings (`1 - sum(comp_tokens) / sum(orig_tokens)`).
- Tracks `fallback_rate%`, `strict_json_rate%`, and separates raw-model vs system-fallback survival.
- Persists per-sample `predictions.jsonl` alongside summary JSON.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from eval.baselines import bm25_select_blocks, head_tail_select_blocks
from eval.metrics import micro_token_savings, percentile, safe_answer_survival
from ling_compress.chunkers import chunk_document, estimate_tokens
from ling_compress.middleware import ContextCompressor
from ling_compress.schema import CompressorOutput, reconstruct_context

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Official SQuAD / LongBench English answer normalization."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def qa_f1_score(prediction: str, ground_truths: list[str]) -> float:
    """Official LongBench max-over-references token F1 for multi-doc QA."""
    if not ground_truths:
        return 0.0
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if not pred_tokens or not gt_tokens:
            best = max(best, float(pred_tokens == gt_tokens))
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_tokens)
        rec = num_same / len(gt_tokens)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def code_sim_score(prediction: str, ground_truths: list[str]) -> float:
    """Official-style LongBench RepoBench-P / LCC first-code-line sequence similarity."""
    if not ground_truths:
        return 0.0
    first_line = ""
    for line in prediction.splitlines():
        s = line.strip()
        if s and not s.startswith(("```", "#", "//")):
            first_line = s
            break
    return max(
        difflib.SequenceMatcher(None, first_line, gt.strip()).ratio()
        for gt in ground_truths
    )


def ruler_match_score(prediction: str, ground_truths: list[str]) -> float:
    """Official RULER recall: fraction of required target strings appearing in prediction."""
    if not ground_truths:
        return 0.0
    pred_low = prediction.lower()
    hits = sum(1 for gt in ground_truths if gt.lower() in pred_low)
    return hits / len(ground_truths)


def answer_survival_score(compressed_text: str, gold_answers: list[str], benchmark: str) -> float:
    """Backward-compatible wrapper returning 0.0 when no eligible answer exists."""
    val = safe_answer_survival(compressed_text, gold_answers, benchmark)
    return 0.0 if val is None else val


def score_downstream_prediction(prediction: str, rec: dict[str, Any]) -> float:
    benchmark = rec.get("benchmark", "")
    subtask = rec.get("subtask", "")
    gold_answers = rec.get("gold_answers", [])
    if benchmark == "ruler":
        return ruler_match_score(prediction, gold_answers)
    if subtask in ("repobench-p", "lcc"):
        return code_sim_score(prediction, gold_answers)
    return qa_f1_score(prediction, gold_answers)


def _run_compressor(
    method: str,
    rec: dict[str, Any],
    ling_client: ContextCompressor | None,
    llmlingua_compressor: Any | None,
    llmlingua_rate: float,
    budget_frac: float,
) -> dict[str, Any]:
    raw_text = rec["raw_text"]
    modality = rec["modality"]
    blocks = chunk_document(raw_text, modality=modality)
    orig_tokens = sum(b.approx_tokens for b in blocks) if blocks else estimate_tokens(raw_text, modality=modality)
    t0 = time.perf_counter()

    if method == "none":
        return {
            "sys_text": raw_text,
            "raw_text_out": raw_text,
            "orig_tokens": orig_tokens,
            "raw_comp_tokens": orig_tokens,
            "sys_comp_tokens": orig_tokens,
            "strict_json": True,
            "fallback": False,
            "fallback_reason": None,
            "latency_ms": 0.0,
        }

    if method in ("oracle", "bm25", "head_tail"):
        if method == "oracle":
            kept = rec.get("gold_blocks") or ([blocks[0].block_id] if blocks else [])
        elif method == "bm25":
            kept = bm25_select_blocks(rec["query"], blocks, max_token_frac=budget_frac)
        else:
            kept = head_tail_select_blocks(blocks, max_token_frac=budget_frac)

        out = CompressorOutput(
            modality=modality,
            relevance="high" if kept else "none",
            kept_blocks=kept,
            key_facts=[],
            missing_info=None if kept else "no blocks selected",
        )
        compressed, stats = reconstruct_context(blocks, out, mode="pure_pointer")
        ms = (time.perf_counter() - t0) * 1000.0
        comp_tok = int(stats["compressed_tokens"])
        return {
            "sys_text": compressed,
            "raw_text_out": compressed,
            "orig_tokens": orig_tokens,
            "raw_comp_tokens": comp_tok,
            "sys_comp_tokens": comp_tok,
            "strict_json": True,
            "fallback": False,
            "fallback_reason": None,
            "latency_ms": ms,
        }

    if method == "ling_compress":
        assert ling_client is not None
        res = ling_client.compress(
            query=rec["query"],
            raw_tool_output=raw_text,
            modality=modality,
            force=True,
        )
        strict = bool(res.parse_diagnostics and res.parse_diagnostics.strict_json_only)
        return {
            "sys_text": res.compressed_text,
            "raw_text_out": "" if res.fallback_to_raw else res.compressed_text,
            "orig_tokens": res.original_tokens,
            "raw_comp_tokens": res.compressed_tokens,
            "sys_comp_tokens": res.compressed_tokens,
            "strict_json": strict,
            "fallback": res.fallback_to_raw,
            "fallback_reason": res.fallback_reason,
            "latency_ms": res.latency_ms,
        }

    if method == "llmlingua2":
        assert llmlingua_compressor is not None
        out = llmlingua_compressor.compress_prompt(
            raw_text,
            rate=llmlingua_rate,
            force_tokens=["\n", ".", "?", ":", "{", "}", "[", "]"],
        )
        comp_text = str(out.get("compressed_prompt", ""))
        ms = (time.perf_counter() - t0) * 1000.0
        comp_tok = estimate_tokens(comp_text, modality=modality)
        return {
            "sys_text": comp_text,
            "raw_text_out": comp_text,
            "orig_tokens": orig_tokens,
            "raw_comp_tokens": comp_tok,
            "sys_comp_tokens": comp_tok,
            "strict_json": True,
            "fallback": False,
            "fallback_reason": None,
            "latency_ms": ms,
        }

    raise ValueError(f"Unsupported compression method: {method}")


def _call_downstream(client: OpenAI, model: str, query: str, context: str, subtask: str) -> str:
    if subtask in ("repobench-p", "lcc"):
        prompt = (
            "Complete the next single line of code based strictly on the provided repository context. "
            "Output ONLY the code line.\n\n"
            f"Context:\n{context}\n\nQuery:\n{query}\n"
        )
    else:
        prompt = (
            "Answer the question concisely based strictly on the provided context. "
            "Output ONLY the short answer.\n\n"
            f"Context:\n{context}\n\nQuestion:\n{query}\n"
        )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=128,
    )
    return (resp.choices[0].message.content or "").strip()


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    sav = micro_token_savings(
        [r["orig_tokens"] for r in rows],
        [r["sys_comp_tokens"] for r in rows],
    )
    raw_surv_vals = [r["raw_survival_pct"] for r in rows if r["raw_survival_pct"] is not None]
    sys_surv_vals = [r["sys_survival_pct"] for r in rows if r["sys_survival_pct"] is not None]
    down_vals = [r["downstream_pct"] for r in rows if r["downstream_pct"] is not None]
    lats = [r["latency_ms"] for r in rows]

    return {
        "count": len(rows),
        "survival_evaluated": len(sys_surv_vals),
        "survival_excluded": len(rows) - len(sys_surv_vals),
        "effective_compression_ratio": sav["effective_compression_ratio"],
        "token_saved_pct": sav["token_saved_pct"],
        "strict_json_rate": round(100.0 * sum(r["strict_json"] for r in rows) / n, 2),
        "fallback_rate": round(100.0 * sum(r["fallback"] for r in rows) / n, 2),
        "raw_answer_survival_pct": round(statistics.mean(raw_surv_vals), 2) if raw_surv_vals else None,
        "system_answer_survival_pct": round(statistics.mean(sys_surv_vals), 2) if sys_surv_vals else None,
        "downstream_score_pct": round(statistics.mean(down_vals), 2) if down_vals else None,
        "mean_latency_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "p95_latency_ms": round(percentile(lats, 95.0), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate compressors on LongBench & RULER.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=["none", "oracle", "bm25", "head_tail", "ling_compress", "llmlingua2"],
        default="ling_compress",
    )
    parser.add_argument("--compressor-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--compressor-model", type=str, default="Ling-3.0-tiny")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--prompt-mode", choices=["pure_pointer", "hybrid"], default="pure_pointer")
    parser.add_argument("--budget-frac", type=float, default=0.20, help="Token budget fraction for bm25/head_tail.")
    parser.add_argument("--llmlingua-rate", type=float, default=0.2)
    parser.add_argument("--downstream-url", type=str, default="")
    parser.add_argument("--downstream-model", type=str, default="")
    parser.add_argument("--downstream-api-key", type=str, default="")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/eval_public.json"))
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    ling_client = (
        ContextCompressor(
            base_url=args.compressor_url,
            model=args.compressor_model,
            min_tokens_to_compress=0,
            enable_thinking=args.enable_thinking,
            mode=args.prompt_mode,
        )
        if args.method == "ling_compress"
        else None
    )

    llmlingua_compressor = None
    if args.method == "llmlingua2":
        try:
            from llmlingua import PromptCompressor
        except ImportError as exc:
            raise RuntimeError("Install llmlingua to run --method llmlingua2") from exc
        llmlingua_compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
            use_llmlingua2=True,
        )

    downstream_client = (
        OpenAI(base_url=args.downstream_url, api_key=args.downstream_api_key or "local-key")
        if args.downstream_url
        else None
    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_rows: list[dict[str, Any]] = []
    pred_file = args.output_json.with_suffix(".predictions.jsonl")
    pred_file.parent.mkdir(parents=True, exist_ok=True)

    with pred_file.open("w", encoding="utf-8") as fout:
        for rec in records:
            res = _run_compressor(
                method=args.method,
                rec=rec,
                ling_client=ling_client,
                llmlingua_compressor=llmlingua_compressor,
                llmlingua_rate=args.llmlingua_rate,
                budget_frac=args.budget_frac,
            )
            gold_ans = rec.get("gold_answers", [])
            bench = rec.get("benchmark", "")

            raw_surv = safe_answer_survival(res["raw_text_out"], gold_ans, bench)
            sys_surv = safe_answer_survival(res["sys_text"], gold_ans, bench)

            downstream_pct: float | None = None
            if downstream_client is not None:
                pred = _call_downstream(
                    downstream_client, args.downstream_model, rec["query"], res["sys_text"], rec.get("subtask", "")
                )
                downstream_pct = 100.0 * score_downstream_prediction(pred, rec)

            row = {
                "id": rec["id"],
                "subtask": rec.get("subtask", "unknown"),
                "length_bucket": rec.get("length_bucket", "?"),
                "orig_tokens": res["orig_tokens"],
                "raw_comp_tokens": res["raw_comp_tokens"],
                "sys_comp_tokens": res["sys_comp_tokens"],
                "strict_json": res["strict_json"],
                "fallback": res["fallback"],
                "fallback_reason": res["fallback_reason"],
                "raw_survival_pct": None if raw_surv is None else round(100.0 * raw_surv, 2),
                "sys_survival_pct": None if sys_surv is None else round(100.0 * sys_surv, 2),
                "downstream_pct": None if downstream_pct is None else round(downstream_pct, 2),
                "latency_ms": round(res["latency_ms"], 2),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            grouped[f"{row['subtask']}@{row['length_bucket']}"].append(row)
            all_rows.append(row)

    report = {
        "method": args.method,
        "dataset": str(args.dataset),
        "overall": _summarize_rows(all_rows),
        "by_slice": {k: _summarize_rows(v) for k, v in sorted(grouped.items())},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    ov = report["overall"]

    def fmt_opt(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.2f}%"

    print(f"\n### Public Benchmark Eval — method=`{args.method}` ({args.dataset.name})\n")
    print("| Slice | N | Ratio | Micro Saved% | Fallback% | Raw Surv% | Sys Surv% | Excl | Downstream% | P95(ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    print(
        f"| **Overall** | {ov['count']} | {ov['effective_compression_ratio']}x | {ov['token_saved_pct']}% | "
        f"{ov['fallback_rate']}% | {fmt_opt(ov['raw_answer_survival_pct'])} | "
        f"{fmt_opt(ov['system_answer_survival_pct'])} | {ov['survival_excluded']} | "
        f"{fmt_opt(ov['downstream_score_pct'])} | {ov['p95_latency_ms']} |"
    )
    for key, m in report["by_slice"].items():
        print(
            f"| `{key}` | {m['count']} | {m['effective_compression_ratio']}x | {m['token_saved_pct']}% | "
            f"{m['fallback_rate']}% | {fmt_opt(m['raw_answer_survival_pct'])} | "
            f"{fmt_opt(m['system_answer_survival_pct'])} | {m['survival_excluded']} | "
            f"{fmt_opt(m['downstream_score_pct'])} | {m['p95_latency_ms']} |"
        )
    print(f"\nSaved report to {args.output_json} (per-sample: {pred_file})")


if __name__ == "__main__":
    main()
