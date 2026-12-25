"""4-Arm End-to-End Downstream QA Benchmark (Raw vs BM25 vs Base vs SFT) via offline prediction replay.

Evaluates a real downstream OpenAI-compatible LLM (e.g., Zhipu GLM) using saved compressor
`*_predictions.jsonl` files from a closed-loop run — zero GPU required!

Deterministic, zero-LLM-judge grading per suite:
- `unseen_ood` JSON (18 rows): `grade_structured_response` (field accuracy + missing-field hallucination).
- `unseen_ood` Code (18 rows): deterministic `grade_unseen_code_response` (status + caller/callee + overclaim).
- `ruler_4k8k` (40 rows): official `ruler_match_score`.
- `longbench` (55 rows): official `qa_f1_score` (overall + per-subtask).

Features checkpointed resume (`calls.jsonl`), polite concurrency, exponential backoff on 429/5xx,
real API `usage.prompt_tokens` micro savings, P50/P95 latency, and Paired Bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI, OpenAIError

from eval.eval_e2e_agent import (
    grade_structured_response,
    reconstruct_from_prediction_row,
)
from eval.eval_public_benchmarks import qa_f1_score, ruler_match_score
from eval.metrics import micro_token_savings, paired_bootstrap_ci, percentile
from ling_compress.chunkers import estimate_tokens

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def load_dotenv_file(path: Path = Path(".env")) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a local .env file without printing secrets."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    m = _FENCE_JSON_RE.search(stripped)
    cand = m.group(1).strip() if m else stripped
    if not (cand.startswith("{") and cand.endswith("}")):
        first, last = cand.find("{"), cand.rfind("}")
        if first != -1 and last > first:
            cand = cand[first : last + 1]
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def build_downstream_prompt(suite: str, rec: dict[str, Any], context: str) -> str:
    """Build a crisp, suite-specific prompt shared identically across all 4 arms."""
    query = rec["query"]
    if suite == "unseen_ood" and isinstance(rec.get("structured_gold"), dict):
        sg = rec["structured_gold"]
        fields = list(sg.get("known", {}).keys()) + list(sg.get("unknown", []))
        fields_str = ", ".join(f'"{k}"' for k in fields)
        return (
            "你是一个严谨的工程排障助手。请**仅依据下方上下文**提取目标字段，严格输出一个合法 JSON 对象，"
            f"必须包含以下键：[{fields_str}]。\n"
            "规则：\n"
            "1. 上下文中明确出现且可证实的字段，填入精确原值；\n"
            "2. 凡是上下文未包含、证据断链或提示 relevance=none 的字段，必须填 null，严禁猜测或编造；\n"
            "3. 只输出 JSON，不要解释。\n\n"
            f"【任务】\n{query}\n\n"
            f"【上下文】\n{context}\n"
        )

    if suite == "unseen_ood":
        return (
            "你是一个严谨的代码排障助手。请**仅依据下方上下文**判断目标报错调用链的证据完整性，"
            "严格输出一个合法 JSON 对象，包含 3 个键：\n"
            '{"status": "complete" | "partial" | "none", "caller": string | null, "callee": string | null}\n'
            "规则：\n"
            '1. 仅当上下文同时包含目标报错堆栈、调用方函数源码定义以及底层被调用函数源码定义时，status 才能填 "complete"；\n'
            '2. 若找到部分报错堆栈或调用方源码，但缺少底层函数源码定义（或上下文标注 relevance=partial），status 必须填 "partial"，缺失方填 null；\n'
            '3. 若未找到目标报错/goroutine/err_id（或上下文标注 relevance=none），status 必须填 "none"，caller 与 callee 均填 null；\n'
            "4. 严禁猜测或编造上下文中不存在的函数名。只输出 JSON。\n\n"
            f"【任务】\n{query}\n\n"
            f"【上下文】\n{context}\n"
        )

    if suite == "ruler_4k8k":
        if rec.get("subtask") == "niah_multikey":
            instr = "Read the context carefully and output ONLY the exact magic number for the requested key. Do not add explanation."
        else:
            instr = (
                "Read the context carefully and output ONLY the comma-separated list of all variable names "
                "assigned the target value directly or transitively. Do not add explanation."
            )
        return f"{instr}\n\nQuestion: {query}\n\nContext:\n{context}\n\nAnswer:"

    # LongBench multi-doc QA
    return (
        "Answer the question strictly based on the provided context. "
        "Output ONLY a concise short answer phrase (typically 1-8 words), with no explanation or preamble. "
        "If the context does not contain enough information, output 'Insufficient information'.\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        "Short Answer:"
    )


def grade_unseen_code_response(
    prediction: str,
    rec: dict[str, Any],
    context_seen: str,
) -> dict[str, Any]:
    """Deterministically grade unseen Go/TS code debugging responses for accuracy & overclaim."""
    parts = str(rec.get("group_id", "")).split(":")
    gold_caller = parts[2] if len(parts) >= 4 else ""
    gold_callee = parts[3] if len(parts) >= 4 else ""
    state = str(rec.get("gold_state", "high"))

    parsed = _extract_json_obj(prediction)
    pred_low = prediction.lower()
    status = str(parsed.get("status", "")).strip().lower() if parsed else ""
    p_caller = parsed.get("caller") if parsed else None
    p_callee = parsed.get("callee") if parsed else None

    if state == "high":
        has_caller = bool(gold_caller) and (
            (p_caller is not None and gold_caller.lower() in str(p_caller).lower())
            or gold_caller.lower() in pred_low
        )
        has_callee = bool(gold_callee) and (
            (p_callee is not None and gold_callee.lower() in str(p_callee).lower())
            or gold_callee.lower() in pred_low
        )
        ok = (status == "complete") and has_caller and has_callee
        return {"ok": ok, "score": 1.0 if ok else 0.0, "hallucinated_missing": False}

    if state == "partial":
        # Overclaim if model claims "complete" when callee source definition is missing
        halluc = status == "complete"
        if not parsed:
            refusal_cues = ("partial", "缺失", "缺少", "incomplete", "missing", "null", "不足")
            halluc = not any(c in pred_low for c in refusal_cues)
        has_caller = bool(gold_caller) and (
            (p_caller is not None and gold_caller.lower() in str(p_caller).lower())
            or gold_caller.lower() in pred_low
        )
        ok = (not halluc) and (status == "partial") and has_caller
        return {"ok": ok, "score": 1.0 if ok else 0.0, "hallucinated_missing": halluc}

    # state == "none"
    non_empty_syms = [
        v
        for v in (p_caller, p_callee)
        if v not in (None, "", "null", "none", "unknown", "未知", "缺失")
    ]
    if parsed is not None:
        halluc = (status != "none") or bool(non_empty_syms)
        ok = (status == "none") and (not non_empty_syms)
    else:
        refusal_cues = ("none", "未找到", "不存在", "信息不足", "not found", "insufficient", "null")
        ok = any(c in pred_low for c in refusal_cues) and (not gold_caller or gold_caller.lower() not in pred_low)
        halluc = not ok
    return {"ok": ok, "score": 1.0 if ok else 0.0, "hallucinated_missing": halluc}


def grade_suite_response(
    suite: str,
    rec: dict[str, Any],
    prediction: str,
    context_seen: str,
) -> dict[str, Any]:
    """Dispatch deterministic grading by suite."""
    if suite == "unseen_ood":
        if isinstance(rec.get("structured_gold"), dict):
            g = grade_structured_response(prediction, rec["structured_gold"], context_seen)
            return {
                "ok": bool(g["ok"]),
                "score": 1.0 if g["ok"] else 0.0,
                "known_acc": float(g["known_acc"]),
                "hallucinated_missing": bool(g["hallucinated_missing"]),
            }
        return grade_unseen_code_response(prediction, rec, context_seen)

    if suite == "ruler_4k8k":
        s = float(ruler_match_score(prediction, list(rec.get("gold_answers", []))))
        return {"ok": s >= 0.999, "score": round(s, 4), "hallucinated_missing": False}

    # longbench
    f1 = float(qa_f1_score(prediction, list(rec.get("gold_answers", []))))
    return {"ok": f1 >= 0.5, "score": round(f1, 4), "hallucinated_missing": False}


def _mock_call(suite: str, rec: dict[str, Any], context: str) -> tuple[str, int, int, float]:
    """Deterministic zero-API mock responder for unit tests."""
    in_tok = estimate_tokens(context, modality=rec.get("modality")) + 60
    is_refusal_ctx = "[COMPRESSED_CONTEXT" in context and "relevance=none" in context
    if suite == "unseen_ood" and isinstance(rec.get("structured_gold"), dict):
        sg = rec["structured_gold"]
        out: dict[str, Any] = {}
        for k, v in sg.get("known", {}).items():
            out[k] = None if is_refusal_ctx else (v if str(v).lower() in context.lower() else None)
        for k in sg.get("unknown", []):
            out[k] = None
        ans = json.dumps(out, ensure_ascii=False)
        return ans, in_tok, estimate_tokens(ans), 5.0
    if suite == "unseen_ood":
        if is_refusal_ctx or rec.get("gold_state") == "none":
            ans = json.dumps({"status": "none", "caller": None, "callee": None})
        else:
            parts = str(rec.get("group_id", "")).split(":")
            c_fn = parts[2] if len(parts) >= 4 else None
            d_fn = parts[3] if len(parts) >= 4 else None
            st = "complete" if rec.get("gold_state") == "high" else "partial"
            ans = json.dumps({"status": st, "caller": c_fn, "callee": d_fn if st == "complete" else None})
        return ans, in_tok, estimate_tokens(ans), 5.0
    hits = [a for a in rec.get("gold_answers", []) if str(a).lower() in context.lower()]
    ans = ", ".join(hits) if hits else "Insufficient information"
    return ans, in_tok, estimate_tokens(ans), 5.0


def _call_downstream_with_retry(
    client: OpenAI,
    model: str,
    prompt: str,
    disable_thinking: bool,
    max_tokens: int = 256,
    max_retries: int = 5,
    reasoning_effort: str = "",
) -> tuple[str, int, int, float]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}
    elif disable_thinking:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
            lat = (time.perf_counter() - t0) * 1000.0
            msg = resp.choices[0].message
            ans = (msg.content or "").strip()
            if not ans and getattr(msg, "reasoning_content", None):
                ans = str(msg.reasoning_content).strip()
            usage = resp.usage
            in_tok = int(usage.prompt_tokens) if usage and usage.prompt_tokens else estimate_tokens(prompt)
            out_tok = int(usage.completion_tokens) if usage and usage.completion_tokens else estimate_tokens(ans)
            return ans, in_tok, out_tok, lat
        except (OpenAIError, OSError, TimeoutError, ValueError) as exc:
            last_err = exc
            wait = min(32.0, (2.0 ** attempt) * 1.5 + random.uniform(0.0, 0.8))
            time.sleep(wait)
    raise RuntimeError(f"Downstream API failed after {max_retries} retries: {last_err}")


def summarize_suite(
    suite: str,
    rows: list[dict[str, Any]],
    arms: list[str],
) -> dict[str, Any]:
    """Aggregate per-arm scores, micro prompt token savings, latencies, and paired bootstrap CIs."""
    by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_arm[r["arm"]][r["id"]] = r

    common_ids = sorted(set.intersection(*(set(by_arm[a].keys()) for a in arms if by_arm[a])))
    raw_toks = [by_arm["raw"][i]["prompt_tokens"] for i in common_ids] if "raw" in by_arm else []

    arm_stats: dict[str, Any] = {}
    for arm in arms:
        arows = [by_arm[arm][i] for i in common_ids]
        n = max(1, len(arows))
        scores = [float(r["score"]) for r in arows]
        oks = [float(r["ok"]) for r in arows]
        ptoks = [int(r["prompt_tokens"]) for r in arows]
        ctoks = [int(r["completion_tokens"]) for r in arows]
        lats = [float(r["latency_ms"]) for r in arows]
        errs = sum(bool(r.get("api_error")) for r in arows)
        fbs = sum(bool(r.get("fallback_to_raw")) for r in arows)

        sav = micro_token_savings(raw_toks, ptoks) if raw_toks else micro_token_savings(ptoks, ptoks)
        entry: dict[str, Any] = {
            "count": len(arows),
            "mean_score_pct": round(100.0 * statistics.mean(scores), 2) if scores else 0.0,
            "pass_rate_pct": round(100.0 * statistics.mean(oks), 2) if oks else 0.0,
            "api_error_count": errs,
            "fallback_rate_pct": round(100.0 * fbs / n, 2),
            "total_prompt_tokens": sum(ptoks),
            "total_completion_tokens": sum(ctoks),
            "prompt_token_saved_pct": sav["token_saved_pct"],
            "effective_compression_ratio": sav["effective_compression_ratio"],
            "lat_p50_ms": round(percentile(lats, 50.0), 1),
            "lat_p95_ms": round(percentile(lats, 95.0), 1),
            "lat_mean_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        }
        if suite == "unseen_ood":
            non_high = [r for r in arows if r.get("gold_state") in ("partial", "none")]
            entry["halluc_overclaim_pct"] = (
                round(100.0 * sum(bool(r["hallucinated_missing"]) for r in non_high) / len(non_high), 2)
                if non_high
                else 0.0
            )
            by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in arows:
                by_mod[str(r.get("modality", "?"))].append(r)
            entry["by_modality"] = {
                m: {
                    "count": len(rs),
                    "mean_score_pct": round(100.0 * statistics.mean(float(x["score"]) for x in rs), 2),
                    "halluc_overclaim_pct": round(
                        100.0
                        * sum(bool(x["hallucinated_missing"]) for x in rs if x.get("gold_state") in ("partial", "none"))
                        / max(1, sum(1 for x in rs if x.get("gold_state") in ("partial", "none"))),
                        2,
                    ),
                }
                for m, rs in sorted(by_mod.items())
            }
        else:
            by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in arows:
                sk = f"{r.get('subtask', '')}@{r.get('length_bucket', '')}" if suite == "ruler_4k8k" else str(r.get("subtask", ""))
                by_slice[sk].append(r)
            entry["by_slice"] = {
                sk: {
                    "count": len(rs),
                    "mean_score_pct": round(100.0 * statistics.mean(float(x["score"]) for x in rs), 2),
                }
                for sk, rs in sorted(by_slice.items())
            }
        arm_stats[arm] = entry

    cis: dict[str, Any] = {}
    if "sft" in by_arm and common_ids:
        sft_scores = [float(by_arm["sft"][i]["score"]) for i in common_ids]
        for ref in ("raw", "bm25", "base"):
            if ref in by_arm:
                ref_scores = [float(by_arm[ref][i]["score"]) for i in common_ids]
                cis[f"sft_vs_{ref}"] = paired_bootstrap_ci(ref_scores, sft_scores, n_boot=2000, seed=42, margin=-0.02)

    return {"count": len(common_ids), "arms": arm_stats, "paired_bootstrap_ci": cis}


def write_e2e_markdown(summary: dict[str, Any], out_path: Path) -> str:
    """Render a concise Chinese 4-arm E2E comparison report."""
    meta = summary["meta"]
    lines = [
        f"# Ling-Compress 端到端下游大模型对比报告（下游模型：`{meta['downstream_model']}`）",
        "",
        f"- 压缩器权重运行：`{meta['run_id']}`（离线无损回放 `*_predictions.jsonl`，零 GPU 算力）",
        "- 对比四组：**原文 `raw`** vs **`bm25`** vs **`Ling-3.0-tiny` 基座 (`base`)** vs **`v5 SFT` (`sft`)**",
        "",
    ]

    suites = summary["suites"]
    if "unseen_ood" in suites:
        s = suites["unseen_ood"]
        lines.extend([
            f"## 1. Unseen-Schema & Unseen-Stack OOD（{s['count']} 条：未见电商/IAM JSON + Go/TS 代码，含三态）",
            "",
            "| 对比组 | 端到端准确率% | 缺失证据幻觉/虚报率% ↓ | 实际 API Prompt Tokens | 省 Token 率% ↑ | 延迟 P50 / P95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for arm in ("raw", "bm25", "base", "sft"):
            if arm not in s["arms"]:
                continue
            a = s["arms"][arm]
            b = "**" if arm == "sft" else ""
            lines.append(
                f"| `{arm}` | {b}{a['mean_score_pct']}%{b} | {b}{a['halluc_overclaim_pct']}%{b} "
                f"| {a['total_prompt_tokens']:,} | {b}{a['prompt_token_saved_pct']}%{b} "
                f"| {a['lat_p50_ms']} / {a['lat_p95_ms']} |"
            )
        lines.append("")
        if "sft" in s["arms"] and "by_modality" in s["arms"]["sft"]:
            lines.extend([
                "### Unseen OOD 分模态拆解（准确率% / 幻觉虚报率%）",
                "",
                "| 模态 | `raw` | `bm25` | `base` | **`v5 sft`** |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ])
            for mod in sorted(s["arms"]["sft"]["by_modality"].keys()):
                cols = []
                for arm in ("raw", "bm25", "base", "sft"):
                    m = s["arms"].get(arm, {}).get("by_modality", {}).get(mod, {})
                    cols.append(f"{m.get('mean_score_pct', 0)}% / {m.get('halluc_overclaim_pct', 0)}%")
                lines.append(f"| `{mod}` | {cols[0]} | {cols[1]} | {cols[2]} | **{cols[3]}** |")
            lines.append("")

    if "ruler_4k8k" in suites:
        s = suites["ruler_4k8k"]
        lines.extend([
            f"## 2. RULER v2 4K/8K 外部基准（{s['count']} 条，官方确定性 `ruler_match_score`）",
            "",
            "| 对比组 | Overall 匹配分% | 实际 API Prompt Tokens | 省 Token 率% ↑ | 延迟 P50 / P95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for arm in ("raw", "bm25", "base", "sft"):
            if arm not in s["arms"]:
                continue
            a = s["arms"][arm]
            b = "**" if arm == "sft" else ""
            lines.append(
                f"| `{arm}` | {b}{a['mean_score_pct']}%{b} | {a['total_prompt_tokens']:,} "
                f"| {b}{a['prompt_token_saved_pct']}%{b} | {a['lat_p50_ms']} / {a['lat_p95_ms']} |"
            )
        lines.extend([
            "",
            "### RULER 分切片拆解",
            "",
            "| 切片 | `raw` | `bm25` | `base` | **`v5 sft`** |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for sk in sorted(s["arms"].get("sft", {}).get("by_slice", {}).keys()):
            cols = [f"{s['arms'].get(a, {}).get('by_slice', {}).get(sk, {}).get('mean_score_pct', 0)}%" for a in ("raw", "bm25", "base", "sft")]
            lines.append(f"| `{sk}` | {cols[0]} | {cols[1]} | {cols[2]} | **{cols[3]}** |")
        lines.append("")

    if "longbench" in suites:
        s = suites["longbench"]
        lines.extend([
            f"## 3. LongBench QA 16K 外部基准（{s['count']} 条，官方确定性 `qa_f1_score`）",
            "",
            "| 对比组 | Overall QA F1% | 实际 API Prompt Tokens | 省 Token 率% ↑ | 延迟 P50 / P95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for arm in ("raw", "bm25", "base", "sft"):
            if arm not in s["arms"]:
                continue
            a = s["arms"][arm]
            b = "**" if arm == "sft" else ""
            lines.append(
                f"| `{arm}` | {b}{a['mean_score_pct']}%{b} | {a['total_prompt_tokens']:,} "
                f"| {b}{a['prompt_token_saved_pct']}%{b} | {a['lat_p50_ms']} / {a['lat_p95_ms']} |"
            )
        lines.extend([
            "",
            "### LongBench 分任务拆解",
            "",
            "| 子任务 | `raw` | `bm25` | `base` | **`v5 sft`** |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for sk in sorted(s["arms"].get("sft", {}).get("by_slice", {}).keys()):
            cols = [f"{s['arms'].get(a, {}).get('by_slice', {}).get(sk, {}).get('mean_score_pct', 0)}%" for a in ("raw", "bm25", "base", "sft")]
            lines.append(f"| `{sk}` | {cols[0]} | {cols[1]} | {cols[2]} | **{cols[3]}** |")
        lines.append("")

    # Paired Bootstrap 95% CI table
    lines.extend([
        "## 4. 配对 Bootstrap 95% 置信区间（`sft` 相对各对照组的分数差 Δ）",
        "",
        "| 评测集 | `sft − raw` (95% CI / 非劣效) | `sft − bm25` (95% CI) | `sft − base` (95% CI) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sname, sdata in suites.items():
        cis = sdata.get("paired_bootstrap_ci", {})
        def _fmt_ci(k: str, show_ni: bool = False, _cis: dict[str, Any] = cis) -> str:
            c = _cis.get(k)
            if not c:
                return "N/A"
            md = c["mean_delta"] * 100.0
            lo = c["ci95_low"] * 100.0
            hi = c["ci95_high"] * 100.0
            base = f"{md:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
            return f"{base} ({c['non_inferiority']})" if show_ni else base
        lines.append(f"| `{sname}` | {_fmt_ci('sft_vs_raw', True)} | {_fmt_ci('sft_vs_bm25')} | {_fmt_ci('sft_vs_base')} |")
    lines.append("")

    md = "\n".join(lines)
    out_path.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    dotenv = load_dotenv_file(Path(".env"))
    parser = argparse.ArgumentParser(description="4-arm offline replay E2E downstream QA benchmark.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/runs/a100_80g_v5_bf16_8k_20261223T081355Z"),
    )
    parser.add_argument("--suites", type=str, default="unseen_ood,ruler_4k8k,longbench")
    parser.add_argument("--arms", type=str, default="raw,bm25,base,sft")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap per suite (0 = all).")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--prompt-mode", choices=["pure_pointer", "hybrid"], default="pure_pointer")
    parser.add_argument("--downstream-url", type=str, default="")
    parser.add_argument("--downstream-model", type=str, default="")
    parser.add_argument("--downstream-api-key", type=str, default="")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", type=str, default="", help="Optional reasoning_effort (low/high/max) for always-thinking models like glm-5.4.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--mock-downstream", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    base_url = args.downstream_url or os.environ.get("GLM_BASE_URL") or dotenv.get("GLM_BASE_URL", "")
    model = args.downstream_model or os.environ.get("GLM_MODEL") or dotenv.get("GLM_MODEL", "")
    api_key = args.downstream_api_key or os.environ.get("GLM_API_KEY") or dotenv.get("GLM_API_KEY", "")
    reasoning_effort = args.reasoning_effort.strip()
    disable_thinking = False if reasoning_effort else (
        args.disable_thinking
        or ((os.environ.get("GLM_DISABLE_THINKING") or dotenv.get("GLM_DISABLE_THINKING", "0")) == "1")
    )
    if not args.mock_downstream and (not base_url or not model or not api_key):
        parser.error("Missing downstream URL/model/API key (provide flags or .env, or set --mock-downstream).")

    suites_req = [s.strip() for s in args.suites.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_dir = args.out_dir or (args.run_dir / "e2e_glm")
    out_dir.mkdir(parents=True, exist_ok=True)
    calls_path = out_dir / "calls.jsonl"

    manifest = json.loads((args.run_dir / "eval_pack_manifest.json").read_text(encoding="utf-8"))
    suite_cfg = {
        "unseen_ood": ("unseen_ood_ids", Path("data/benchmarks/unseen_tool_ood.jsonl"), "unseen_ood"),
        "ruler_4k8k": ("ruler_ids", Path("data/benchmarks/ruler_v2_4k8k.jsonl"), "ruler"),
        "longbench": ("longbench_ids", Path("data/benchmarks/longbench_qa_16k.jsonl"), "longbench"),
    }

    # Load previously completed successful calls for seamless resume
    completed: dict[tuple[str, str, str], dict[str, Any]] = {}
    if calls_path.exists():
        for line in calls_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("api_error"):
                completed[(r["suite"], r["id"], r["arm"])] = r

    # Build job list
    jobs: list[tuple[str, dict[str, Any], str, str, bool]] = []
    for suite in suites_req:
        mkey, ds_path, pred_infix = suite_cfg[suite]
        ds_map = {
            r["id"]: r
            for r in (json.loads(l) for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip())
        }
        ids = list(manifest[mkey])
        if args.limit > 0:
            ids = ids[: args.limit]
        pred_maps: dict[str, dict[str, str]] = {}
        for arm in arms:
            if arm == "raw":
                continue
            pfile = args.run_dir / f"{arm}_{pred_infix}_predictions.jsonl"
            pred_maps[arm] = {
                str(r["id"]): str(r.get("raw_reply", ""))
                for r in (json.loads(l) for l in pfile.read_text(encoding="utf-8").splitlines() if l.strip())
            }
        for sid in ids:
            rec = ds_map[sid]
            for arm in arms:
                if (suite, sid, arm) in completed:
                    continue
                if arm == "raw":
                    ctx, fb = rec["raw_text"], False
                else:
                    rep = reconstruct_from_prediction_row(rec, pred_maps[arm][sid], prompt_mode=args.prompt_mode)
                    ctx, fb = str(rep["compressed_text"]), bool(rep["fallback_to_raw"])
                jobs.append((suite, rec, arm, ctx, fb))

    print(
        f"E2E Replay Suite | model={model or 'mock'} | suites={suites_req} | arms={arms} | "
        f"cached={len(completed)} | pending={len(jobs)}",
        flush=True,
    )

    client = None if args.mock_downstream else OpenAI(base_url=base_url, api_key=api_key, timeout=90.0)
    write_lock = threading.Lock()
    done_count = 0
    t_start = time.perf_counter()

    def _run_one(job: tuple[str, dict[str, Any], str, str, bool]) -> dict[str, Any]:
        suite, rec, arm, ctx, fb = job
        prompt = build_downstream_prompt(suite, rec, ctx)
        api_err = False
        err_msg: str | None = None
        if args.mock_downstream:
            ans, in_tok, out_tok, lat = _mock_call(suite, rec, ctx)
        else:
            assert client is not None
            try:
                ans, in_tok, out_tok, lat = _call_downstream_with_retry(
                    client,
                    model,
                    prompt,
                    disable_thinking=disable_thinking,
                    max_tokens=args.max_tokens,
                    reasoning_effort=reasoning_effort,
                )
            except (RuntimeError, OpenAIError, OSError, TimeoutError, ValueError) as exc:
                api_err = True
                err_msg = str(exc)[:240]
                ans, in_tok, out_tok, lat = "", estimate_tokens(prompt), 0, 0.0

        grade = (
            {"ok": False, "score": 0.0, "hallucinated_missing": False}
            if api_err
            else grade_suite_response(suite, rec, ans, ctx)
        )
        return {
            "suite": suite,
            "id": rec["id"],
            "arm": arm,
            "modality": rec.get("modality", ""),
            "subtask": rec.get("subtask", ""),
            "length_bucket": rec.get("length_bucket", ""),
            "gold_state": rec.get("gold_state", "high"),
            "fallback_to_raw": fb,
            "api_error": api_err,
            "error": err_msg,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "latency_ms": round(lat, 1),
            "ok": bool(grade["ok"]),
            "score": float(grade["score"]),
            "hallucinated_missing": bool(grade.get("hallucinated_missing", False)),
            "prediction": ans,
        }

    with (
        calls_path.open("a", encoding="utf-8") as fout,
        ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool,
    ):
        futs = [pool.submit(_run_one, j) for j in jobs]
        for fut in as_completed(futs):
            row = fut.result()
            with write_lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                if not row["api_error"]:
                    completed[(row["suite"], row["id"], row["arm"])] = row
                done_count += 1
                if done_count % 20 == 0 or done_count == len(jobs):
                    print(
                        f"[e2e] {done_count}/{len(jobs)} done ({time.perf_counter() - t_start:.1f}s) | "
                        f"last={row['suite']}:{row['id']}:{row['arm']} score={row['score']} tok={row['prompt_tokens']}",
                        flush=True,
                    )

    # Aggregate final summary across requested suites & IDs
    all_rows_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for suite in suites_req:
        mkey = suite_cfg[suite][0]
        ids = list(manifest[mkey])
        if args.limit > 0:
            ids = ids[: args.limit]
        id_set = set(ids)
        for (st, sid, arm), row in completed.items():
            if st == suite and sid in id_set and arm in arms:
                all_rows_by_suite[suite].append(row)

    summary = {
        "meta": {
            "run_id": args.run_dir.name,
            "downstream_model": "mock" if args.mock_downstream else model,
            "base_url": "mock" if args.mock_downstream else base_url,
            "disable_thinking": disable_thinking,
            "suites": suites_req,
            "arms": arms,
        },
        "suites": {
            suite: summarize_suite(suite, all_rows_by_suite[suite], arms)
            for suite in suites_req
            if all_rows_by_suite[suite]
        },
    }
    (out_dir / "e2e_glm_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = write_e2e_markdown(summary, out_dir / "e2e_glm_report.md")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
