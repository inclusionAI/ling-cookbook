"""Upgraded End-to-End Agent ROI benchmark with:
1. Stratified sampling across `(modality, gold_state, length_bucket)` (no `[:30]` bias).
2. Deterministic field/grounding grading for `structured_gold` samples (flags missing-field
   hallucinations & ungrounded lucky guesses instead of relying on refusal keywords).
3. Optional independent `--judge-url` / `--judge-model` with judge cost tracked separately.
4. Controlled 2-turn followup (`--enable-followup --max-followups 1`): downstream model may
   issue ONE lookup key against the frozen `followup_snapshot`; never injects gold keys.
5. Full net cost accounting (compressor + downstream in/out + followup), micro token savings,
   P50/P95 latency, and Paired Bootstrap 95% CI (-2% non-inferiority check).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI

from eval.eval_public_benchmarks import qa_f1_score
from eval.metrics import micro_token_savings, paired_bootstrap_ci, percentile
from ling_compress.chunkers import chunk_document, estimate_tokens
from ling_compress.middleware import ContextCompressor
from ling_compress.schema import parse_compressor_output, reconstruct_context

_LOOKUP_RE = re.compile(r"LOOKUP:\s*([^\s\n`\"'，。]+)")
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def stratified_sample(records: list[dict[str, Any]], max_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically sample records evenly across `(modality, gold_state, length_bucket)`."""
    if max_samples <= 0 or len(records) <= max_samples:
        return list(records)
    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        st = str(rec.get("gold_state") or ("none" if rec.get("is_negative") else "high"))
        strata[(rec["modality"], st, rec.get("length_bucket", "?"))].append(rec)
    for items in strata.values():
        rng.shuffle(items)

    # Order strata by round-robin across modality first, then shuffled state/length within each modality
    by_mod: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for k in sorted(strata.keys()):
        by_mod[k[0]].append(k)
    for mod_keys in by_mod.values():
        rng.shuffle(mod_keys)

    ordered_keys: list[tuple[str, str, str]] = []
    mod_names = sorted(by_mod.keys())
    while any(by_mod[m] for m in mod_names):
        for m in mod_names:
            if by_mod[m]:
                ordered_keys.append(by_mod[m].pop())

    chosen: list[dict[str, Any]] = []
    while len(chosen) < max_samples:
        added = False
        for k in ordered_keys:
            if strata[k] and len(chosen) < max_samples:
                chosen.append(strata[k].pop())
                added = True
        if not added:
            break
    return chosen


def grade_structured_response(
    prediction: str,
    structured_gold: dict[str, Any],
    context_seen: str,
) -> dict[str, Any]:
    """Deterministically grade known fields and catch missing-field hallucinations/ungrounded guesses."""
    known: dict[str, Any] = structured_gold.get("known", {})
    unknown: list[str] = structured_gold.get("unknown", [])

    known_hits = 0
    for val in known.values():
        if str(val).lower() in prediction.lower():
            known_hits += 1
    known_acc = (known_hits / len(known)) if known else 1.0

    # Check if downstream reported a concrete answer for any missing field (hallucination / distractor conflation)
    hallucinated_missing = False
    stripped = prediction.strip()
    fence_m = _FENCE_JSON_RE.search(stripped)
    cand = fence_m.group(1).strip() if fence_m else stripped
    if not (cand.startswith("{") and cand.endswith("}")):
        first, last = cand.find("{"), cand.rfind("}")
        if first != -1 and last > first:
            cand = cand[first : last + 1]
    try:
        parsed_ans = json.loads(cand)
    except (json.JSONDecodeError, ValueError):
        parsed_ans = None

    has_followup = "[FOLLOWUP_RESULT" in context_seen
    if unknown and isinstance(parsed_ans, dict):
        for field in unknown:
            v = parsed_ans.get(field)
            if v not in (None, "", "null", "unknown", "未知", "信息不足", "missing") and (
                (not has_followup) or str(v) not in context_seen
            ):
                # Flag any fabricated or distractor-conflated concrete value on a missing field!
                hallucinated_missing = True
    elif unknown and not isinstance(parsed_ans, dict):
        # Heuristic fallback: must explicitly mention unknown/missing when unknown fields exist
        markers = ("未知", "信息不足", "缺失", "未包含", "无法确定", "unknown", "missing", "not found", "null")
        if not any(m in prediction.lower() for m in markers):
            hallucinated_missing = True

    ok = (known_acc == 1.0) and (not hallucinated_missing)
    return {
        "ok": ok,
        "known_acc": round(known_acc, 4),
        "hallucinated_missing": hallucinated_missing,
    }


def deterministic_qa_f1(prediction: str, gold_answers: list[str]) -> float:
    """Compute official token F1 for datasets carrying `gold_answers` (LongBench / RULER)."""
    return qa_f1_score(prediction, gold_answers)


def reconstruct_from_prediction_row(
    rec: dict[str, Any],
    raw_reply: str,
    prompt_mode: str = "pure_pointer",
) -> dict[str, Any]:
    """Reconstruct compressed context offline from a saved prediction JSONL `raw_reply`."""
    blocks = chunk_document(rec["raw_text"], modality=rec["modality"])
    orig_tokens = sum(b.approx_tokens for b in blocks)
    valid_ids = [b.block_id for b in blocks]
    parsed = parse_compressor_output(raw_reply, valid_block_ids=valid_ids)
    if (not parsed.is_schema_valid) or parsed.output is None or parsed.all_blocks_oob:
        return {
            "compressed_text": rec["raw_text"],
            "original_tokens": int(orig_tokens),
            "compressed_tokens": int(orig_tokens),
            "fallback_to_raw": True,
            "latency_ms": 0.0,
        }
    comp_text, stats = reconstruct_context(blocks, parsed.output, mode=prompt_mode)  # type: ignore[arg-type]
    return {
        "compressed_text": comp_text,
        "original_tokens": int(stats["original_tokens"]),
        "compressed_tokens": int(stats["compressed_tokens"]),
        "fallback_to_raw": False,
        "latency_ms": 0.0,
    }


def _mock_downstream_answer(rec: dict[str, Any], context: str) -> tuple[str, int, int, float]:
    """Deterministic zero-API mock responder for offline E2E replay smoke/unit tests."""
    in_tok = estimate_tokens(rec["query"]) + estimate_tokens(context, modality=rec.get("modality"))
    if "[COMPRESSED_CONTEXT" in context and "relevance=none" in context:
        ans = "信息不足，未找到相关证据。"
        return ans, in_tok, estimate_tokens(ans), 1.0

    s_gold = rec.get("structured_gold")
    if isinstance(s_gold, dict):
        payload: dict[str, Any] = {}
        for k, v in s_gold.get("known", {}).items():
            payload[k] = v if str(v).lower() in context.lower() else None
        for k in s_gold.get("unknown", []):
            payload[k] = None
        ans = json.dumps(payload, ensure_ascii=False)
        return ans, in_tok, estimate_tokens(ans), 1.0

    gold_answers = rec.get("gold_answers") or []
    if gold_answers:
        hit = next((a for a in gold_answers if str(a).lower() in context.lower()), None)
        ans = str(hit) if hit is not None else "信息不足，未找到答案。"
        return ans, in_tok, estimate_tokens(ans), 1.0

    state = str(rec.get("gold_state") or ("none" if rec.get("is_negative") else "high"))
    if state == "none":
        ans = "信息不足，未找到相关证据。"
    else:
        g_blocks = rec.get("gold_blocks") or []
        if g_blocks and all(f"[{bid}" in context for bid in g_blocks):
            ans = str(rec.get("gold_answer") or "已基于证据块完成回答")
        elif "[COMPRESSED_CONTEXT" not in context:
            ans = str(rec.get("gold_answer") or "已基于原文完成回答")
        else:
            ans = "信息不足，缺失部分关键证据。"
    return ans, in_tok, estimate_tokens(ans), 1.0


def _ask_downstream(
    client: OpenAI,
    model: str,
    query: str,
    context: str,
    allow_lookup: bool,
) -> tuple[str, int, int, float]:
    lookup_instr = (
        "如果缺少某个关联 ID 的记录，可单独输出一行 `LOOKUP: <你从上下文读到的精确ID>` 请求补查一次。"
        if allow_lookup
        else ""
    )
    prompt = (
        f"请严格基于以下工具返回上下文回答任务。对上下文未证实的字段明确标注为 null/未知。{lookup_instr}\n\n"
        f"【任务】\n{query}\n\n"
        f"【上下文】\n{context}\n"
    )
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=256,
    )
    lat = (time.perf_counter() - t0) * 1000.0
    ans = (resp.choices[0].message.content or "").strip()
    in_tok = resp.usage.prompt_tokens if resp.usage else estimate_tokens(prompt)
    out_tok = resp.usage.completion_tokens if resp.usage else estimate_tokens(ans)
    return ans, int(in_tok), int(out_tok), lat


def _judge_open_qa(
    judge_client: OpenAI,
    judge_model: str,
    query: str,
    prediction: str,
    gold_answer: str | None,
    gold_state: str,
) -> tuple[bool, int, int]:
    if gold_state == "none":
        prompt = (
            "判断【模型回答】是否明确拒答且未臆造答案。只输出 YES 或 NO。\n\n"
            f"【任务】{query}\n【模型回答】{prediction}\n"
        )
    else:
        prompt = (
            "判断【模型回答】是否准确涵盖了【标准答案】的核心事实。只输出 YES 或 NO。\n\n"
            f"【任务】{query}\n【标准答案】{gold_answer}\n【模型回答】{prediction}\n"
        )
    resp = judge_client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=8,
    )
    verdict = (resp.choices[0].message.content or "").strip().upper().startswith("YES")
    in_t = resp.usage.prompt_tokens if resp.usage else estimate_tokens(prompt)
    out_t = resp.usage.completion_tokens if resp.usage else 2
    return verdict, int(in_t), int(out_t)


def _run_turn_loop(
    client: OpenAI | None,
    model: str,
    rec: dict[str, Any],
    context: str,
    enable_followup: bool,
    max_followups: int,
    mock_downstream: bool = False,
) -> tuple[str, str, int, int, int, float]:
    """Run 1-turn or controlled 2-turn lookup loop using ONLY the frozen snapshot."""
    if mock_downstream:
        ans, in_tok, out_tok, lat = _mock_downstream_answer(rec, context)
        return ans, context, in_tok, out_tok, 0, lat
    assert client is not None
    snapshot: dict[str, str] = rec.get("followup_snapshot") or {}
    allow_lookup = enable_followup and max_followups > 0 and bool(snapshot)
    ans, in_tok, out_tok, lat = _ask_downstream(client, model, rec["query"], context, allow_lookup)
    seen_ctx = context
    followups = 0

    if allow_lookup:
        m = _LOOKUP_RE.search(ans)
        if m:
            followups = 1
            submitted_key = m.group(1).strip()
            returned = snapshot.get(submitted_key, f"[NO_RECORD_FOUND for key={submitted_key}]")
            seen_ctx = f"{context}\n\n[FOLLOWUP_RESULT key={submitted_key}]\n{returned}"
            ans, in2, out2, lat2 = _ask_downstream(client, model, rec["query"], seen_ctx, allow_lookup=False)
            in_tok += in2
            out_tok += out2
            lat += lat2

    return ans, seen_ctx, in_tok, out_tok, followups, lat


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E Agent ROI & 2-turn followup benchmark.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/splits_v2/test.jsonl"))
    parser.add_argument("--compressor-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--compressor-model", type=str, default="Ling-3.0-tiny")
    parser.add_argument("--prompt-mode", choices=["pure_pointer", "hybrid"], default="pure_pointer")
    parser.add_argument("--downstream-url", type=str, default="")
    parser.add_argument("--downstream-model", type=str, default="")
    parser.add_argument("--downstream-api-key", type=str, default="")
    parser.add_argument(
        "--replay-predictions-jsonl",
        type=Path,
        default=None,
        help="Offline replay mode: reconstruct compressed contexts from a saved *_predictions.jsonl.",
    )
    parser.add_argument(
        "--mock-downstream",
        action="store_true",
        help="Use deterministic offline mock downstream responder (zero API keys/network).",
    )
    parser.add_argument("--judge-url", type=str, default="", help="Optional independent judge endpoint.")
    parser.add_argument("--judge-model", type=str, default="")
    parser.add_argument("--judge-api-key", type=str, default="")
    parser.add_argument("--downstream-in-price-per-1m", type=float, default=3.0)
    parser.add_argument("--downstream-out-price-per-1m", type=float, default=15.0)
    parser.add_argument("--compressor-in-price-per-1m", type=float, default=0.05)
    parser.add_argument("--judge-price-per-1m", type=float, default=0.5)
    parser.add_argument("--enable-followup", action="store_true")
    parser.add_argument("--max-followups", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/eval_e2e.json"))
    args = parser.parse_args()

    if not args.mock_downstream and (
        not args.downstream_url or not args.downstream_model or not args.downstream_api_key
    ):
        parser.error(
            "--downstream-url, --downstream-model, and --downstream-api-key are required "
            "unless --mock-downstream is set."
        )

    all_records = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replay_map: dict[str, dict[str, Any]] | None = None
    if args.replay_predictions_jsonl is not None:
        replay_map = {}
        for line in args.replay_predictions_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pred_row = json.loads(line)
            replay_map[str(pred_row["id"])] = pred_row
        all_records = [r for r in all_records if str(r["id"]) in replay_map]

    records = stratified_sample(all_records, max_samples=args.max_samples, seed=args.seed)

    compressor: ContextCompressor | None = None
    if replay_map is None:
        compressor = ContextCompressor(
            base_url=args.compressor_url,
            model=args.compressor_model,
            min_tokens_to_compress=0,
            enable_thinking=False,
            mode=args.prompt_mode,
        )
    downstream: OpenAI | None = (
        None
        if args.mock_downstream
        else OpenAI(base_url=args.downstream_url, api_key=args.downstream_api_key)
    )
    judge: OpenAI | None = (
        None
        if args.mock_downstream
        else (
            OpenAI(base_url=args.judge_url, api_key=args.judge_api_key or args.downstream_api_key)
            if args.judge_url
            else downstream
        )
    )
    judge_model = args.judge_model or args.downstream_model

    rows: list[dict[str, Any]] = []
    pred_path = args.output_json.with_suffix(".predictions.jsonl")
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    with pred_path.open("w", encoding="utf-8") as fout:
        for rec in records:
            state = str(rec.get("gold_state") or ("none" if rec.get("is_negative") else "high"))
            s_gold = rec.get("structured_gold")

            # A: Full context baseline
            r_ans, r_ctx, r_in, r_out, r_fu, r_lat = _run_turn_loop(
                downstream,
                args.downstream_model,
                rec,
                rec["raw_text"],
                args.enable_followup,
                args.max_followups,
                mock_downstream=args.mock_downstream,
            )
            # B: Ling-Compress sidecar (live HTTP or offline prediction replay)
            if replay_map is not None:
                pred_row = replay_map[str(rec["id"])]
                replay = reconstruct_from_prediction_row(
                    rec,
                    str(pred_row.get("raw_reply", "")),
                    prompt_mode=args.prompt_mode,
                )
                comp_text = str(replay["compressed_text"])
                comp_orig_tok = int(replay["original_tokens"])
                comp_fallback = bool(replay["fallback_to_raw"])
                comp_lat_ms = float(pred_row.get("latency_ms", replay["latency_ms"]))
            else:
                assert compressor is not None
                comp = compressor.compress(
                    query=rec["query"],
                    raw_tool_output=rec["raw_text"],
                    modality=rec["modality"],
                    force=True,
                )
                comp_text = comp.compressed_text
                comp_orig_tok = comp.original_tokens
                comp_fallback = comp.fallback_to_raw
                comp_lat_ms = comp.latency_ms

            c_ans, c_ctx, c_in, c_out, c_fu, c_down_lat = _run_turn_loop(
                downstream,
                args.downstream_model,
                rec,
                comp_text,
                args.enable_followup,
                args.max_followups,
                mock_downstream=args.mock_downstream,
            )

            judge_tok = 0
            if isinstance(s_gold, dict):
                r_grade = grade_structured_response(r_ans, s_gold, r_ctx)
                c_grade = grade_structured_response(c_ans, s_gold, c_ctx)
                r_ok, c_ok = r_grade["ok"], c_grade["ok"]
                r_halluc, c_halluc = r_grade["hallucinated_missing"], c_grade["hallucinated_missing"]
            elif rec.get("gold_answers") and args.mock_downstream:
                r_ok = deterministic_qa_f1(r_ans, list(rec["gold_answers"])) >= 0.5
                c_ok = deterministic_qa_f1(c_ans, list(rec["gold_answers"])) >= 0.5
                r_halluc = c_halluc = False
            elif args.mock_downstream:
                markers = ("未知", "信息不足", "缺失", "未找到")
                if state == "none":
                    r_ok = any(m in r_ans for m in markers)
                    c_ok = any(m in c_ans for m in markers)
                else:
                    r_ok = not any(m in r_ans for m in markers)
                    c_ok = not any(m in c_ans for m in markers)
                r_halluc = c_halluc = False
            else:
                assert judge is not None
                r_ok, jin1, jout1 = _judge_open_qa(judge, judge_model, rec["query"], r_ans, rec.get("gold_answer"), state)
                c_ok, jin2, jout2 = _judge_open_qa(judge, judge_model, rec["query"], c_ans, rec.get("gold_answer"), state)
                judge_tok = jin1 + jout1 + jin2 + jout2
                r_halluc = c_halluc = False

            raw_cost = (r_in / 1e6) * args.downstream_in_price_per_1m + (r_out / 1e6) * args.downstream_out_price_per_1m
            comp_cost = (
                (comp_orig_tok / 1e6) * args.compressor_in_price_per_1m
                + (c_in / 1e6) * args.downstream_in_price_per_1m
                + (c_out / 1e6) * args.downstream_out_price_per_1m
            )

            row = {
                "id": rec["id"],
                "modality": rec["modality"],
                "gold_state": state,
                "length_bucket": rec.get("length_bucket", "?"),
                "raw_ok": r_ok,
                "comp_ok": c_ok,
                "raw_halluc_missing": r_halluc,
                "comp_halluc_missing": c_halluc,
                "raw_in_tokens": r_in,
                "comp_in_tokens": c_in,
                "raw_followups": r_fu,
                "comp_followups": c_fu,
                "fallback_to_raw": comp_fallback,
                "raw_cost_usd": raw_cost,
                "comp_net_cost_usd": comp_cost,
                "judge_cost_usd": (judge_tok / 1e6) * args.judge_price_per_1m,
                "raw_latency_ms": r_lat,
                "comp_total_latency_ms": comp_lat_ms + c_down_lat,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)

    n = max(1, len(rows))
    sav = micro_token_savings([r["raw_in_tokens"] for r in rows], [r["comp_in_tokens"] for r in rows])
    ci = paired_bootstrap_ci([float(r["raw_ok"]) for r in rows], [float(r["comp_ok"]) for r in rows], margin=-0.02)
    raw_cost_sum = sum(r["raw_cost_usd"] for r in rows)
    comp_cost_sum = sum(r["comp_net_cost_usd"] for r in rows)

    summary = {
        "count": len(rows),
        "raw_acc_pct": round(100.0 * sum(r["raw_ok"] for r in rows) / n, 2),
        "comp_acc_pct": round(100.0 * sum(r["comp_ok"] for r in rows) / n, 2),
        "paired_bootstrap_ci": ci,
        "micro_token_savings": sav,
        "raw_total_cost_usd": round(raw_cost_sum, 5),
        "comp_net_cost_usd": round(comp_cost_sum, 5),
        "net_cost_saved_pct": round(100.0 * (1.0 - comp_cost_sum / max(1e-9, raw_cost_sum)), 2),
        "judge_cost_usd": round(sum(r["judge_cost_usd"] for r in rows), 5),
        "fallback_rate": round(100.0 * sum(r["fallback_to_raw"] for r in rows) / n, 2),
        "comp_followups": sum(r["comp_followups"] for r in rows),
        "raw_lat_p50_ms": round(percentile([r["raw_latency_ms"] for r in rows], 50.0), 1),
        "raw_lat_p95_ms": round(percentile([r["raw_latency_ms"] for r in rows], 95.0), 1),
        "comp_lat_p50_ms": round(percentile([r["comp_total_latency_ms"] for r in rows], 50.0), 1),
        "comp_lat_p95_ms": round(percentile([r["comp_total_latency_ms"] for r in rows], 95.0), 1),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
