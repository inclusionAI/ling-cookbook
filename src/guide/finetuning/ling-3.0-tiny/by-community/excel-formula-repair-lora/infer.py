"""Standalone demo, batch inference, and sandbox-verified retry for Ling-3.0-tiny formula repair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from evaluate import same_value
from prompts import build_messages, build_retry_messages, extract_formula, render_chat_prompt
from sandbox import FormulaExecutorPool, excel_formula

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "configs" / "lora_bf16.json"


def _sheet(rows: list[list], overrides: dict[str, object] | None = None) -> dict:
    """Compact helper to build a typed single-sheet FoRep-style workbook dict."""
    cells: dict[str, dict] = {}
    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row):
            col = chr(ord("A") + c_idx)
            cells[f"{col}{r_idx}"] = {"t": "n" if isinstance(val, (int, float)) else "s", "v": val}
    for addr, val in (overrides or {}).items():
        cells[addr] = {"t": "n" if isinstance(val, (int, float)) else "s", "v": val}
    return {"sheetNames": ["Sheet1"], "sheets": {"Sheet1": {"cells": cells}}}


# Six original, self-contained demo cases with counterfactual variants & independent expected values.
_DIV0_ROWS = [["Item", "Total", "Units"], ["Widget", 120, 0], ["Gadget", 90, 3]]
_NA_ROWS = [["Product", "Price"], ["Apple", 1.2], ["Orange", 0.8], ["Banana", 0.5]]
_RANGE_ROWS = [["Quarter", "Sales"], ["Q1", 0], ["Q2", 120], ["Q3", 150], ["Q4", 130]]

DEMO_CASES: list[dict] = [
    {
        "id": "demo:div0",
        "error": "#DIV/0!",
        "target": "Z100",
        "question": "Calculate unit price (Total / Units) for row 2 without triggering a #DIV/0! error.",
        "bad": "=B2/C2",
        "gold": '=IF(C2=0,"",B2/C2)',
        "table": _sheet(_DIV0_ROWS),
        "variants": [_sheet(_DIV0_ROWS, {"C2": 3})],  # Rejects trivial constant =""
        "expected": ["", 40],
    },
    {
        "id": "demo:na_missing",
        "error": "#N/A",
        "target": "Z100",
        "question": "Look up the price of 'Mango' in the product table; it keeps showing #N/A.",
        "bad": '=VLOOKUP("Mango", A2:B4, 2, FALSE)',
        "gold": '=IFERROR(VLOOKUP("Mango", A2:B4, 2, FALSE), "")',
        "table": _sheet(_NA_ROWS),
        "variants": [_sheet(_NA_ROWS, {"A4": "Mango"})],  # Rejects trivial constant =""
        "expected": ["", 0.5],
    },
    {
        "id": "demo:value_text",
        "error": "#VALUE!",
        "target": "Z100",
        "question": "Compute the line total for row 2 (Price * Quantity) and fix the #VALUE! error.",
        "bad": '=B2*C2+"abc"',
        "gold": "=B2*C2",
        "table": _sheet([["Item", "Price", "Quantity"], ["Pen", 1.5, 10], ["Book", 12, 4]]),
        "expected": [15],
    },
    {
        "id": "demo:name_typo",
        "error": "#NAME?",
        "target": "Z100",
        "question": "Find the average score across B2:B4.",
        "bad": "=AVG(B2:B4)",
        "gold": "=AVERAGE(B2:B4)",
        "table": _sheet([["Student", "Score"], ["Li", 80], ["Chen", 90], ["Wang", 100]]),
        "expected": [90],
    },
    {
        "id": "demo:silent_range_trap",
        "error": "silent_range",
        "target": "Z100",
        "question": "What is the total sales across all quarters in the table?",
        "bad": "=SUM(B3:B6)",
        "gold": "=SUM(B2:B5)",
        "table": _sheet(_RANGE_ROWS),
        "variants": [_sheet(_RANGE_ROWS, {"B2": 50}), _sheet(_RANGE_ROWS, {"B2": 80, "B5": 200})],
        "expected": [400, 450, 550],
    },
    {
        "id": "demo:no_error_guard",
        "error": "no_error",
        "target": "Z100",
        "question": "Calculate total revenue across all rows (Price * Quantity).",
        "bad": "=SUMPRODUCT(B2:B4, C2:C4)",
        "gold": "=SUMPRODUCT(B2:B4, C2:C4)",
        "table": _sheet([["Item", "Price", "Qty"], ["A", 10, 2], ["B", 5, 4], ["C", 3, 6]]),
        "expected": [58],
    },
]


def is_rejected_lazy_mask(attempt1_exec: dict, attempt1_formula: str | None, candidate: str) -> bool:
    """Heuristic gate blocking retry shortcuts that mask #NAME?/#REF! in IFERROR or guard only the divisor."""
    err = attempt1_exec.get("error_type")
    quoted = r"""(?:"(?:[^"]|"")*"|'(?:[^']|'')*')"""
    code = re.sub(quoted, "''", candidate).upper()
    if err == "#DIV/0!":
        return bool(re.search(r"/\s*\(?\s*(IFERROR|IFNA|IF)\s*\(", code))
    if err in {"#NAME?", "#REF!"} or attempt1_exec.get("status") == "parse_error":
        pat = r"\b(IFERROR|IFNA)\s*\("
        existing = re.findall(pat, re.sub(quoted, "''", attempt1_formula or "").upper())
        found = re.findall(pat, code)
        return len(found) > len(existing) or bool(set(found) - set(existing))
    return False


def generate_batch(
    model,
    tokenizer,
    message_list: list[list[dict]],
    *,
    device: str,
    batch_size: int,
    max_new_tokens: int,
    sort_by_length: bool = True,
) -> list[str | None]:
    import torch

    indexed = [(i, render_chat_prompt(tokenizer, msgs)) for i, msgs in enumerate(message_list)]
    if sort_by_length:
        indexed.sort(key=lambda x: len(x[1]))
    out: list[str | None] = [None] * len(message_list)
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        enc = tokenizer(
            [p for _, p in chunk],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for row_idx, (orig_i, _) in enumerate(chunk):
            raw = tokenizer.decode(gen[row_idx, in_len:], skip_special_tokens=True)
            out[orig_i] = extract_formula(raw)
    return out


def apply_verified_feedback(
    model,
    tokenizer,
    cases: list[dict],
    pass1_preds: list[str | None],
    pool: FormulaExecutorPool,
    *,
    device: str,
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[str | None], int, int]:
    """Run 2nd-turn sandbox feedback retry on Pass-1 failures without mutating pass1_preds."""
    final_preds = list(pass1_preds)
    retry_idx, retry_msgs, retry_execs = [], [], []
    for i, (c, pred) in enumerate(zip(cases, pass1_preds)):
        res = pool.execute(c["table"], c["target"], pred).as_dict() if pred else {"status": "missing_prediction"}
        if pred is None or res["status"] in {"excel_error", "parse_error", "invalid_formula", "unsupported", "timeout"}:
            retry_idx.append(i)
            retry_msgs.append(build_retry_messages(c, pred, res))
            retry_execs.append(res)
    rejected = 0
    if retry_msgs:
        retries = generate_batch(
            model, tokenizer, retry_msgs, device=device, batch_size=batch_size, max_new_tokens=max_new_tokens
        )
        for idx, cand, prev_exec in zip(retry_idx, retries, retry_execs):
            if not cand:
                continue
            if is_rejected_lazy_mask(prev_exec, pass1_preds[idx], cand):
                rejected += 1
                continue
            # Preserve case when checking whether candidate differs (Excel string literals can be case-sensitive).
            prev_norm = excel_formula(pass1_preds[idx]) if pass1_preds[idx] else None
            if excel_formula(cand) == prev_norm:
                continue
            r2 = pool.execute(cases[idx]["table"], cases[idx]["target"], cand).as_dict()
            if r2["status"] == "ok":
                final_preds[idx] = cand
    return final_preds, len(retry_idx), rejected


def verify_case_tables(pool: FormulaExecutorPool, case: dict, pred: str | None) -> tuple[bool, str]:
    tables = [case["table"], *case.get("variants", [])]
    if not pred:
        return False, "no_formula"
    expected = case.get("expected")
    statuses = []
    all_ok = True
    for i, t in enumerate(tables):
        p = pool.execute(t, case["target"], pred).as_dict()
        if expected is not None:
            ok = p["status"] == "ok" and same_value(expected[i], p["value"])
        else:
            g = pool.execute(t, case["target"], case["gold"]).as_dict()
            ok = g["status"] == "ok" and p["status"] == "ok" and same_value(g["value"], p["value"])
        all_ok = all_ok and ok
        statuses.append(f"{p['value']!r}" if p["status"] == "ok" else f"{p['error_type'] or p['status']}")
    return all_ok, " / ".join(statuses)


def run_dry_run(cases: list[dict], workers: int) -> None:
    print(f"Dry-run verifying {len(cases)} cases (prompt anti-leakage + independent expected values)...")
    with FormulaExecutorPool(workers=workers) as pool:
        for c in cases:
            msgs = build_messages(c, mode="repair")
            if "silent_" in msgs[1]["content"]:
                raise AssertionError(f"Silent category leaked into prompt for {c['id']}")
            bad_ok, bad_vals = verify_case_tables(pool, c, c["bad"])
            gold_ok, gold_vals = verify_case_tables(pool, c, c["gold"])
            if not gold_ok:
                raise AssertionError(f"Gold failed on {c['id']}: {gold_vals}")
            if c["error"] != "no_error" and bad_ok:
                raise AssertionError(f"Bad formula unexpectedly passed all tables on {c['id']}: {bad_vals}")
            print(f"  [OK] {c['id']:22s} | bad -> {bad_vals:24s} | gold -> {gold_vals}")
    print("All dry-run checks passed.")


def run_with_model(args, cases: list[dict]) -> None:
    if args.compare_base and args.adapter is None:
        raise SystemExit("--compare-base requires --adapter.")
    if args.compare_base and args.out is not None:
        raise SystemExit("Do not combine --compare-base with --out (run Base and SFT separately when saving JSONL).")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    t0 = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attn_implementation, trust_remote_code=True
    ).to(args.device)
    model.eval()
    print(f"Loaded {args.model} ({args.attn_implementation}, bf16) in {perf_counter() - t0:.1f}s")

    msgs = [build_messages(c, mode=args.mode) for c in cases]
    columns: list[tuple[str, list[str | None]]] = []

    if args.compare_base or args.adapter is None:
        base_pass1 = generate_batch(
            model, tokenizer, msgs, device=args.device, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
        )
        columns.append(("Base Pass-1", base_pass1))

    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter)).to(args.device)
        model.eval()
        sft_pass1 = generate_batch(
            model, tokenizer, msgs, device=args.device, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
        )
        columns.append(("SFT Pass-1", sft_pass1))

        if args.check_batch_consistency and len(cases) >= 2:
            subset = msgs[: min(4, len(msgs))]
            bs1 = generate_batch(model, tokenizer, subset, device=args.device, batch_size=1, max_new_tokens=args.max_new_tokens, sort_by_length=False)
            bsn = generate_batch(model, tokenizer, subset, device=args.device, batch_size=len(subset), max_new_tokens=args.max_new_tokens, sort_by_length=False)
            mismatches = [
                (cases[i]["id"], bs1[i], bsn[i])
                for i in range(len(subset))
                if bs1[i] is None or bsn[i] is None or bs1[i] != bsn[i]
            ]
            print(f"Batch vs single-item parity (BS1 vs BS{len(subset)}): {len(subset) - len(mismatches)}/{len(subset)} exact match")
            if mismatches:
                for cid, a, b in mismatches:
                    print(f"  MISMATCH {cid}: bs1={a!r} vs bs{len(subset)}={b!r}")
                raise SystemExit(1)

    active_preds = columns[-1][1]
    if args.out is not None and not args.verified_feedback:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for c, p in zip(cases, active_preds):
                f.write(json.dumps({"id": c["id"], "formula": p}, ensure_ascii=False) + "\n")
        print(f"Wrote {len(cases)} predictions to {args.out}")
        return

    with FormulaExecutorPool(workers=args.workers) as pool:
        if args.verified_feedback and args.mode == "repair":
            fb_preds, retried, rejected = apply_verified_feedback(
                model, tokenizer, cases, active_preds, pool,
                device=args.device, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
            )
            label = "SFT +Feedback" if args.adapter is not None else "Base +Feedback"
            columns.append((label, fb_preds))
            print(f"Verified feedback retried={retried}, rejected_lazy_mask={rejected}")

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for c, p in zip(cases, columns[-1][1]):
                    f.write(json.dumps({"id": c["id"], "formula": p}, ensure_ascii=False) + "\n")
            print(f"Wrote {len(cases)} predictions to {args.out}")
            return

        header = "| Case | " + " | ".join(f"{name} | Check" for name, _ in columns) + " |"
        sep = "|---|" + "|".join(["---|---"] * len(columns)) + "|"
        print(f"\n{header}\n{sep}")
        totals = [0] * len(columns)
        for i, c in enumerate(cases):
            cells = []
            for col_i, (_, preds) in enumerate(columns):
                ok, val = verify_case_tables(pool, c, preds[i])
                totals[col_i] += int(ok)
                cells.append(f"`{preds[i]}` | {'PASS' if ok else 'FAIL'} ({val})")
            print(f"| {c['id']} | " + " | ".join(cells) + " |")
        summary = ", ".join(f"{name}: {totals[i]}/{len(cases)}" for i, (name, _) in enumerate(columns))
        print(f"\nDemo pass rate — {summary}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--cases", type=Path, default=None, help="Optional JSONL benchmark; defaults to 6 built-in demo cases.")
    ap.add_argument("--mode", choices=["repair", "regenerate"], default="repair")
    ap.add_argument("--compare-base", action="store_true")
    ap.add_argument("--verified-feedback", action="store_true", help="Enable 2nd-turn sandbox feedback retry on runtime errors.")
    ap.add_argument("--check-batch-consistency", action="store_true", help="Verify BS1 matches batched greedy output (exits non-zero on mismatch).")
    ap.add_argument("--dry-run", action="store_true", help="Run zero-GPU prompt + independent expected-value sandbox check.")
    ap.add_argument("--attn-implementation", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    icfg = cfg.get("inference", {})
    args.model = args.model or cfg.get("model", "inclusionAI/Ling-3.0-tiny")
    args.attn_implementation = args.attn_implementation or cfg.get("attn_implementation", "eager")
    args.batch_size = args.batch_size if args.batch_size is not None else int(icfg.get("batch_size", 4))
    args.max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else int(icfg.get("max_new_tokens", 128))
    if not args.verified_feedback and icfg.get("verified_feedback_retry", False):
        args.verified_feedback = True

    cases = (
        [json.loads(ln) for ln in args.cases.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.cases
        else DEMO_CASES
    )
    if args.dry_run:
        run_dry_run(cases, workers=args.workers)
    else:
        run_with_model(args, cases)


if __name__ == "__main__":
    main()
