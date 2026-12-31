"""Pinned FoRepBench downloader and fixed-denominator HyperFormula sandbox evaluator."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import urllib.request

from openpyxl.utils.cell import get_column_letter

from sandbox import FormulaExecutorPool, MAX_COLS, MAX_ROWS, bounded_address, excel_formula, load_table

HERE = Path(__file__).resolve().parent
VERIFIED_IDS_FILE = HERE / "data" / "verified_forep_ids.json"
GUARD_RE = re.compile(r"\b(IFERROR|IFNA|IF)\(", re.I)
GUARD_ON_DENOM_RE = re.compile(r"/\s*\(?\s*(IFERROR|IFNA|IF)\(", re.I)
UNRESOLVED = {
    "unsupported", "timeout", "engine_error", "engine_unavailable", "blocked",
    "load_error", "unsupported_workbook", "resource_limit", "invalid_target", "parse_error",
}


def same_value(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _fraction(n: int, d: int) -> dict:
    return {"n": n, "d": d, "rate": round(n / d, 4) if d else None}


def _scratch_cell(data: dict) -> str:
    sheets = load_table(data)
    first_sheet = next(iter(sheets))
    coords = [bounded_address(a) for a in sheets[first_sheet]]
    row = min(MAX_ROWS, max(100, max((r for r, _ in coords), default=0) + 2))
    col = min(MAX_COLS, max(26, max((c for _, c in coords), default=0) + 2))
    addr = f"{get_column_letter(col)}{row}"
    if addr in sheets[first_sheet]:
        raise RuntimeError(f"Scratch target {addr} collides with existing cell in {first_sheet}")
    if len(sheets) == 1:
        return addr
    quoted = "'" + first_sheet.replace("'", "''") + "'"
    return f"{quoted}!{addr}"


def download_forep(out_path: Path, *, all_forep: bool = False) -> Path:
    """Atomically download pinned FoRepBench JSON with SHA-256 verification and build JSONL."""
    spec = json.loads(VERIFIED_IDS_FILE.read_text(encoding="utf-8"))
    src = spec["source"]
    raw_cache = out_path.parent / "FoRepBenchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_cache.exists():
        tmp = raw_cache.with_suffix(".json.tmp")
        print(f"Downloading pinned FoRepBench from {src['url']} ...")
        try:
            urllib.request.urlretrieve(src["url"], tmp)
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if digest != src["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch: got {digest}, expected {src['sha256']}")
            tmp.replace(raw_cache)
        finally:
            if tmp.exists():
                tmp.unlink()
    else:
        digest = hashlib.sha256(raw_cache.read_bytes()).hexdigest()
        if digest != src["sha256"]:
            raise RuntimeError(
                f"Cached {raw_cache} failed SHA-256 ({digest} != {src['sha256']}); delete it and retry."
            )

    allowed = None if all_forep else set(spec["eligible_without_visible_gold"])
    rows = json.loads(raw_cache.read_text(encoding="utf-8"))
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for idx, r in enumerate(rows):
            cid = f"forep:{idx}"
            if allowed is not None and cid not in allowed:
                continue
            errs = r.get("runtime_errors") or []
            case = dict(
                id=cid,
                table=r["data"],
                question=r["utterance"],
                bad=r["faulty_formula"],
                gold=r["correct_formula"],
                error=errs[0] if errs else "unknown",
                target=_scratch_cell(r["data"]),
            )
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
            written += 1
    label = "full FoRepBench" if all_forep else "verified FoRepBench"
    print(f"Built {written} {label} cases at {out_path} (file SHA-256 verified).")
    return out_path


def _is_lenient_div0(row: dict) -> bool:
    """Diagnostic-only #DIV/0! credit treating 0 and '' fallbacks as interchangeable when guarded."""
    if row.get("error") != "#DIV/0!":
        return False
    t0 = row["runs"][0]
    g, p = t0["gold"], t0["pred"]
    if g["status"] != "ok" or p["status"] != "ok":
        return False
    pred, ref = row.get("prediction") or "", row.get("reference") or ""
    g_fb = any(same_value(g["value"], v) for v in ("", 0))
    p_fb = any(same_value(p["value"], v) for v in ("", 0))
    return g_fb and p_fb and bool(GUARD_RE.search(pred)) and bool(GUARD_RE.search(ref)) and not GUARD_ON_DENOM_RE.search(pred)


def score_rows(rows: list[dict]) -> dict:
    """Compute fixed-denominator primary metrics (gold-eligible) plus coverage diagnostics."""
    per_err: dict[str, list[bool]] = defaultdict(list)
    c: dict[str, int] = defaultdict(int)
    statuses: Counter[str] = Counter()
    for r in rows:
        c["all"] += 1
        c["exact"] += int(r["prediction"] == r["reference"])
        tests = r["runs"]
        g, p = tests[0]["gold"], tests[0]["pred"]
        statuses[p["status"]] += 1
        c["success"] += int(p["status"] == "ok")
        c["unresolved"] += int(p["status"] in UNRESOLVED)
        if g["status"] == "ok":
            strict = p["status"] == "ok" and same_value(g["value"], p["value"])
            lenient = strict or _is_lenient_div0(r)
            c["eligible"] += 1
            c["strict"] += int(strict)
            c["lenient"] += int(lenient)
            if p["status"] in UNRESOLVED:
                c["eligible_unresolved"] += 1
            # Fixed denominator: unresolved/parse_error predictions count as incorrect.
            per_err[r["error"]].append(strict)
        if len(tests) >= 3 and all(t["gold"]["status"] == "ok" for t in tests):
            c["multi_eligible"] += 1
            all_match = all(
                t["pred"]["status"] == "ok" and same_value(t["pred"]["value"], t["gold"]["value"])
                for t in tests
            )
            c["multi_correct"] += int(all_match)
    return dict(
        exact_match=_fraction(c["exact"], c["all"]),
        execution_coverage=_fraction(c["all"] - c["unresolved"], c["all"]),
        execution_success_rate=_fraction(c["success"], c["all"]),
        strict_execution_accuracy=_fraction(c["strict"], c["eligible"]),
        lenient_execution_accuracy=_fraction(c["lenient"], c["eligible"]),
        multi_test_execution_accuracy=_fraction(c["multi_correct"], c["multi_eligible"]),
        conditional_strict_accuracy=_fraction(c["strict"], c["eligible"] - c["eligible_unresolved"]),
        per_error_accuracy={k: _fraction(sum(v), len(v)) for k, v in sorted(per_err.items())},
        status_counts=dict(sorted(statuses.items())),
    )


def evaluate_predictions(cases: list[dict], preds: list[dict], *, workers: int = 4) -> dict:
    by_id: dict[str, object] = {}
    for p in preds:
        cid = p["id"]
        if cid in by_id:
            raise ValueError(f"Duplicate prediction ID: {cid!r}")
        by_id[cid] = p.get("formula")
    with FormulaExecutorPool(workers=workers) as pool, ThreadPoolExecutor(workers) as ex:
        def eval_one(case: dict) -> dict:
            ref = excel_formula(case["gold"])
            raw_pred = by_id.get(case["id"])
            pred = raw_pred.strip() if isinstance(raw_pred, str) and raw_pred.strip() else None
            tables = [case["table"], *case.get("variants", [])]
            runs = []
            for t in tables:
                g = pool.execute(t, case["target"], ref).as_dict()
                p = pool.execute(t, case["target"], pred).as_dict() if pred else {"status": "missing_prediction"}
                runs.append({"gold": g, "pred": p})
            return dict(id=case["id"], error=case["error"], reference=ref, prediction=pred, runs=runs)

        rows = list(ex.map(eval_one, cases))
    return dict(cases=len(cases), metrics=score_rows(rows), rows=rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download-forep", type=Path, default=None, help="Download pinned FoRepBench and write JSONL here.")
    ap.add_argument("--all-forep", action="store_true", help="Keep all 618 FoRepBench cases instead of the verified 568 subset.")
    ap.add_argument("--cases", type=Path, default=None)
    ap.add_argument("--predictions", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cases_path = args.cases
    if args.download_forep is not None:
        cases_path = download_forep(args.download_forep, all_forep=args.all_forep)
    if args.predictions is None:
        return
    if cases_path is None:
        raise SystemExit("Provide --cases or --download-forep alongside --predictions.")
    cases = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds = [json.loads(ln) for ln in args.predictions.read_text(encoding="utf-8").splitlines() if ln.strip()]
    result = evaluate_predictions(cases, preds, workers=args.workers)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
