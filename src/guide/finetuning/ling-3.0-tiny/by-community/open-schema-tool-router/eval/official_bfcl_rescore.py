#!/usr/bin/env python3
"""
official_bfcl_rescore.py - Re-score Ling-3.0-tiny predictions with the OFFICIAL UC Berkeley `bfcl-eval`
AST checker (bfcl_eval==2026.3.23, BFCL v4 data files). CPU-only, no GPU needed.

Design (mirrors how every local OSS model is plugged into BFCL):
  * "Handler.decode_ast" equivalent -> our Ling-3.0 native XML parser (`parse_ling3_tool_calls`),
    converted into BFCL's canonical `[{func_name: {arg: value}}]` format.
  * Checker -> official `bfcl_eval.eval_checker.ast_eval.ast_checker.ast_checker` against OFFICIAL v4
    `function` docs and OFFICIAL v4 `possible_answer` files.
  * (live_)irrelevance -> official rule: success iff NO function call decodes.
  * live_relevance     -> official rule: success iff a function call decodes.

Only shim: `bfcl_eval.constants.model_config` imports ~40 API SDKs, so ONLY its `MODEL_CONFIG_MAPPING` lookup
is replaced by a local-OSS default (`underscore_to_dot=False`: dotted names kept as-is, like local FC handlers).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


@dataclass
class _LocalOSSConfig:
    underscore_to_dot: bool = False


class _DefaultMapping(dict):
    def __missing__(self, key):
        return _LocalOSSConfig()


def _import_official(pkg_root: Path | None):
    if pkg_root is not None:
        sys.path.insert(0, str(pkg_root))
    shim = types.ModuleType("bfcl_eval.constants.model_config")
    shim.MODEL_CONFIG_MAPPING = _DefaultMapping()
    sys.modules["bfcl_eval.constants.model_config"] = shim
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    return Language, ast_checker


from schema_utils import normalize_tool_to_openai, parse_ling3_tool_calls  # noqa: E402

NONLIVE = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LIVE = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"]
OFFICIAL_MODEL_NAME = "ling-3.0-tiny-local-fc"


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_official(data_dir: Path, cat: str):
    qs = {r["id"]: r for r in _read_jsonl(data_dir / f"BFCL_v4_{cat}.json")}
    ap = data_dir / "possible_answer" / f"BFCL_v4_{cat}.json"
    ans = {r["id"]: r["ground_truth"] for r in _read_jsonl(ap)} if ap.exists() else {}
    return qs, ans


def _lookup_pred(preds: Dict[str, Any], v4_id: str):
    if v4_id in preds:
        return preds[v4_id]
    if v4_id.startswith("simple_python_"):
        return preds.get("simple_" + v4_id[len("simple_python_"):])
    return None


def score_predictions(pred_path: Path, tag: str, data_dir: Path, cats: List[str], Language, ast_checker) -> Dict[str, Any]:
    preds = {r["id"]: r for r in _read_jsonl(pred_path)}
    per_cat, errors, failures, missing = {}, Counter(), [], 0
    for cat in cats:
        qs, ans = _load_official(data_dir, cat)
        # Denominator is the FULL official question count: a prediction we never produced is a failure,
        # not a question that quietly disappears from the score.
        n, ok, cat_missing = len(qs), 0, 0
        for v4_id, entry in qs.items():
            rec = _lookup_pred(preds, v4_id)
            if rec is None:
                missing += 1
                cat_missing += 1
                errors["missing_prediction"] += 1
                failures.append({"id": v4_id, "category": cat, "error_type": "missing_prediction"})
                continue
            norm_tools = [normalize_tool_to_openai(f) for f in entry["function"]]
            parsed = parse_ling3_tool_calls(rec["raw_output"], tools=norm_tools, enable_thinking=False)
            decoded = [{c["name"]: c["arguments"]} for c in parsed["calls"]] if parsed["format_valid"] else []
            if "irrelevance" in cat:
                valid = not decoded
                etype = None if valid else "irrelevance_error:decoder_success"
            elif cat == "live_relevance":
                valid = bool(decoded)
                etype = None if valid else "relevance_error:decoder_failed"
            elif not decoded:
                valid = False
                etype = "ast_decoder:decoder_failed" if not parsed["format_valid"] else "ast_decoder:no_function_call"
            else:
                res = ast_checker(entry["function"], decoded, ans[v4_id], Language.PYTHON, cat, OFFICIAL_MODEL_NAME)
                valid = bool(res["valid"])
                etype = None if valid else res.get("error_type")
            ok += int(valid)
            if not valid:
                errors[etype] += 1
                failures.append({"id": v4_id, "category": cat, "error_type": etype})
        per_cat[cat] = {
            "total": n, "passed": ok, "missing_predictions": cat_missing, "acc": round(100.0 * ok / max(1, n), 2)
        }

    total = sum(v["total"] for v in per_cat.values())
    passed = sum(v["passed"] for v in per_cat.values())
    s: Dict[str, Any] = {
        "tag": tag,
        "per_category": per_cat,
        "micro_sample_weighted": round(100.0 * passed / max(1, total), 2),
        "n_questions": total,
        "n_missing_predictions": missing,
        "error_types": dict(errors.most_common()),
        "failures": failures,
    }
    if set(NONLIVE) <= set(cats):
        ast4 = ["simple_python", "multiple", "parallel", "parallel_multiple"]
        s["nonlive_ast_unweighted_python"] = round(sum(per_cat[c]["acc"] for c in ast4) / 4, 2)
    if {"live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"} <= set(cats):
        l4 = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
        # Official Live "Overall AST" is the SAMPLE-WEIGHTED average across live AST categories
        s["live_ast_weighted"] = round(
            100.0 * sum(per_cat[c]["passed"] for c in l4) / max(1, sum(per_cat[c]["total"] for c in l4)), 2
        )
    s["metric_notes"] = {
        "micro_sample_weighted": "NOT an official metric: sample-weighted over every category in this run, "
                                 "irrelevance/relevance included.",
        "nonlive_ast_unweighted_python": "Official Non-Live overall, python-only: unweighted mean of "
                                         "simple/multiple/parallel/parallel_multiple. Official averages "
                                         "python/java/javascript inside `simple`; we do not run java/js.",
        "live_ast_weighted": "Official Live overall: sample-weighted over the 4 live AST categories.",
        "irrelevance_relevance": "Official keeps irrelevance/relevance as separate columns, never inside overall.",
    }
    return s


def _resolve_bfcl_paths(explicit_root: str | None) -> tuple[Path | None, Path]:
    """Resolve BFCL package root and its `bfcl_eval/data` directory without vendoring third-party code."""
    candidates: list[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root).expanduser())
    env_root = os.environ.get("BFCL_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())
    legacy_root = ROOT.parent / "third_party" / "bfcl_eval_pkg" / "extracted"
    if legacy_root.exists():
        candidates.append(legacy_root)

    for cand in candidates:
        if (cand / "bfcl_eval" / "data").is_dir():
            return cand, cand / "bfcl_eval" / "data"
        if cand.name == "bfcl_eval" and (cand / "data").is_dir():
            return cand.parent, cand / "data"
        if cand.name == "data" and (cand / "BFCL_v4_simple_python.json").is_file():
            return (cand.parent.parent if cand.parent.name == "bfcl_eval" else None), cand

    spec = importlib.util.find_spec("bfcl_eval")
    if spec is not None and spec.origin:
        pkg_dir = Path(spec.origin).resolve().parent
        data_dir = pkg_dir / "data"
        if data_dir.is_dir():
            return None, data_dir

    raise SystemExit(
        "Official BFCL v4 package/data not found. Third-party BFCL files are not bundled in this repository.\n"
        "Install the official package (`pip install --no-deps bfcl-eval==2026.3.23`) or download Gorilla BFCL "
        "from https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard and pass "
        "`--bfcl-root <dir>` (or set `BFCL_ROOT=<dir>`)."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bfcl-root", "--pkg-root", dest="pkg_root", default=None,
        help="Path to extracted bfcl_eval package or Gorilla BFCL directory (defaults to BFCL_ROOT or installed bfcl_eval)",
    )
    ap.add_argument("--suite", choices=["nonlive", "live", "all"], default="nonlive")
    ap.add_argument("--pred", action="append", required=True, help="TAG=path/to/predictions.jsonl (repeatable)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pkg_root, data_dir = _resolve_bfcl_paths(args.pkg_root)
    try:
        Language, ast_checker = _import_official(pkg_root)
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Unable to import `bfcl_eval` ({exc}). Install it via `pip install --no-deps bfcl-eval==2026.3.23` "
            "or point `--bfcl-root` / `BFCL_ROOT` to an extracted Gorilla BFCL package directory."
        ) from exc
    cats = NONLIVE if args.suite == "nonlive" else LIVE if args.suite == "live" else NONLIVE + LIVE

    out = {"bfcl_eval_version": "2026.3.23", "suite": args.suite, "categories": cats, "runs": {}}
    for spec in args.pred:
        tag, path = spec.split("=", 1)
        s = score_predictions(Path(path), tag, data_dir, cats, Language, ast_checker)
        out["runs"][tag] = s
        pc = s["per_category"]
        extra = " | ".join(f"{k}={s[k]:.2f}%" for k in ("nonlive_ast_unweighted_python", "live_ast_weighted") if k in s)
        print(f"[{tag:>10}] micro_sample_weighted={s['micro_sample_weighted']:.2f}% "
              f"(questions={s['n_questions']}, missing_predictions={s['n_missing_predictions']}) | {extra}")
        print("             " + " | ".join(
            f"{c}={pc[c]['acc']:.2f}%({pc[c]['passed']}/{pc[c]['total']}, miss={pc[c]['missing_predictions']})"
            for c in cats))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Wrote] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
