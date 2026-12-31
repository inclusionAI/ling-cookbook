"""Fast CPU unit tests for the Ling-3.0-tiny Excel Formula Repair recipe."""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest

RECIPE_DIR = Path(__file__).resolve().parents[1]
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

import evaluate  # noqa: E402
import infer  # noqa: E402
import prompts  # noqa: E402
import sandbox  # noqa: E402


def _case(case_id: str) -> dict:
    return next(c for c in infer.DEMO_CASES if c["id"] == case_id)


def test_node_permission_flag_dispatch(monkeypatch):
    sandbox.node_permission_flag.cache_clear()
    for ver, expected in [
        ("v22.13.0\n", "--permission"),
        ("v23.5.0\n", "--permission"),
        ("v24.1.0\n", "--permission"),
        ("v22.12.0\n", "--experimental-permission"),
        ("v23.4.0\n", "--experimental-permission"),
        ("v20.18.1\n", "--experimental-permission"),
    ]:
        monkeypatch.setattr(sandbox.subprocess, "check_output", lambda *a, _v=ver, **k: _v)
        assert sandbox.node_permission_flag(f"/usr/bin/node-{ver.strip()}") == expected
    for bad in ("v18.20.0\n", "unknown-runtime\n"):
        monkeypatch.setattr(sandbox.subprocess, "check_output", lambda *a, _v=bad, **k: _v)
        with pytest.raises(sandbox.InputIssue):
            sandbox.node_permission_flag(f"/usr/bin/node-{bad.strip()}")
    sandbox.node_permission_flag.cache_clear()


def test_sandbox_execution_security_types_and_pool_close():
    tbl = infer._sheet([["Item", "Price", "Qty"], ["Apple", 1.5, 10]])
    with sandbox.FormulaExecutorPool(workers=2) as pool:
        assert pool.execute(tbl, "Z100", "=B2*C2").value == 15
        err = pool.execute(tbl, "Z100", '=B2*C2+"abc"')
        assert err.status == "excel_error" and err.error_type == "#VALUE!"
        assert pool.execute(tbl, "Z100", '=VLOOKUP("Apple", A2:B2, 2, FALSE)').value == 1.5
        assert pool.execute(tbl, "Z100", '=WEBSERVICE("https://example.com")').status == "blocked"
        assert pool.execute(tbl, "Z100", '=INDIRECT("B2")').status == "blocked"
        assert pool.execute(tbl, "Z100", "=RAND()").status == "unsupported"
        assert pool.execute(tbl, "Z100", "=B2*C2", timeout=0.0).status == "timeout"
    with pytest.raises(RuntimeError):
        pool.execute(tbl, "Z100", "=B2*C2")

    # Float 1.0 must not silently coerce to boolean False.
    bad_bool = {"sheetNames": ["Sheet1"], "sheets": {"Sheet1": {"cells": {"A1": {"t": "b", "v": 1.0}}}}}
    with pytest.raises(sandbox.InputIssue):
        sandbox.load_table(bad_bool)


def test_prompt_target_masking_and_anti_leakage():
    canary_tbl = {
        "sheetNames": ["Sales 2025"],
        "sheets": {
            "Sales 2025": {
                "cells": {
                    "A1": {"t": "s", "v": "Total"},
                    "B1": {"t": "n", "v": 42},
                    "C1": {"t": "f", "v": "=SECRET_CANARY_FORMULA(B1)"},
                }
            }
        },
    }
    case = {
        "id": "leak:test",
        "error": "silent_range",
        "target": "'Sales 2025'!$C$1",
        "question": "Return B1",
        "bad": "=B1+1",
        "gold": "=B1",
        "table": canary_tbl,
        "variants": [canary_tbl],
    }
    for mode in ("repair", "regenerate"):
        text = prompts.build_messages(case, mode=mode)[1]["content"]
        assert "SECRET_CANARY_FORMULA" not in text
        assert "silent_range" not in text
    retry_a = prompts.build_retry_messages(case, "=B1+1", {"status": "excel_error", "error_type": "#VALUE!"})
    mutated = copy.deepcopy(case)
    mutated["gold"] = "=DIFFERENT_GOLD"
    mutated["variants"] = []
    retry_b = prompts.build_retry_messages(mutated, "=B1+1", {"status": "excel_error", "error_type": "#VALUE!"})
    assert retry_a == retry_b
    assert prompts._visible_runtime_error("#INTERNAL_TAG") is None
    assert prompts._visible_runtime_error("#DIV/0!") == "#DIV/0!"


def test_prompt_type_annotations_small_budget_and_extraction():
    text_num_tbl = {"sheetNames": ["Sheet1"], "sheets": {"Sheet1": {"cells": {"A1": {"t": "s", "v": "10"}}}}}
    assert '"10" [text]' in prompts.serialize_table(text_num_tbl)
    assert all(r is None or r >= 1 for r in prompts._select_rows(50, 6, None))
    assert prompts.extract_formula("=B2*C2") == "=B2*C2"
    assert prompts.extract_formula("<think>reasoning</think>\n=SUM(A1:A3)") == "=SUM(A1:A3)"
    assert prompts.extract_formula("<think>truncated reasoning without close") is None
    assert prompts.extract_formula("```excel\n=AVERAGE(B2:B4)\n```") == "=AVERAGE(B2:B4)"


def test_fixed_denominator_no_selection_bias_and_duplicate_ids():
    base_case = _case("demo:value_text")
    cases = [dict(base_case, id=f"c:{i}") for i in range(10)]
    # 1 correct + 9 parse_error predictions MUST score 10% (fixed denominator), NOT 100%.
    preds = [{"id": "c:0", "formula": "=B2*C2"}] + [{"id": f"c:{i}", "formula": "=SUM("} for i in range(1, 10)]
    m = evaluate.evaluate_predictions(cases, preds, workers=2)["metrics"]
    assert m["strict_execution_accuracy"] == {"n": 1, "d": 10, "rate": 0.1}
    assert m["conditional_strict_accuracy"] == {"n": 1, "d": 1, "rate": 1.0}
    assert m["execution_coverage"] == {"n": 1, "d": 10, "rate": 0.1}
    assert m["per_error_accuracy"]["#VALUE!"] == {"n": 1, "d": 10, "rate": 0.1}

    with pytest.raises(ValueError, match="Duplicate"):
        evaluate.evaluate_predictions(cases[:1], [{"id": "c:0", "formula": "=B2*C2"}, {"id": "c:0", "formula": "=1"}])
    assert not evaluate.same_value(10**9, 10**9 + 1)


def test_lazy_mask_gate_and_case_sensitive_fix():
    assert infer.is_rejected_lazy_mask({"status": "excel_error", "error_type": "#DIV/0!"}, "=B2/C2", "=B2/IFERROR(C2,0)")
    assert not infer.is_rejected_lazy_mask({"status": "excel_error", "error_type": "#DIV/0!"}, "=B2/C2", '=IFERROR(B2/C2,"")')
    assert infer.is_rejected_lazy_mask({"status": "excel_error", "error_type": "#NAME?"}, "=AVG(B2:B4)", '=IFERROR(AVG(B2:B4),"")')
    assert not infer.is_rejected_lazy_mask({"status": "excel_error", "error_type": "#NAME?"}, "=AVG(B2:B4)", "=AVERAGE(B2:B4)")
    # Case-sensitive literal repair must not be considered identical to Pass-1.
    assert sandbox.excel_formula('=FIND("A",A1)') != sandbox.excel_formula('=FIND("a",A1)')


def test_counterfactual_variants_catch_coincidence_and_constant_shortcuts():
    silent = _case("demo:silent_range_trap")
    bad_res = evaluate.evaluate_predictions([silent], [{"id": silent["id"], "formula": silent["bad"]}], workers=1)
    assert bad_res["metrics"]["strict_execution_accuracy"]["rate"] == 1.0
    assert bad_res["metrics"]["multi_test_execution_accuracy"]["rate"] == 0.0
    gold_res = evaluate.evaluate_predictions([silent], [{"id": silent["id"], "formula": silent["gold"]}], workers=1)
    assert gold_res["metrics"]["multi_test_execution_accuracy"]["rate"] == 1.0

    # Constant ="" must fail div0 and na_missing thanks to counterfactual variants.
    with sandbox.FormulaExecutorPool(workers=1) as pool:
        for cid in ("demo:div0", "demo:na_missing"):
            ok, _ = infer.verify_case_tables(pool, _case(cid), '=""')
            assert not ok


def test_lenient_div0_diagnostic_and_demo_dry_run():
    case = _case("demo:div0")
    zero_fallback = evaluate.evaluate_predictions([case], [{"id": case["id"], "formula": "=IF(C2=0,0,B2/C2)"}], workers=1)
    assert zero_fallback["metrics"]["strict_execution_accuracy"]["rate"] == 0.0
    assert zero_fallback["metrics"]["lenient_execution_accuracy"]["rate"] == 1.0
    infer.run_dry_run(infer.DEMO_CASES, workers=2)
