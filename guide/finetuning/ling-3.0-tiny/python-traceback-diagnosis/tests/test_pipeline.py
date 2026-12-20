#!/usr/bin/env python3
"""Automated unit & integration tests for the Traceback2Fix pipeline (CPU-only)."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
import yaml

RECIPE_DIR = Path(__file__).resolve().parent.parent
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from scripts.common import (
    EXCEPTION_TYPES,
    ROOT_CAUSES,
    anonymized_ast_signature,
    apply_single_line_patch,
    compute_macro_f1,
    extract_json_prediction,
    load_jsonl,
    run_in_sandbox,
    save_jsonl,
    serialize_expected_json,
    validate_prediction_schema,
)
from scripts.evaluate import (
    is_complete_top_level_json,
    render_comparison_markdown,
    score_predictions,
)
from scripts.validate_dataset import validate_dataset


def test_config_yaml_t4_safety() -> None:
    cfg_path = RECIPE_DIR / "configs" / "qlora_t4.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["base_model_id"] == "inclusionAI/Ling-3.0-tiny"
    assert cfg["model"]["enable_thinking"] is False
    assert cfg["model"]["load_in_4bit"] is True
    assert cfg["model"]["bnb_4bit_quant_type"] == "nf4"
    assert cfg["lora"]["r"] <= 16
    # Ensure no routed expert or router gate names are listed
    targets = set(cfg["lora"]["target_modules"])
    assert "q_proj" in targets and "dense" in targets
    assert not any("expert" in t or t == "gate" for t in targets)
    assert cfg["data"]["max_seq_len"] <= 1024
    assert cfg["training"]["gradient_checkpointing"] is True
    assert cfg["training"]["per_device_train_batch_size"] <= 4


def test_all_python_scripts_compile() -> None:
    py_files = sorted((RECIPE_DIR / "scripts").glob("*.py"))
    assert len(py_files) >= 9
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


def test_kaggle_notebook_valid_schema_and_syntax() -> None:
    nb_path = RECIPE_DIR / "notebooks" / "kaggle_train_eval.ipynb"
    assert nb_path.is_file(), "Missing notebooks/kaggle_train_eval.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6
    full_src = "\n".join(c.source for c in code_cells)
    assert "transformers==4.57.6" in full_src
    assert "--no-deps" in full_src and "fla-core" in full_src
    assert "CUDA_VISIBLE_DEVICES" in full_src
    assert "train_qlora.py" in full_src
    assert "evaluate.py" in full_src
    for idx, cell in enumerate(code_cells):
        compile(cell.source, f"kaggle_cell_{idx}", "exec")


def test_json_extraction_and_schema_validation() -> None:
    valid_obj = {
        "exception_type": "KeyError",
        "root_cause": "missing_dict_key",
        "faulty_line": 3,
        "fixed_line": "    return d.get(k, 0)",
        "explanation": "Use dict.get to avoid KeyError on missing keys.",
    }
    raw_strict = json.dumps(valid_obj)
    parsed, is_strict = extract_json_prediction(raw_strict)
    assert is_strict is True
    assert parsed == valid_obj
    ok, errs = validate_prediction_schema(parsed, max_line=10)
    assert ok is True and errs == []

    # Markdown-wrapped output should NOT count as strict JSON
    fenced = f"Here is the fix:\n```json\n{raw_strict}\n```"
    parsed2, is_strict2 = extract_json_prediction(fenced)
    assert is_strict2 is False
    assert parsed2 == valid_obj

    # Mismatched exception_type and root_cause must fail validation
    bad_pair = dict(valid_obj, root_cause="off_by_one_index")
    ok_bad, errs_bad = validate_prediction_schema(bad_pair, max_line=10)
    assert ok_bad is False
    assert any("does not belong" in e for e in errs_bad)

    # Multi-line fixed_line must fail validation
    bad_multiline = dict(valid_obj, fixed_line="    x = 1\n    return x")
    ok_ml, _ = validate_prediction_schema(bad_multiline, max_line=10)
    assert ok_ml is False

    # Partial top-level JSON containing an inner Python `{}` literal must NOT trigger early stop
    partial_with_inner_dict = (
        '{"exception_type": "TypeError", "root_cause": "none_type_operation", '
        '"faulty_line": 2, "fixed_line": "    sec = cfg.get(section) or {}'
    )
    assert is_complete_top_level_json(partial_with_inner_dict) is False
    assert is_complete_top_level_json(raw_strict) is True


def test_patch_and_sandbox_execution() -> None:
    buggy = "def avg(xs):\n    return sum(xs) / len(xs)\n"
    test_code = "assert avg([]) == 0.0\nassert avg([2, 4]) == 3.0\n"

    res_buggy = run_in_sandbox(buggy, test_code)
    assert res_buggy.passed is False
    assert res_buggy.exception_type == "ZeroDivisionError"

    patched, err = apply_single_line_patch(buggy, 2, "    return sum(xs) / len(xs) if xs else 0.0")
    assert err is None and patched is not None
    res_fixed = run_in_sandbox(patched, test_code)
    assert res_fixed.passed is True

    # Degenerate wrong fix must fail regression test
    bad_patch, err2 = apply_single_line_patch(buggy, 2, "    return 0.0")
    assert err2 is None and bad_patch is not None
    res_deg = run_in_sandbox(bad_patch, test_code)
    assert res_deg.passed is False


def test_macro_f1_calculation() -> None:
    y_true = ["missing_dict_key", "missing_dict_key", "off_by_one_index", "off_by_one_index"]
    y_pred = ["missing_dict_key", "wrong_key_name", "off_by_one_index", "off_by_one_index"]
    res = compute_macro_f1(y_true, y_pred, ROOT_CAUSES)
    # Class 1: tp=1, fp=0, fn=1 -> P=1.0, R=0.5, F1=2/3=0.6667
    # Class 2: tp=2, fp=0, fn=0 -> F1=1.0
    # Macro over 2 active classes = (0.6667 + 1.0) / 2 = 0.8333
    assert res["num_active_classes"] == 2
    assert abs(res["macro_f1"] - 0.8333) < 1e-3


def test_anonymized_ast_detects_rename_clone() -> None:
    c1 = "def f(a, b):\n    x = a + b\n    return x * 2\n"
    c2 = "def compute(p, q):\n    total = p + q\n    return total * 99\n"
    c3 = "def g(a, b):\n    if a > 0:\n        return a + b\n    return 0\n"
    assert anonymized_ast_signature(c1) == anonymized_ast_signature(c2)
    assert anonymized_ast_signature(c1) != anonymized_ast_signature(c3)


def test_dataset_zero_leakage_and_sandbox_pass() -> None:
    data_dir = RECIPE_DIR / "data"
    assert (data_dir / "train.jsonl").is_file()
    assert (data_dir / "val.jsonl").is_file()
    assert (data_dir / "test.jsonl").is_file()
    report = validate_dataset(
        data_dir=data_dir,
        max_seq_len=768,
        tokenizer_id="none",
        max_workers=8,
        check_ast_overlap=True,
    )
    assert report["passed"] is True, f"Dataset validation failed: {report['failures']}"
    assert report["split_counts"] == {"train": 700, "val": 100, "test": 150}
    assert report["sandbox_passed"] == 950
    assert report["sandbox_failed"] == 0


def test_evaluate_score_only_end_to_end(tmp_path: Path) -> None:
    test_rows = load_jsonl(RECIPE_DIR / "data" / "test.jsonl")[:20]
    subset_path = tmp_path / "test_subset.jsonl"
    save_jsonl(subset_path, test_rows)

    base_preds = []
    qlora_preds = []
    for idx, row in enumerate(test_rows):
        exp = row["expected"]
        if idx % 2 == 0:
            # Simulated Base: markdown fenced + wrong root cause + broken patch
            bad_obj = dict(exp, root_cause="wrong_key_name", fixed_line="    pass")
            base_raw = f"```json\n{json.dumps(bad_obj)}\n```"
        else:
            base_raw = serialize_expected_json(exp)
        base_preds.append({"id": row["id"], "raw_output": base_raw})
        qlora_preds.append({"id": row["id"], "raw_output": serialize_expected_json(exp)})

    base_file = tmp_path / "base_preds.jsonl"
    qlora_file = tmp_path / "qlora_preds.jsonl"
    out_json = tmp_path / "eval_results.json"
    out_md = tmp_path / "comparison.md"
    save_jsonl(base_file, base_preds)
    save_jsonl(qlora_file, qlora_preds)

    cmd = [
        sys.executable,
        str(RECIPE_DIR / "scripts" / "evaluate.py"),
        "--mode",
        "score-only",
        "--test-file",
        str(subset_path),
        "--base-predictions",
        str(base_file),
        "--qlora-predictions",
        str(qlora_file),
        "--out",
        str(out_json),
        "--table-out",
        str(out_md),
        "--sandbox-workers",
        "4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Base vs. QLoRA Comparison" in proc.stdout

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    b = payload["base"]["metrics"]
    q = payload["qlora"]["metrics"]
    assert q["schema_compliance_rate"] == 1.0
    assert q["root_cause_macro_f1"] == 1.0
    assert q["faulty_line_accuracy"] == 1.0
    assert q["exec_pass_at_1"] == 1.0
    assert b["schema_compliance_rate"] == 0.5
    assert b["exec_pass_at_1"] == 0.5
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "Sandbox Exec Pass@1" in md_text
    assert "Root-Cause Macro-F1" in md_text
