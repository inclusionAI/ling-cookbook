"""Unit tests for Paper2Data strict, relaxed, and evidence-grounded evaluator."""

import pytest

from paper2data.evaluator import (
    evaluate_predictions,
    field_matches_relaxed,
    field_matches_strict,
    normalize_gold_record,
)
from paper2data.postprocess import backfill_group_predictions
from paper2data.scanner import Candidate


def _gold(model, dataset, metric, val, span):
    return normalize_gold_record(
        {
            "model": model,
            "test data/set": dataset,
            "metric": metric,
            "value": val,
            "char_index": list(span),
        }
    )


def test_duplicate_value_misassignment_caught_by_evidence_grounded_f1():
    golds = {
        "p1_table1": [
            _gold("BERT-Large", "SGD", "Accuracy", "0.88", (135, 139)),
            _gold("Megatron-GPT - 345M", "Assistant", "Accuracy", "0.88", (192, 196)),
        ]
    }
    # Model swaps spans for the two 0.88 values!
    preds = {
        "p1_table1": [
            {"model": "BERT-Large", "test_dataset": "SGD", "metric": "Accuracy", "value_raw": "0.88", "char_span": [192, 196]},
            {"model": "Megatron-GPT - 345M", "test_dataset": "Assistant", "metric": "Accuracy", "value_raw": "0.88", "char_span": [135, 139]},
        ]
    }
    res = evaluate_predictions(golds, preds, {"p1_table1": "p1"})
    # 4-tuple alone matches both, but evidence-grounded catches BOTH misassignments!
    assert res["strict_full_record"]["f1"] == 1.0
    assert res["evidence_grounded_full_record"]["f1"] == 0.0
    assert res["evidence_grounded_full_record"]["tp"] == 0


def test_relaxed_matching_protects_versions_and_qualifiers():
    # Allowed controlled hyphen/space normalization and frozen metric synonyms
    assert field_matches_relaxed("ResNet18", ["resnet-18"], False) is True
    assert field_matches_relaxed("Acc", ["accuracy"], False, is_metric=True) is True
    assert field_matches_relaxed("F1-score", ["f1"], False, is_metric=True) is True

    # Strictly forbidden version/qualifier conflations
    assert field_matches_relaxed("ResNet", ["resnet-18"], False) is False
    assert field_matches_relaxed("ResNet-50", ["resnet-18"], False) is False
    assert field_matches_relaxed("Top-1", ["top-5"], False, is_metric=True) is False
    assert field_matches_relaxed("CIFAR-10", ["cifar-100"], False) is False
    assert field_matches_relaxed("VQA-v2", ["vqa-v2 what animal"], False) is False

    # Predicting null for non-null gold is always wrong
    assert field_matches_strict(None, ["sgd"], False) is False
    assert field_matches_relaxed(None, ["sgd"], False) is False
    assert field_matches_strict("xx", ["sgd"], False) is False

    # Gold null allows null / xx
    assert field_matches_strict(None, [], True) is True


def test_duplicate_predictions_count_as_fp():
    golds = {"p1_table1": [_gold("BERT", "SGD", "Accuracy", "0.88", (10, 14))]}
    preds = {
        "p1_table1": [
            {"model": "BERT", "test_dataset": "SGD", "metric": "Accuracy", "value_raw": "0.88", "char_span": [10, 14]},
            {"model": "BERT", "test_dataset": "SGD", "metric": "Accuracy", "value_raw": "0.88", "char_span": [10, 14]},
        ]
    }
    res = evaluate_predictions(golds, preds, {"p1_table1": "p1"})
    assert res["strict_full_record"]["tp"] == 1
    assert res["strict_full_record"]["fp"] == 1
    assert res["strict_full_record"]["fn"] == 0
    assert res["evidence_localization"]["fp"] == 1


def test_empty_table_fp_and_invalid_json_fn():
    table_code = "BERT & 0.88 & 0.91"
    cands = [Candidate("N001", "0.88", (7, 11), "auto_scan")]
    bad = backfill_group_predictions("```json\n{\"results\": []}\n```", "p1", "p1_table1", table_code, cands)
    assert bad["json_valid"] is False
    assert bad["records"] == []

    golds = {
        "p1_table1": [_gold("BERT", "SGD", "Accuracy", "0.88", (7, 11))],
        "p1_table2": [],  # negative table with 0 results
    }
    preds = {
        "p1_table1": bad["records"],  # empty because invalid JSON -> FN=1
        "p1_table2": [{"model": "X", "test_dataset": "Y", "metric": "Z", "value_raw": "345M", "char_span": [0, 4]}],  # FP=1
    }
    req_stats = [
        {
            "json_valid": False,
            "total_emitted_ids": 0,
            "invalid_id_count": 0,
            "unsupported_value_count": 0,
            "is_negative_group": False,
            "pred_count": 0,
        },
        {
            "json_valid": True,
            "total_emitted_ids": 1,
            "invalid_id_count": 0,
            "unsupported_value_count": 0,
            "is_negative_group": True,
            "pred_count": 1,
        },
    ]
    res = evaluate_predictions(golds, preds, {"p1_table1": "p1", "p1_table2": "p1"}, request_stats=req_stats)
    assert res["strict_full_record"]["tp"] == 0
    assert res["strict_full_record"]["fp"] == 1
    assert res["strict_full_record"]["fn"] == 1
    assert res["request_diagnostics"]["json_valid_rate"] == 0.5
    assert res["request_diagnostics"]["negative_group_fp_rate"] == 1.0


def test_invalid_evidence_id_not_backfilled_and_value_not_rescaled():
    table_code = "Model & 0.88 & -0.32"
    cands = [Candidate("N001", "0.88", (8, 12), "auto_scan")]
    raw = '{"results": [{"model": "M", "test_dataset": "D", "metric": "Acc", "evidence_id": "N999"}]}'
    out = backfill_group_predictions(raw, "p1", "p1_table1", table_code, cands)
    assert out["json_valid"] is True
    assert out["records"] == []
    assert out["invalid_id_count"] == 1
    assert out["unsupported_value_count"] == 1

    # Numeric value preservation: 0.88 != 88%
    golds = {"p1_table1": [_gold("M", "D", "Acc", "0.88", (8, 12))]}
    preds = {"p1_table1": [{"model": "M", "test_dataset": "D", "metric": "Acc", "value_raw": "88%", "char_span": [8, 12]}]}
    res = evaluate_predictions(golds, preds, {"p1_table1": "p1"})
    assert res["strict_full_record"]["tp"] == 0
    assert res["relaxed_full_record"]["tp"] == 0
