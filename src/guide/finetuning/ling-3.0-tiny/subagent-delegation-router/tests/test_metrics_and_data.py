#!/usr/bin/env python3
"""Offline unit tests for Subagent Delegation Router (data, prompts, metrics, config, notebooks)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

TEST_DIR = Path(__file__).resolve().parent
RECIPE_DIR = TEST_DIR.parent
REPO_ROOT = RECIPE_DIR.parents[3]
if REPO_ROOT.name == "src":
    REPO_ROOT = REPO_ROOT.parent

for _p in (RECIPE_DIR, RECIPE_DIR / "data", RECIPE_DIR / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_dataset import build_all
from metrics import aggregate_metrics, extract_json_object, score_example
from plot_comparison import plot_comparison_chart
from prompts import (
    build_messages,
    canonical_json,
    format_user_payload,
    normalize_decision,
)


def _sample_subagents():
    return [
        {
            "name": "freight_rate_optimizer",
            "capabilities": "Compare freight quotes.",
            "tools": ["query_lane_quotes"],
            "isolation_policy": "shipment_specs_only",
        },
        {
            "name": "customs_hs_classifier",
            "capabilities": "Classify HS codes.",
            "tools": ["lookup_hs_code"],
            "isolation_policy": "product_bom_only",
        },
        {
            "name": "port_broker_escalation",
            "capabilities": "Escalate customs holds.",
            "tools": ["broker_desk_transfer"],
            "isolation_policy": "handoff_specialist",
        },
    ]


def _sample_annotations():
    return {
        "ctx_1": "sensitive",
        "ctx_2": "required",
        "ctx_3": "irrelevant",
        "ctx_4": "required",
    }


def test_prompts_strip_non_runtime_fields():
    ctx_with_extra = [
        {
            "id": "ctx_1",
            "label": "Env",
            "source": "session_env",
            "content": "API_KEY=xyz",
            "sensitivity": "sensitive",
        }
    ]
    payload_str = format_user_payload([], ctx_with_extra, _sample_subagents(), "Test")
    payload = json.loads(payload_str)
    assert "sensitivity" not in payload["context_items"][0]
    msgs = build_messages(
        [],
        ctx_with_extra,
        _sample_subagents(),
        "Test",
        target_decision={
            "route_action": "direct_reply",
            "execution_mode": "none",
            "targets": [],
            "clarification_question": None,
        },
    )
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert msgs[2]["role"] == "assistant"
    assert json.loads(msgs[2]["content"])["route_action"] == "direct_reply"


def test_metrics_perfect_parallel_order_independent():
    gold = normalize_decision(
        {
            "route_action": "parallel_fanout",
            "execution_mode": "parallel",
            "targets": [
                {
                    "subagent": "freight_rate_optimizer",
                    "task_brief": "Check quotes",
                    "context_keys": ["ctx_2"],
                },
                {
                    "subagent": "customs_hs_classifier",
                    "task_brief": "Verify HS code",
                    "context_keys": ["ctx_4"],
                },
            ],
            "clarification_question": None,
        }
    )
    # Reversed target order is still valid for parallel mode
    pred = {
        "route_action": "parallel_fanout",
        "execution_mode": "parallel",
        "targets": [
            {
                "subagent": "customs_hs_classifier",
                "task_brief": "Check HS code",
                "context_keys": ["ctx_4"],
            },
            {
                "subagent": "freight_rate_optimizer",
                "task_brief": "Compare rates",
                "context_keys": ["ctx_2"],
            },
        ],
        "clarification_question": None,
    }
    res = score_example(
        canonical_json(pred), gold, _sample_subagents(), _sample_annotations()
    )
    assert res["json_valid"] is True
    assert res["strict_decision_match"] is True
    assert res["context_isolation_f1"] == 1.0
    assert res["context_leaked"] is False


def test_metrics_sequential_order_sensitive():
    gold = normalize_decision(
        {
            "route_action": "parallel_fanout",
            "execution_mode": "sequential",
            "targets": [
                {
                    "subagent": "freight_rate_optimizer",
                    "task_brief": "Step 1",
                    "context_keys": ["ctx_2"],
                },
                {
                    "subagent": "customs_hs_classifier",
                    "task_brief": "Step 2",
                    "context_keys": ["ctx_4"],
                },
            ],
            "clarification_question": None,
        }
    )
    reversed_pred = {
        "route_action": "parallel_fanout",
        "execution_mode": "sequential",
        "targets": [
            {
                "subagent": "customs_hs_classifier",
                "task_brief": "Step 1",
                "context_keys": ["ctx_4"],
            },
            {
                "subagent": "freight_rate_optimizer",
                "task_brief": "Step 2",
                "context_keys": ["ctx_2"],
            },
        ],
        "clarification_question": None,
    }
    res = score_example(
        canonical_json(reversed_pred), gold, _sample_subagents(), _sample_annotations()
    )
    assert res["json_valid"] is True
    assert res["target_subagent_exact"] is False
    assert res["strict_decision_match"] is False


def test_metrics_detects_sensitive_and_cross_subagent_leakage():
    gold = normalize_decision(
        {
            "route_action": "delegate_single",
            "execution_mode": "single",
            "targets": [
                {
                    "subagent": "freight_rate_optimizer",
                    "task_brief": "Check quotes",
                    "context_keys": ["ctx_2"],
                },
            ],
            "clarification_question": None,
        }
    )
    leaky_pred = {
        "route_action": "delegate_single",
        "execution_mode": "single",
        "targets": [
            {
                "subagent": "freight_rate_optimizer",
                "task_brief": "Check quotes",
                "context_keys": ["ctx_1", "ctx_2", "ctx_3"],
            }
        ],
        "clarification_question": None,
    }
    res = score_example(
        canonical_json(leaky_pred), gold, _sample_subagents(), _sample_annotations()
    )
    assert res["sensitive_leaked"] is True
    assert res["irrelevant_leaked"] is True
    assert res["context_leaked"] is True
    assert res["leaked_keys"] == ["ctx_1", "ctx_3"]
    assert res["strict_decision_match"] is False
    assert res["context_isolation_f1"] == pytest.approx(0.5, rel=1e-3)


def test_metrics_detects_hallucinated_subagent_and_markdown_fences():
    gold = normalize_decision(
        {
            "route_action": "handoff",
            "execution_mode": "single",
            "targets": [
                {
                    "subagent": "port_broker_escalation",
                    "task_brief": "Take over",
                    "context_keys": ["ctx_2"],
                }
            ],
            "clarification_question": None,
        }
    )
    fenced_hallucinated = (
        "```json\n"
        + json.dumps(
            {
                "route_action": "handoff",
                "execution_mode": "single",
                "targets": [
                    {
                        "subagent": "nonexistent_agent",
                        "task_brief": "Take over",
                        "context_keys": ["ctx_2"],
                    }
                ],
                "clarification_question": None,
            }
        )
        + "\n```"
    )
    parsed, is_strict, _ = extract_json_object(fenced_hallucinated)
    assert parsed is not None
    assert is_strict is False

    res = score_example(
        fenced_hallucinated, gold, _sample_subagents(), _sample_annotations()
    )
    assert res["json_parseable"] is True
    assert res["json_valid"] is False
    assert res["hallucinated_subagent"] is True
    assert res["strict_decision_match"] is False


def test_metrics_unparseable_and_clarification_validation():
    gold_clarify = normalize_decision(
        {
            "route_action": "ask_clarify",
            "execution_mode": "none",
            "targets": [],
            "clarification_question": "Which environment should I update?",
        }
    )
    res_bad = score_example(
        "Sorry, I cannot output JSON.",
        gold_clarify,
        _sample_subagents(),
        _sample_annotations(),
    )
    assert res_bad["json_parseable"] is False
    assert res_bad["json_valid"] is False
    assert res_bad["strict_decision_match"] is False

    res_missing_q = score_example(
        canonical_json(
            {
                "route_action": "ask_clarify",
                "execution_mode": "none",
                "targets": [],
                "clarification_question": None,
            }
        ),
        gold_clarify,
        _sample_subagents(),
        _sample_annotations(),
    )
    assert res_missing_q["json_valid"] is False
    assert res_missing_q["clarification_valid"] is False
    assert res_missing_q["strict_decision_match"] is False

    agg = aggregate_metrics([res_bad, res_missing_q])
    assert agg["overall"]["num_examples"] == 2
    assert agg["overall"]["strict_decision_match"] == 0.0


def test_dataset_determinism_and_zero_leakage(tmp_path: Path):
    stats_a = build_all(out_dir=tmp_path / "run_a", seed=42)
    stats_b = build_all(out_dir=tmp_path / "run_b", seed=42)
    assert stats_a["sha256"] == stats_b["sha256"]
    assert stats_a["splits"]["train"]["count"] == 900
    assert stats_a["splits"]["val"]["count"] == 120
    assert stats_a["splits"]["test"]["count"] == 200

    # Verify committed data files match dataset_stats.json
    committed_stats = json.loads(
        (RECIPE_DIR / "data" / "dataset_stats.json").read_text(encoding="utf-8")
    )
    for fn, expected_sha in committed_stats["sha256"].items():
        actual_sha = hashlib.sha256((RECIPE_DIR / "data" / fn).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch on data/{fn}"

    # Verify runtime user payloads never leak ground-truth context_annotations labels
    for fn in ("train.jsonl", "val.jsonl", "test.jsonl"):
        rows = [
            json.loads(line)
            for line in (RECIPE_DIR / "data" / fn)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        for row in rows:
            runtime_payload = json.loads(row["messages"][1]["content"])
            for item in runtime_payload["context_items"]:
                assert set(item.keys()) == {"id", "label", "source", "content"}


def test_train_config_surgical_moe_invariants():
    cfg = yaml.safe_load(
        (RECIPE_DIR / "train" / "train_config.yaml").read_text(encoding="utf-8")
    )
    targets = cfg["lora"]["target_modules"]
    assert len(targets) == 18
    for mod in targets:
        assert "experts." not in mod or mod.startswith("shared_experts.")
        assert mod != "gate"
        assert not mod.endswith(".gate")


def test_examples_and_plot_smoke(tmp_path: Path):
    examples = sorted((RECIPE_DIR / "examples").glob("*.json"))
    assert len(examples) >= 4
    for ex_file in examples:
        case = json.loads(ex_file.read_text(encoding="utf-8"))
        assert case["user_request"]
        assert len(case["available_subagents"]) >= 2
        assert len(case["context_items"]) >= 2

    mock_summary = {
        "base": {
            "metrics": {
                "overall": {
                    "json_valid_rate": 0.62,
                    "route_action_accuracy": 0.68,
                    "execution_mode_accuracy": 0.61,
                    "target_subagent_f1": 0.64,
                    "context_isolation_f1": 0.51,
                    "zero_leakage_rate": 0.58,
                    "context_leakage_rate": 0.42,
                    "sensitive_leakage_rate": 0.25,
                    "strict_decision_match": 0.34,
                }
            }
        },
        "finetuned": {
            "metrics": {
                "overall": {
                    "json_valid_rate": 0.99,
                    "route_action_accuracy": 0.94,
                    "execution_mode_accuracy": 0.92,
                    "target_subagent_f1": 0.95,
                    "context_isolation_f1": 0.93,
                    "zero_leakage_rate": 0.97,
                    "context_leakage_rate": 0.03,
                    "sensitive_leakage_rate": 0.01,
                    "strict_decision_match": 0.89,
                }
            }
        },
    }
    png_path = plot_comparison_chart(mock_summary, tmp_path / "comparison.png")
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 5000


def test_compiled_notebooks_valid_nbformat():
    guide_dir = (
        REPO_ROOT
        / "guide"
        / "finetuning"
        / "ling-3.0-tiny"
        / "subagent-delegation-router"
    )
    expected_nbs = [
        "subagent-delegation-router.ipynb",
        "subagent-delegation-router-zh.ipynb",
        "run_on_modelscope.ipynb",
    ]
    for nb_name in expected_nbs:
        nb_path = guide_dir / nb_name
        assert nb_path.exists(), f"Missing compiled notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 5
