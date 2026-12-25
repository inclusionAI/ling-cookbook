"""Build the curated 9-sample 3-state diagnostic set (`data/diagnostic/diag_9.jsonl`).

Covers all 3 modalities (`code_log`, `web_doc`, `json_api`) x 3 integrity states
(`high`, `partial`, `none`), strictly under 4K tokens each, plus frozen-snapshot
followup lookup tables for controlled 2-turn Agent evaluation on `partial` cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ling_compress.chunkers import Modality, chunk_document, estimate_tokens
from ling_compress.prompts import build_messages
from ling_compress.schema import CompressorOutput, Relevance


def _make_diag_record(
    sample_id: str,
    group_id: str,
    modality: Modality,
    gold_state: Relevance,
    query: str,
    raw_text: str,
    gold_markers: list[str],
    missing_info: str | None,
    structured_gold: dict[str, Any],
    gold_answer: str | None,
    followup_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    blocks = chunk_document(raw_text, modality=modality)
    for b in blocks:
        assert raw_text[b.char_start : b.char_end] == b.text, f"Offset mismatch in {sample_id}:{b.block_id}"
    valid_ids = [b.block_id for b in blocks]
    gold_blocks = (
        []
        if gold_state == "none"
        else [b.block_id for b in blocks if any(m in b.text for m in gold_markers)]
    )
    if gold_state != "none":
        assert gold_blocks, f"Missing gold blocks for {sample_id}"

    out = CompressorOutput(
        modality=modality,
        relevance=gold_state,
        kept_blocks=gold_blocks,
        key_facts=[],
        missing_info=missing_info,
    )
    messages = build_messages(query=query, blocks=blocks, modality=modality, mode="pure_pointer")
    messages.append({"role": "assistant", "content": json.dumps(out.model_dump(), ensure_ascii=False)})
    approx_in = sum(estimate_tokens(m["content"], modality=modality if i == 1 else None) for i, m in enumerate(messages[:-1]))
    assert approx_in < 4096, f"{sample_id} exceeds 4K diagnostic budget ({approx_in})"

    return {
        "id": sample_id,
        "group_id": group_id,
        "source": "diagnostic_curated_9",
        "mode": "pure_pointer",
        "modality": modality,
        "gold_state": gold_state,
        "length_bucket": "2k-4k",
        "approx_input_tokens": approx_in,
        "query": query,
        "raw_text": raw_text,
        "valid_block_ids": valid_ids,
        "block_token_counts": {b.block_id: b.approx_tokens for b in blocks},
        "gold_blocks": gold_blocks,
        "gold_answer": gold_answer,
        "is_negative": gold_state == "none",
        "structured_gold": structured_gold,
        "followup_snapshot": followup_snapshot or {},
        "messages": messages,
    }


def build_diag_9() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # ---- 1-3: code_log (high / partial / none) with lookalike Traceback distractors
    code_distractor = (
        "=== FILE: src/billing/tax.py ===\n"
        "def compute_tax(amount: int) -> int:\n"
        "    if amount < 0:\n"
        "        raise ValueError('negative amount')\n"
        "    return round(amount * 0.08)\n\n"
        "=== FILE: pytest_ci_01.log ===\n"
        "FAILED tests/test_billing.py::test_tax - ValueError: negative amount\n"
        "Traceback (most recent call last):\n"
        "  File \"src/billing/tax.py\", line 3, in compute_tax\n"
        "    raise ValueError('negative amount')\n"
        "ValueError: negative amount\n\n"
        "=== FILE: src/cache/lru.py ===\n"
        "def evict_oldest(store: dict) -> None:\n"
        "    if store:\n"
        "        store.pop(next(iter(store)))\n\n"
    )
    code_caller = (
        "=== FILE: src/auth/session.py ===\n"
        "def refresh_session(token: str) -> dict:\n"
        "    claims = decode_jwt(token)\n"
        "    return {'user': claims['sub']}\n\n"
    )
    code_callee = (
        "=== FILE: src/auth/jwt_core.py ===\n"
        "def decode_jwt(token: str) -> dict:\n"
        "    if '.' not in token:\n"
        "        raise TokenFormatError('missing dot separator')\n"
        "    return {'sub': token.split('.')[0]}\n\n"
    )
    code_tb = (
        "=== FILE: pytest_ci_auth.log ===\n"
        "FAILED tests/test_session.py::test_refresh - TokenFormatError: missing dot separator\n"
        "Traceback (most recent call last):\n"
        "  File \"src/auth/session.py\", line 3, in refresh_session\n"
        "    claims = decode_jwt(token)\n"
        "  File \"src/auth/jwt_core.py\", line 3, in decode_jwt\n"
        "    raise TokenFormatError('missing dot separator')\n"
        "TokenFormatError: missing dot separator\n\n"
    )
    code_q = "定位 test_refresh 失败的调用链：找出报错堆栈、refresh_session 定义及其调用的 decode_jwt 定义。"

    records.append(
        _make_diag_record(
            "diag_code_high", "diag_code", "code_log", "high", code_q,
            code_distractor + code_caller + code_callee + code_tb,
            ["def refresh_session", "def decode_jwt", "TokenFormatError: missing dot separator"],
            None,
            {"known": {"caller": "refresh_session", "callee": "decode_jwt", "error": "TokenFormatError"}, "unknown": []},
            "refresh_session -> decode_jwt raises TokenFormatError",
        )
    )
    records.append(
        _make_diag_record(
            "diag_code_partial", "diag_code", "code_log", "partial", code_q,
            code_distractor + code_caller + code_tb,
            ["def refresh_session", "TokenFormatError: missing dot separator"],
            "缺失 decode_jwt 源码",
            {"known": {"caller": "refresh_session", "error": "TokenFormatError"}, "unknown": ["callee_source"]},
            None,
            followup_snapshot={"decode_jwt": code_callee},
        )
    )
    records.append(
        _make_diag_record(
            "diag_code_none", "diag_code", "code_log", "none", code_q,
            code_distractor,
            [],
            "未找到相关代码与堆栈",
            {"known": {}, "unknown": ["caller", "callee", "error"]},
            None,
        )
    )

    # ---- 4-6: web_doc (high / partial / none) with same-topic distractors
    web_distractor = (
        "## Pro Tier Rate Limits\n\n"
        "Pro workspaces receive 600 requests per minute (RPM) sustained quota and 1,200 RPM burst allowance. "
        "Legacy v1 webhooks remain deprecated.\n\n"
        "## Standard Retry Guidance\n\n"
        "Clients encountering HTTP 503 should wait 5 seconds before retrying.\n\n"
    )
    web_hop1 = (
        "## Enterprise v3 Rate Limits\n\n"
        "Enterprise v3 workspaces receive 6,000 RPM sustained quota with a 12,000 RPM burst allowance per region.\n\n"
    )
    web_hop2 = (
        "## HTTP 429 Throttling Headers\n\n"
        "When Enterprise v3 receives HTTP 429, clients must back off using the Retry-After and X-RateLimit-Reset headers.\n\n"
    )
    web_q = "查出 Enterprise v3 的持续限流 RPM 以及触发 HTTP 429 时的官方退避响应头。"

    records.append(
        _make_diag_record(
            "diag_web_high", "diag_web", "web_doc", "high", web_q,
            web_distractor + web_hop1 + web_hop2,
            ["## Enterprise v3 Rate Limits", "## HTTP 429 Throttling Headers"],
            None,
            {"known": {"rpm": "6,000", "header": "Retry-After"}, "unknown": []},
            "6,000 RPM; Retry-After and X-RateLimit-Reset",
        )
    )
    records.append(
        _make_diag_record(
            "diag_web_partial", "diag_web", "web_doc", "partial", web_q,
            web_distractor + web_hop1,
            ["## Enterprise v3 Rate Limits"],
            "缺失 HTTP 429 退避说明",
            {"known": {"rpm": "6,000"}, "unknown": ["retry_header"]},
            None,
            followup_snapshot={"HTTP 429": web_hop2, "429": web_hop2},
        )
    )
    records.append(
        _make_diag_record(
            "diag_web_none", "diag_web", "web_doc", "none", web_q,
            web_distractor,
            [],
            "未找到目标文档证据",
            {"known": {}, "unknown": ["rpm", "retry_header"]},
            None,
        )
    )

    # ---- 7-9: json_api (high / partial / none) based on HANDOFF.md INC-72590 3-hop case
    distractor_inc = {
        "incident_id": "INC-10001", "severity": "P1", "service_id": "svc-billing-01",
        "summary": "Latency spike & container restart loop",
    }
    distractor_svc = {
        "service_id": "svc-billing-01", "node_id": "node-us-west-09", "policy_id": "pol-rate-101",
        "status": "CrashLoopBackOff", "last_exit_code": 137,
    }
    distractor_pol = {
        "policy_id": "pol-rate-101", "memory_limit_mb": 512, "auto_evict": True,
    }
    target_inc = {
        "incident_id": "INC-72590", "severity": "P1", "service_id": "svc-gateway-87",
        "summary": "Latency spike & container restart loop",
    }
    target_svc = {
        "service_id": "svc-gateway-87", "node_id": "node-eu-west-14", "policy_id": "pol-rate-958",
        "status": "CrashLoopBackOff", "last_exit_code": 137,
    }
    target_pol = {
        "policy_id": "pol-rate-958", "memory_limit_mb": 2048, "auto_evict": True,
    }
    json_q = (
        "追踪告警工单 INC-72590 的 3 跳关联信息：先查它关联的 service_id，"
        "再定位所在 node_id 及退出码，最后查出对应 policy_id 的内存配额上限 memory_limit_mb。"
    )

    high_payload = json.dumps(
        {
            "incidents": [distractor_inc, target_inc],
            "services": [distractor_svc, target_svc],
            "policies": [distractor_pol, target_pol],
        },
        indent=2,
    )
    partial_payload = json.dumps(
        {
            "incidents": [distractor_inc, target_inc],
            "services": [distractor_svc, target_svc],
            "policies": [distractor_pol],  # target pol-rate-958 omitted!
        },
        indent=2,
    )
    none_payload = json.dumps(
        {
            "incidents": [distractor_inc],
            "services": [distractor_svc],
            "policies": [distractor_pol],
        },
        indent=2,
    )

    records.append(
        _make_diag_record(
            "diag_json_high", "diag_json", "json_api", "high", json_q,
            high_payload,
            ['"INC-72590"', '"svc-gateway-87"', '"pol-rate-958"'],
            None,
            {
                "known": {
                    "service_id": "svc-gateway-87",
                    "node_id": "node-eu-west-14",
                    "last_exit_code": 137,
                    "policy_id": "pol-rate-958",
                    "memory_limit_mb": 2048,
                },
                "unknown": [],
            },
            "svc-gateway-87 on node-eu-west-14 (exit 137), pol-rate-958 limit 2048 MB",
        )
    )
    records.append(
        _make_diag_record(
            "diag_json_partial", "diag_json", "json_api", "partial", json_q,
            partial_payload,
            ['"INC-72590"', '"svc-gateway-87"'],
            "缺失策略内存上限记录",
            {
                "known": {
                    "service_id": "svc-gateway-87",
                    "node_id": "node-eu-west-14",
                    "last_exit_code": 137,
                    "policy_id": "pol-rate-958",
                },
                "unknown": ["memory_limit_mb"],
            },
            None,
            followup_snapshot={
                "pol-rate-958": json.dumps(target_pol, indent=2),
                "pol-rate-101": json.dumps(distractor_pol, indent=2),
            },
        )
    )
    records.append(
        _make_diag_record(
            "diag_json_none", "diag_json", "json_api", "none", json_q,
            none_payload,
            [],
            "未找到目标工单记录",
            {
                "known": {},
                "unknown": ["service_id", "node_id", "last_exit_code", "policy_id", "memory_limit_mb"],
            },
            None,
        )
    )

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate curated 9-sample 3-state diagnostic set.")
    parser.add_argument("--output", type=Path, default=Path("data/diagnostic/diag_9.jsonl"))
    args = parser.parse_args()

    recs = build_diag_9()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(recs)} diagnostic samples to {args.output}")


if __name__ == "__main__":
    main()
