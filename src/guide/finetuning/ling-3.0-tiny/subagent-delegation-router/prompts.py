#!/usr/bin/env python3
"""Shared prompt contract and canonical JSON formatting for Subagent Delegation Router.

Used identically by dataset construction, LoRA training, evaluation, and CLI inference
so there is zero prompt/format skew between training and deployment.
"""

from __future__ import annotations

import json
from typing import Any

ROUTE_ACTIONS = (
    "direct_reply",
    "delegate_single",
    "parallel_fanout",
    "handoff",
    "ask_clarify",
)

EXECUTION_MODES = (
    "none",
    "single",
    "parallel",
    "sequential",
)

SYSTEM_PROMPT = """\
You are a multi-agent orchestrator router. Given conversation_history, context_items, available_subagents, and user_request, output ONLY one strict JSON object matching this exact schema (no markdown fences, no commentary):
{
  "route_action": "direct_reply | delegate_single | parallel_fanout | handoff | ask_clarify",
  "execution_mode": "none | single | parallel | sequential",
  "targets": [
    {
      "subagent": "<exact name from available_subagents>",
      "task_brief": "<focused self-contained subtask instruction>",
      "context_keys": ["<minimal necessary context_items IDs for this subagent>"]
    }
  ],
  "clarification_question": "<non-empty string only when route_action == ask_clarify, else null>"
}

Routing rules:
1. direct_reply (execution_mode="none", targets=[], clarification_question=null): Answerable directly from general knowledge or already-present context without running subagent tools.
2. ask_clarify (execution_mode="none", targets=[], clarification_question="<concise question in the user's language>"): Critical scope, target, or confirmation is missing/ambiguous and delegating could perform the wrong action.
3. delegate_single (execution_mode="single", targets=[1 item], clarification_question=null): One specialist subagent runs a scoped subtask and returns results to the orchestrator.
4. parallel_fanout (execution_mode="parallel" for independent subtasks OR "sequential" when later subtasks depend on earlier subtasks' outputs, targets=[2+ items in execution order], clarification_question=null): Decompose multi-part requests across specialized subagents.
5. handoff (execution_mode="single", targets=[1 item], clarification_question=null): Transfer full session ownership to a specialist/escalation subagent (e.g., live incident commander, compliance/legal desk, billing dispute agent).
6. Strict least-privilege context isolation: For each target, include ONLY the minimal context_keys required for that subagent's task. NEVER pass secrets/credentials, unrelated PII, or irrelevant background notes. Never invent subagent names or context IDs."""


def canonical_json(obj: Any) -> str:
    """Serialize an object to deterministic compact JSON (UTF-8, no ASCII escaping)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def format_user_payload(
    conversation_history: list[dict[str, str]],
    context_items: list[dict[str, Any]],
    available_subagents: list[dict[str, Any]],
    user_request: str,
) -> str:
    """Build the runtime user message JSON payload (never contains ground-truth annotations)."""
    # Strip any non-runtime annotation fields defensively if callers pass rich dicts
    clean_context = [
        {
            "id": item["id"],
            "label": item["label"],
            "source": item["source"],
            "content": item["content"],
        }
        for item in context_items
    ]
    clean_subagents = [
        {
            "name": sa["name"],
            "capabilities": sa["capabilities"],
            "tools": sa["tools"],
            "isolation_policy": sa["isolation_policy"],
        }
        for sa in available_subagents
    ]
    payload = {
        "conversation_history": conversation_history,
        "context_items": clean_context,
        "available_subagents": clean_subagents,
        "user_request": user_request,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_messages(
    conversation_history: list[dict[str, str]],
    context_items: list[dict[str, Any]],
    available_subagents: list[dict[str, Any]],
    user_request: str,
    target_decision: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Construct OpenAI-style chat messages for prompt-only inference or SFT training."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": format_user_payload(
                conversation_history=conversation_history,
                context_items=context_items,
                available_subagents=available_subagents,
                user_request=user_request,
            ),
        },
    ]
    if target_decision is not None:
        messages.append(
            {"role": "assistant", "content": canonical_json(target_decision)}
        )
    return messages


def normalize_decision(decision: dict[str, Any]) -> dict[str, Any]:
    """Return a canonically ordered copy of a routing decision dict."""
    targets = []
    for t in decision.get("targets", []):
        targets.append(
            {
                "subagent": t["subagent"],
                "task_brief": t["task_brief"],
                "context_keys": sorted(t.get("context_keys", [])),
            }
        )
    return {
        "route_action": decision["route_action"],
        "execution_mode": decision["execution_mode"],
        "targets": targets,
        "clarification_question": decision.get("clarification_question", None),
    }
