"""Frozen prompt templates and field boundary specifications for Paper2Data."""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

from paper2data.scanner import Candidate

SYSTEM_PROMPT = (
    "You are a precise scientific table extraction engine for machine learning papers. "
    "Given a LaTeX table (with optional surrounding paper excerpt) and a list of target numeric "
    "candidates marked inline as [[Nxxx]], identify ONLY the target candidates that represent "
    "experimental evaluation results, and associate each with its model, test_dataset, and metric.\n\n"
    "Field and filtering rules:\n"
    "1. Evaluate ONLY the listed target evidence_ids for this request. Ignore all other numbers.\n"
    "2. Include ONLY experimental evaluation results (scores, accuracies, errors, latencies/metrics evaluated on a test set). "
    "Exclude hyperparameters, parameter counts (e.g., 345M, 1.3B), layer/epoch/sample counts, dataset statistics, "
    "and secondary deltas/std values unless they are standalone evaluation results.\n"
    "3. `model`: core method/model name only; separate ablation or training settings (e.g., use `UNITER` instead of `UNITER w/o Pretraining`).\n"
    "4. `test_dataset`: evaluation dataset or benchmark name, keeping recognizable split/domain qualifiers shown in the table or context.\n"
    "5. `metric`: evaluation metric name as stated in the table or context.\n"
    "6. If a field cannot be determined from the provided text, set it to null. Never invent values or unverified expansions.\n"
    "7. If NONE of the target candidates in this request are experimental results, output {\"results\": []}.\n"
    "8. Output STRICT valid JSON only, matching {\"results\": [{\"model\": ..., \"test_dataset\": ..., \"metric\": ..., \"evidence_id\": \"Nxxx\"}]}. "
    "Do not output markdown fences, explanations, or raw numeric values."
)


def build_user_prompt(
    annotated_table: str,
    target_candidates: Sequence[Candidate],
    context_excerpt: str = "",
) -> str:
    """Build deterministic user message for a single candidate group."""
    cand_lines = [
        f"- {c.evidence_id}: {c.value_raw}" for c in target_candidates
    ]
    parts = [
        "Target candidates to classify (marked inline as [[Nxxx]] in the table):",
        "\n".join(cand_lines),
        "",
        "LaTeX Table:",
        annotated_table.strip(),
    ]
    if context_excerpt and context_excerpt.strip():
        parts.extend(["", "Relevant Paper Excerpt:", context_excerpt.strip()])
    parts.extend([
        "",
        "Return ONLY valid JSON with key \"results\".",
    ])
    return "\n".join(parts)


def build_messages(
    annotated_table: str,
    target_candidates: Sequence[Candidate],
    context_excerpt: str = "",
    few_shot_examples: Optional[Sequence[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Assemble chat messages for zero-shot (Arm A/C) or few-shot (Arm B) inference."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": ex["user"]})
            messages.append({"role": "assistant", "content": ex["assistant"]})
    messages.append(
        {
            "role": "user",
            "content": build_user_prompt(annotated_table, target_candidates, context_excerpt),
        }
    )
    return messages


def format_target_json(records: Sequence[Dict[str, Optional[str]]]) -> str:
    """Canonical compact JSON serialization for assistant targets."""
    cleaned = [
        {
            "model": r.get("model"),
            "test_dataset": r.get("test_dataset"),
            "metric": r.get("metric"),
            "evidence_id": r["evidence_id"],
        }
        for r in records
    ]
    return json.dumps({"results": cleaned}, ensure_ascii=False)
