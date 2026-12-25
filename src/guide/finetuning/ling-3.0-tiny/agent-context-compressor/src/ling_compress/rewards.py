"""Pure-Python 3-state verifiable reward functions (RLVR) for Ling-Compress GRPO training.

Zero GPU/Torch dependency so reward logic is sub-millisecond and unit-testable locally.
Key guarantees:
- Evaluates full 3-state integrity (`high`, `partial`, `none`).
- Penalizes overclaiming (`high` when gold is `partial` or `none`) even with identical kept_blocks.
- Parse failures, timeouts, and all-OOB predictions NEVER earn refusal/recall credit.
- Uses real/estimated token counts (when supplied via `block_token_counts`) for compression reward.
"""

from __future__ import annotations

from typing import Any, Literal

from ling_compress.schema import Relevance, parse_compressor_output

RewardProfile = Literal["default", "recall_rlvr"]


def score_single_completion(
    completion_text: str,
    valid_block_ids: list[str] | set[str],
    gold_blocks: list[str],
    is_negative: bool,
    total_blocks: int | None = None,
    target_min_ratio: float = 4.0,
    gold_state: Relevance | None = None,
    block_token_counts: dict[str, int] | None = None,
    reward_profile: RewardProfile = "default",
) -> dict[str, float]:
    """Compute decomposed verifiable reward in [0.0, 1.0] for one rollout.

    - `default`: balanced SFT/eval reward (format 0.20, state 0.15, recall 0.40, compress 0.25).
    - `recall_rlvr`: GRPO Pareto-shaping reward that adds an explicit All-Hop Exact bonus (+0.25)
      and softer precision pressure so keeping 1-2 safety blocks beats dropping a hop on 8K-16K
      multi-hop QA & variable tracking, while still penalizing overclaim (-0.20) and lazy >=45% keeps.
    """
    valid_set = set(valid_block_ids)
    n_total = total_blocks if total_blocks is not None else max(1, len(valid_set))
    resolved_gold_state: Relevance = (
        gold_state if gold_state is not None else ("none" if is_negative else "high")
    )

    parsed = parse_compressor_output(completion_text, valid_block_ids=valid_set)

    if reward_profile == "recall_rlvr":
        # 1. Format & pointer boundary compliance (max 0.15)
        r_format = 0.0
        if parsed.is_valid_json:
            r_format += 0.04
        if parsed.strict_json_only:
            r_format += 0.03
        if parsed.is_schema_valid:
            r_format += 0.05
        if parsed.is_schema_valid and not parsed.out_of_bounds_ids and not parsed.all_blocks_oob:
            r_format += 0.03

        if not parsed.is_schema_valid or parsed.output is None or parsed.all_blocks_oob:
            return {
                "format": round(r_format, 4),
                "recall": 0.0,
                "compress": 0.0,
                "state": 0.0,
                "refusal": 0.0,
                "total": round(r_format, 4),
            }

        out = parsed.output
        pred_state: Relevance = out.relevance
        pred_set = set(parsed.valid_kept_blocks)
        gold_set = set(gold_blocks)

        # 2. 3-state calibration (max 0.15; strong overclaim penalty -0.20)
        if pred_state == resolved_gold_state:
            r_state = 0.15
        elif pred_state == "high" and resolved_gold_state in ("partial", "none"):
            r_state = -0.20
        else:
            r_state = 0.0

        # 3 & 4. Recall + All-Hop Exact Bonus (max 0.55) & Gentle Compression (max 0.15)
        if resolved_gold_state == "none":
            if pred_state == "none" and not pred_set:
                r_recall = 0.55
                r_compress = 0.15
            else:
                r_recall = 0.0
                r_compress = 0.0
        else:
            if not gold_set:
                recall_ratio = 1.0 if not pred_set else 0.0
                all_hop_ok = not pred_set
            else:
                recall_ratio = len(pred_set & gold_set) / len(gold_set)
                all_hop_ok = gold_set.issubset(pred_set)
            r_recall = 0.30 * recall_ratio + (0.25 if all_hop_ok else 0.0)

            if not pred_set:
                r_compress = 0.0
            else:
                if block_token_counts:
                    tot_tok = max(1, sum(block_token_counts.get(b, 1) for b in valid_set))
                    kept_tok = max(1, sum(block_token_counts.get(b, 1) for b in pred_set))
                    keep_frac = kept_tok / tot_tok
                    comp_ratio = tot_tok / kept_tok
                else:
                    keep_frac = len(pred_set) / max(1, n_total)
                    comp_ratio = n_total / len(pred_set)

                precision = len(pred_set & gold_set) / len(pred_set)
                if keep_frac >= 0.45:
                    r_compress = 0.0
                else:
                    ratio_score = min(1.0, comp_ratio / max(1.0, target_min_ratio))
                    r_compress = 0.15 * (0.35 * precision + 0.65 * ratio_score)
                    if parsed.out_of_bounds_ids:
                        r_compress *= 0.5

        total = max(0.0, r_format + r_recall + r_compress + r_state)
        return {
            "format": round(r_format, 4),
            "recall": round(r_recall, 4),
            "compress": round(r_compress, 4),
            "state": round(r_state, 4),
            "refusal": round(r_state, 4),
            "total": round(total, 4),
        }

    # 1. Format & pointer boundary compliance (max 0.20)
    r_format = 0.0
    if parsed.is_valid_json:
        r_format += 0.06
    if parsed.strict_json_only:
        r_format += 0.04
    if parsed.is_schema_valid:
        r_format += 0.06
    if parsed.is_schema_valid and not parsed.out_of_bounds_ids and not parsed.all_blocks_oob:
        r_format += 0.04

    if not parsed.is_schema_valid or parsed.output is None or parsed.all_blocks_oob:
        return {
            "format": round(r_format, 4),
            "recall": 0.0,
            "compress": 0.0,
            "state": 0.0,
            "refusal": 0.0,
            "total": round(r_format, 4),
        }

    out = parsed.output
    pred_state: Relevance = out.relevance
    pred_set = set(parsed.valid_kept_blocks)
    gold_set = set(gold_blocks)

    # 2. Three-state integrity calibration (max 0.15; overclaim penalty -0.15 when predicting 'high' wrongly)
    if pred_state == resolved_gold_state:
        r_state = 0.15
    elif pred_state == "high" and resolved_gold_state in ("partial", "none"):
        r_state = -0.15
    else:
        r_state = 0.0

    # 3 & 4. Recall (max 0.40) and token-aware compression tightness (max 0.25)
    if resolved_gold_state == "none":
        if pred_state == "none" and not pred_set:
            r_recall = 0.40
            r_compress = 0.25
        else:
            r_recall = 0.0
            r_compress = 0.0
    else:
        if not gold_set:
            recall_ratio = 1.0 if not pred_set else 0.0
        else:
            recall_ratio = len(pred_set & gold_set) / len(gold_set)
        r_recall = 0.40 * recall_ratio

        if not pred_set:
            r_compress = 0.0
        else:
            if block_token_counts:
                tot_tok = max(1, sum(block_token_counts.get(b, 1) for b in valid_set))
                kept_tok = max(1, sum(block_token_counts.get(b, 1) for b in pred_set))
                keep_frac = kept_tok / tot_tok
                comp_ratio = tot_tok / kept_tok
            else:
                keep_frac = len(pred_set) / max(1, n_total)
                comp_ratio = n_total / len(pred_set)

            precision = len(pred_set & gold_set) / len(pred_set)

            # Anti-cheating cliff: lazily selecting >=50% of total content gets 0 compression reward
            if keep_frac >= 0.5:
                r_compress = 0.0
            else:
                ratio_score = min(1.0, comp_ratio / max(1.0, target_min_ratio))
                r_compress = 0.25 * (0.6 * precision + 0.4 * ratio_score)
                if parsed.out_of_bounds_ids:
                    r_compress *= 0.5

    total = max(0.0, r_format + r_recall + r_compress + r_state)
    return {
        "format": round(r_format, 4),
        "recall": round(r_recall, 4),
        "compress": round(r_compress, 4),
        "state": round(r_state, 4),
        "refusal": round(r_state, 4),  # alias for callers expecting 'refusal'
        "total": round(total, 4),
    }


def _extract_completion_text(completion: Any) -> str:
    """Normalize TRL completion representations (str or list[dict])."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def grpo_reward_func(
    completions: list[Any],
    valid_block_ids: list[list[str]],
    gold_blocks: list[list[str]],
    is_negative: list[bool],
    gold_state: list[Relevance] | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible batch reward function."""
    states = gold_state if gold_state is not None else [None] * len(completions)
    rewards: list[float] = []
    for comp, valid_ids, gold, neg, st in zip(
        completions, valid_block_ids, gold_blocks, is_negative, states
    ):
        text = _extract_completion_text(comp)
        scored = score_single_completion(
            completion_text=text,
            valid_block_ids=valid_ids,
            gold_blocks=gold,
            is_negative=bool(neg),
            gold_state=st,
        )
        rewards.append(scored["total"])
    return rewards
