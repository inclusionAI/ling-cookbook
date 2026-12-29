"""Shared types and lightweight helpers for semantic document chunking."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

Modality = Literal["code_log", "web_doc", "json_api"]

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CODE_SIGNAL_RE = re.compile(
    r"(Traceback \(most recent call last\):|"
    r"^\s*(def|class|async def|import|from|func|package|struct|interface)\s+|"
    r"^diff --git\s+|"
    r"^===\s*FILE:|"
    r"^\s*(FAILED|ERROR|AssertionError|TypeError|ValueError|Exception)\b|"
    r"^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Block:
    """An immutable, losslessly indexed slice of a raw tool output."""

    block_id: str
    label: str
    text: str
    modality: Modality
    char_start: int
    char_end: int
    approx_tokens: int


def estimate_tokens(text: str, modality: Modality | None = None) -> int:
    """Fast tokenizer-free token count estimate supporting English, code, CJK, and dense JSON.

    Empirical calibration against Ling-3.0-tiny vocabulary (`llama-tokenize`):
    - code_log / web_doc: ~1.5 tokens/CJK char, ~1 token per 3.8 ASCII chars
    - json_api: dense punctuation/quotes/hex tokenize ~1.5x denser (~1 token per 2.45 ASCII chars)
    """
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    non_cjk_count = len(text) - cjk_count
    ascii_chars_per_token = 2.45 if modality == "json_api" else 3.8
    est = round(cjk_count * 1.5 + non_cjk_count / ascii_chars_per_token)
    return max(1, est)


def count_tokens(
    text: str,
    tokenizer: Any | None = None,
    modality: Modality | None = None,
) -> int:
    """Count exact tokens via a real tokenizer when provided, else modality-aware estimate."""
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return estimate_tokens(text, modality=modality)


def detect_modality(raw_text: str) -> Modality:
    """Heuristically detect whether raw tool output is json_api, code_log, or web_doc."""
    stripped = raw_text.strip()
    if not stripped:
        return "web_doc"

    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                return "json_api"
        except json.JSONDecodeError:
            pass

    code_hits = len(_CODE_SIGNAL_RE.findall(stripped[:16000]))
    if code_hits >= 2:
        return "code_log"

    return "web_doc"


def assign_block_ids(raw_blocks: list[tuple[str, str, int, int]], modality: Modality) -> list[Block]:
    """Attach sequential zero-padded IDs (B001, B002, ...) to raw slices."""
    width = max(3, len(str(len(raw_blocks))))
    blocks: list[Block] = []
    for idx, (label, text, start, end) in enumerate(raw_blocks, start=1):
        bid = f"B{idx:0{width}d}"
        blocks.append(
            Block(
                block_id=bid,
                label=label,
                text=text,
                modality=modality,
                char_start=start,
                char_end=end,
                approx_tokens=estimate_tokens(text, modality=modality),
            )
        )
    return blocks
