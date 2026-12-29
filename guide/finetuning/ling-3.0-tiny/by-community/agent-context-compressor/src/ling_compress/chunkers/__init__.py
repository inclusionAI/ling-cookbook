"""Unified dispatcher for modality-aware semantic document chunking."""

from __future__ import annotations

from typing import Literal

from ling_compress.chunkers.base import (
    Block,
    Modality,
    detect_modality,
    estimate_tokens,
)
from ling_compress.chunkers.code_log import chunk_code_log
from ling_compress.chunkers.json_api import chunk_json_api
from ling_compress.chunkers.web_doc import chunk_web_doc

__all__ = [
    "Block",
    "Modality",
    "chunk_code_log",
    "chunk_document",
    "chunk_json_api",
    "chunk_web_doc",
    "detect_modality",
    "estimate_tokens",
    "format_blocks_for_prompt",
]


def chunk_document(
    raw_text: str,
    modality: Modality | Literal["auto"] = "auto",
) -> list[Block]:
    """Chunk arbitrary Agent tool output into losslessly indexed semantic blocks."""
    resolved: Modality = detect_modality(raw_text) if modality == "auto" else modality
    if resolved == "code_log":
        return chunk_code_log(raw_text)
    if resolved == "json_api":
        return chunk_json_api(raw_text)
    return chunk_web_doc(raw_text)


def format_blocks_for_prompt(blocks: list[Block]) -> str:
    """Render indexed blocks into the exact canonical input representation seen during training."""
    parts: list[str] = []
    for block in blocks:
        body = block.text.rstrip("\n")
        parts.append(f"[{block.block_id} | {block.label}]\n{body}")
    return "\n\n".join(parts)
