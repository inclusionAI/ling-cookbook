"""Strict JSON output contract, validator, and lossless context reconstructor."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ling_compress.chunkers.base import Block, Modality, estimate_tokens

Relevance = Literal["high", "partial", "none"]
ReconstructMode = Literal["pure_pointer", "hybrid"]

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class CompressorOutput(BaseModel):
    """Strict output schema emitted by the Ling-3.0-tiny pointer compressor."""

    model_config = ConfigDict(extra="forbid")

    modality: Modality
    kept_blocks: list[str] = Field(default_factory=list)
    relevance: Relevance
    key_facts: list[str] = Field(default_factory=list, max_length=5)
    missing_info: str | None = None

    @model_validator(mode="after")
    def validate_semantics(self) -> CompressorOutput:
        seen: set[str] = set()
        deduped: list[str] = []
        for bid in self.kept_blocks:
            cleaned = bid.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        self.kept_blocks = deduped

        if self.relevance == "none" and self.kept_blocks:
            raise ValueError("kept_blocks must be empty when relevance is 'none'")
        if self.relevance in ("high", "partial") and not self.kept_blocks:
            raise ValueError("kept_blocks must be non-empty when relevance is 'high' or 'partial'")
        return self


@dataclass
class ParseResult:
    """Detailed parsing and contract-compliance diagnostics for evaluation & GRPO rewards."""

    is_valid_json: bool
    is_schema_valid: bool
    strict_json_only: bool
    output: CompressorOutput | None = None
    valid_kept_blocks: list[str] = field(default_factory=list)
    out_of_bounds_ids: list[str] = field(default_factory=list)
    all_blocks_oob: bool = False
    error: str | None = None

    @property
    def is_fully_compliant(self) -> bool:
        return (
            self.is_valid_json
            and self.is_schema_valid
            and self.strict_json_only
            and not self.out_of_bounds_ids
            and not self.all_blocks_oob
        )


def _extract_json_candidate(raw_text: str) -> tuple[str, bool]:
    """Return (json_string, strict_json_only)."""
    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped, True

    fence = _FENCE_RE.search(stripped)
    if fence:
        return fence.group(1).strip(), False

    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last != -1 and last > first:
        return stripped[first : last + 1], False

    return stripped, False


def parse_compressor_output(
    raw_text: str,
    valid_block_ids: set[str] | list[str],
) -> ParseResult:
    """Parse and strictly validate model output against schema and valid block IDs."""
    valid_set = set(valid_block_ids)
    candidate, strict_only = _extract_json_candidate(raw_text)

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return ParseResult(
            is_valid_json=False,
            is_schema_valid=False,
            strict_json_only=False,
            error=f"JSON decode error: {exc}",
        )

    try:
        parsed = CompressorOutput.model_validate(payload)
    except ValidationError as exc:
        return ParseResult(
            is_valid_json=True,
            is_schema_valid=False,
            strict_json_only=strict_only,
            error=str(exc),
        )

    valid_kept = [bid for bid in parsed.kept_blocks if bid in valid_set]
    oob = [bid for bid in parsed.kept_blocks if bid not in valid_set]
    all_oob = parsed.relevance != "none" and not valid_kept

    err_msg: str | None = None
    if all_oob:
        err_msg = f"All kept_blocks are out of bounds: {oob}"
    elif oob:
        err_msg = f"Out-of-bounds block IDs: {oob}"

    return ParseResult(
        is_valid_json=True,
        is_schema_valid=True,
        strict_json_only=strict_only,
        output=parsed,
        valid_kept_blocks=valid_kept,
        out_of_bounds_ids=oob,
        all_blocks_oob=all_oob,
        error=err_msg,
    )


def reconstruct_context(
    blocks: list[Block],
    output: CompressorOutput,
    include_key_facts: bool | None = None,
    mode: ReconstructMode = "pure_pointer",
) -> tuple[str, dict[str, float]]:
    """Losslessly reconstruct compressed context from untouched original blocks.

    In `pure_pointer` mode (default when `include_key_facts` is not explicitly True),
    model-generated `key_facts` and `missing_info` prose are NEVER passed through to the
    downstream LLM, and original block bytes (including trailing whitespace) are preserved.
    Raises `ValueError` if a non-`none` output selects zero valid blocks.
    """
    modality = blocks[0].modality if blocks else output.modality
    orig_tokens = sum(b.approx_tokens for b in blocks)
    # Backward compatibility: explicit `include_key_facts=True` opts into hybrid header display
    show_facts = (mode == "hybrid") if include_key_facts is None else bool(include_key_facts)

    if output.relevance == "none":
        if show_facts and output.missing_info:
            refusal_text = (
                "[COMPRESSED_CONTEXT | relevance=none]\n"
                f"未找到有效证据：{output.missing_info}\n"
                "请勿基于缺失信息猜测，建议更换查询条件或调用其他工具。"
            )
        else:
            refusal_text = (
                f"[COMPRESSED_CONTEXT | modality={modality} | relevance=none]\n"
                "未找到与当前任务相关的有效证据。请勿猜测，建议更换查询条件或调用其他工具。"
            )
        comp_tokens = estimate_tokens(refusal_text, modality=modality)
        ratio = round(orig_tokens / max(1, comp_tokens), 2)
        return refusal_text, {
            "original_tokens": float(orig_tokens),
            "compressed_tokens": float(comp_tokens),
            "compression_ratio": ratio,
            "kept_block_count": 0.0,
            "total_block_count": float(len(blocks)),
            "exact_verbatim_match": 1.0,
        }

    keep_set = set(output.kept_blocks)
    selected = [b for b in blocks if b.block_id in keep_set]
    if not selected:
        raise ValueError(
            f"No valid blocks selected for relevance='{output.relevance}' "
            f"(requested={output.kept_blocks})"
        )

    sections: list[str] = []
    if show_facts:
        if output.key_facts:
            facts_lines = "\n".join(f"- {fact}" for fact in output.key_facts)
            sections.append(
                f"### Key Evidence Index ({output.modality} | relevance={output.relevance})\n{facts_lines}"
            )
        if output.missing_info:
            sections.append(f"### Missing Info\n{output.missing_info}")
        # Preserve original block text byte-for-byte (no .rstrip())
        evidence_chunks = [f"[{b.block_id} | {b.label}]\n{b.text}" for b in selected]
        sections.append("### Lossless Source Excerpts\n" + "\n\n".join(evidence_chunks))
    else:
        sections.append(
            f"[COMPRESSED_CONTEXT | modality={output.modality} | relevance={output.relevance} | "
            f"kept={','.join(b.block_id for b in selected)}]"
        )
        # Pure pointer: ONLY verbatim original slices (zero model prose, zero whitespace stripping)
        evidence_chunks = [f"[{b.block_id} | {b.label}]\n{b.text}" for b in selected]
        sections.append("\n\n".join(evidence_chunks))

    reconstructed = "\n\n".join(sections)
    verbatim_ok = float(all(b.text in reconstructed for b in selected))
    comp_tokens = estimate_tokens(reconstructed, modality=modality)
    ratio = round(orig_tokens / max(1, comp_tokens), 2)

    return reconstructed, {
        "original_tokens": float(orig_tokens),
        "compressed_tokens": float(comp_tokens),
        "compression_ratio": ratio,
        "kept_block_count": float(len(selected)),
        "total_block_count": float(len(blocks)),
        "exact_verbatim_match": verbatim_ok,
    }
