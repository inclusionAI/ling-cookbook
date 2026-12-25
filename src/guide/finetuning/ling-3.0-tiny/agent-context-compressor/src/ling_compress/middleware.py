"""Drop-in Agent middleware wrapping any OpenAI-compatible Ling-3.0-tiny server."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from openai import OpenAI

from ling_compress.chunkers import (
    Modality,
    chunk_document,
    detect_modality,
    estimate_tokens,
)
from ling_compress.prompts import PromptMode, build_messages
from ling_compress.schema import (
    CompressorOutput,
    ParseResult,
    parse_compressor_output,
    reconstruct_context,
)


@dataclass
class CompressionResult:
    """End-to-end result returned to an Agent tool execution loop."""

    compressed_text: str
    bypassed: bool
    fallback_to_raw: bool
    modality: Modality
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    latency_ms: float
    raw_model_output: str | None = None
    parsed: CompressorOutput | None = None
    parse_diagnostics: ParseResult | None = None
    fallback_reason: str | None = None
    api_error: bool = False
    downstream_window_exceeded: bool = False


class ContextCompressor:
    """Sidecar client that compresses verbose Agent tool outputs before feeding the main LLM.

    Compatible with local llama.cpp (`http://127.0.0.1:8080/v1`),
    Ollama (`http://127.0.0.1:11434/v1`), and vLLM (`http://127.0.0.1:8000/v1`).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "Ling-3.0-tiny",
        api_key: str = "local-no-key-needed",
        min_tokens_to_compress: int = 2048,
        enable_thinking: bool = False,
        max_output_tokens: int = 384,
        temperature: float = 0.0,
        timeout: float = 30.0,
        mode: PromptMode = "pure_pointer",
        max_downstream_tokens: int | None = None,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.min_tokens_to_compress = min_tokens_to_compress
        self.enable_thinking = enable_thinking
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.mode: PromptMode = mode
        self.max_downstream_tokens = max_downstream_tokens

    def _make_fallback(
        self,
        raw_tool_output: str,
        resolved_modality: Modality,
        orig_tokens: int,
        elapsed_ms: float,
        reason: str,
        raw_reply: str | None = None,
        diagnostics: ParseResult | None = None,
        api_error: bool = False,
    ) -> CompressionResult:
        window_exceeded = (
            self.max_downstream_tokens is not None and orig_tokens > self.max_downstream_tokens
        )
        return CompressionResult(
            compressed_text=raw_tool_output,
            bypassed=False,
            fallback_to_raw=True,
            modality=resolved_modality,
            original_tokens=orig_tokens,
            compressed_tokens=orig_tokens,
            compression_ratio=1.0,
            latency_ms=round(elapsed_ms, 2),
            raw_model_output=raw_reply,
            parse_diagnostics=diagnostics,
            fallback_reason=reason,
            api_error=api_error,
            downstream_window_exceeded=window_exceeded,
        )

    def compress(
        self,
        query: str,
        raw_tool_output: str,
        modality: Modality | Literal["auto"] = "auto",
        force: bool = False,
    ) -> CompressionResult:
        """Compress a raw tool output into lossless source excerpts (pure-pointer by default)."""
        t0 = time.perf_counter()
        resolved_modality: Modality = (
            detect_modality(raw_tool_output) if modality == "auto" else modality
        )
        orig_tokens = estimate_tokens(raw_tool_output, modality=resolved_modality)

        if not force and orig_tokens < self.min_tokens_to_compress:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CompressionResult(
                compressed_text=raw_tool_output,
                bypassed=True,
                fallback_to_raw=False,
                modality=resolved_modality,
                original_tokens=orig_tokens,
                compressed_tokens=orig_tokens,
                compression_ratio=1.0,
                latency_ms=round(elapsed_ms, 2),
            )

        blocks = chunk_document(raw_tool_output, modality=resolved_modality)
        valid_ids = [b.block_id for b in blocks]
        messages = build_messages(
            query=query, blocks=blocks, modality=resolved_modality, mode=self.mode
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
            )
            raw_reply = (response.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001 — fail-open middleware must catch network/timeout errors
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return self._make_fallback(
                raw_tool_output=raw_tool_output,
                resolved_modality=resolved_modality,
                orig_tokens=orig_tokens,
                elapsed_ms=elapsed_ms,
                reason=f"api_error: {type(exc).__name__}: {exc}",
                api_error=True,
            )

        diagnostics = parse_compressor_output(raw_reply, valid_block_ids=valid_ids)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not diagnostics.is_schema_valid or diagnostics.output is None:
            reason = "invalid_json" if not diagnostics.is_valid_json else "invalid_schema"
            return self._make_fallback(
                raw_tool_output=raw_tool_output,
                resolved_modality=resolved_modality,
                orig_tokens=orig_tokens,
                elapsed_ms=elapsed_ms,
                reason=reason,
                raw_reply=raw_reply,
                diagnostics=diagnostics,
            )

        if diagnostics.all_blocks_oob:
            return self._make_fallback(
                raw_tool_output=raw_tool_output,
                resolved_modality=resolved_modality,
                orig_tokens=orig_tokens,
                elapsed_ms=elapsed_ms,
                reason="all_blocks_out_of_bounds",
                raw_reply=raw_reply,
                diagnostics=diagnostics,
            )

        reconstructed, stats = reconstruct_context(blocks, diagnostics.output, mode=self.mode)
        return CompressionResult(
            compressed_text=reconstructed,
            bypassed=False,
            fallback_to_raw=False,
            modality=resolved_modality,
            original_tokens=int(stats["original_tokens"]),
            compressed_tokens=int(stats["compressed_tokens"]),
            compression_ratio=float(stats["compression_ratio"]),
            latency_ms=round(elapsed_ms, 2),
            raw_model_output=raw_reply,
            parsed=diagnostics.output,
            parse_diagnostics=diagnostics,
        )
