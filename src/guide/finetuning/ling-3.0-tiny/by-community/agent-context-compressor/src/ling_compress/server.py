"""Lightweight FastAPI Sidecar server exposing Ling-Compress over HTTP."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

from ling_compress.chunkers import Modality
from ling_compress.middleware import ContextCompressor


class CompressRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Current Agent task or sub-goal.")
    raw_tool_output: str = Field(..., description="Verbose tool output to compress.")
    modality: Modality | Literal["auto"] = "auto"
    force: bool = False


class CompressResponse(BaseModel):
    compressed_text: str
    bypassed: bool
    fallback_to_raw: bool
    modality: Modality
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    latency_ms: float
    kept_blocks: list[str] = Field(default_factory=list)
    relevance: str | None = None


def create_app():
    """Create the FastAPI sidecar app (requires optional `server` dependencies)."""
    from fastapi import FastAPI

    app = FastAPI(title="Ling-Compress Sidecar", version="0.1.0")

    compressor = ContextCompressor(
        base_url=os.getenv("LING_BACKEND_URL", "http://127.0.0.1:8080/v1"),
        model=os.getenv("LING_MODEL_NAME", "Ling-3.0-tiny"),
        api_key=os.getenv("LING_API_KEY", "local-no-key-needed"),
        min_tokens_to_compress=int(os.getenv("LING_MIN_TOKENS", "2048")),
        enable_thinking=os.getenv("LING_ENABLE_THINKING", "false").lower() == "true",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": compressor.model}

    @app.post("/v1/compress", response_model=CompressResponse)
    def compress_endpoint(req: CompressRequest) -> CompressResponse:
        res = compressor.compress(
            query=req.query,
            raw_tool_output=req.raw_tool_output,
            modality=req.modality,
            force=req.force,
        )
        return CompressResponse(
            compressed_text=res.compressed_text,
            bypassed=res.bypassed,
            fallback_to_raw=res.fallback_to_raw,
            modality=res.modality,
            original_tokens=res.original_tokens,
            compressed_tokens=res.compressed_tokens,
            compression_ratio=res.compression_ratio,
            latency_ms=res.latency_ms,
            kept_blocks=res.parsed.kept_blocks if res.parsed else [],
            relevance=res.parsed.relevance if res.parsed else None,
        )

    return app


def main() -> None:
    import uvicorn

    host = os.getenv("SIDECAR_HOST", "127.0.0.1")
    port = int(os.getenv("SIDECAR_PORT", "8090"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
