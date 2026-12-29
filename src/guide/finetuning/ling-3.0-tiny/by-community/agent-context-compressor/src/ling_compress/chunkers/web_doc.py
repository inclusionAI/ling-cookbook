"""Deterministic semantic chunker for web scrapes, Markdown, and RAG document collections."""

from __future__ import annotations

import re

from ling_compress.chunkers.base import Block, assign_block_ids

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_DOC_MARKER_RE = re.compile(r"^(?:\[DOC\s+[^\]]+\]|===\s*DOC[:\s]+.+?===)\s*$", re.IGNORECASE)


def _split_long_paragraph(para: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph at sentence or newline boundaries without dropping chars."""
    if len(para) <= max_chars:
        return [para]

    pieces: list[str] = []
    start = 0
    n = len(para)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            search_lo = start + int(max_chars * 0.65)
            split_pos = -1
            for delim in ("\n", "。", ". ", "! ", "? ", "；", "; "):
                idx = para.rfind(delim, search_lo, end)
                if idx != -1:
                    split_pos = idx + len(delim)
                    break
            if split_pos != -1:
                end = split_pos
        pieces.append(para[start:end])
        start = end
    return pieces


def _is_heading_only_paragraph(p_text: str) -> tuple[bool, str | None]:
    """Return (is_heading_only, heading_title) for paragraphs with only a heading/doc-marker line."""
    non_empty = [ln.strip() for ln in p_text.splitlines() if ln.strip()]
    if not non_empty:
        return False, None
    first = non_empty[0]
    h_match = _HEADING_RE.match(first)
    d_match = _DOC_MARKER_RE.match(first)
    if not (h_match or d_match):
        return False, None
    title = (h_match.group(2) if h_match else first)[:64]
    return len(non_empty) == 1, title


def chunk_web_doc(
    raw_text: str,
    target_chars: int = 650,
    max_chars: int = 1200,
) -> list[Block]:
    """Split web/RAG text along headings and paragraphs losslessly, never orphaning headings.

    Guarantees:
    - `"".join(b.text for b in blocks) == raw_text`
    - `raw_text[b.char_start:b.char_end] == b.text` for every block
    - A standalone heading paragraph (e.g. `## Title\\n\\n`) is always bound to at least the
      first body paragraph (or first piece of an oversized body) so gold titles never split
      away from their answer-bearing text.
    """
    if not raw_text:
        return []

    para_spans: list[tuple[int, int, str]] = []
    cursor = 0
    for match in re.finditer(r"(?:\r?\n){2,}", raw_text):
        end = match.end()
        para_spans.append((cursor, end, raw_text[cursor:end]))
        cursor = end
    if cursor < len(raw_text):
        para_spans.append((cursor, len(raw_text), raw_text[cursor:]))

    raw_blocks: list[tuple[str, str, int, int]] = []
    current_section = "Intro"
    buf_text: list[str] = []
    buf_len = 0
    buf_start = 0
    buf_is_heading_only = False

    def flush(end_pos: int) -> None:
        nonlocal buf_text, buf_len, buf_is_heading_only
        if not buf_text:
            return
        raw_blocks.append((current_section, "".join(buf_text), buf_start, end_pos))
        buf_text = []
        buf_len = 0
        buf_is_heading_only = False

    for p_start, p_end, p_text in para_spans:
        is_h_only, heading_title = _is_heading_only_paragraph(p_text)
        starts_new_section = heading_title is not None

        if starts_new_section:
            # Do not flush if the existing buffer is itself only a heading (rare stacked headings)
            if buf_text and not buf_is_heading_only:
                flush(p_start)
            current_section = heading_title or current_section
            if not buf_text:
                buf_start = p_start
            buf_text.append(p_text)
            buf_len += len(p_text)
            buf_is_heading_only = is_h_only if len(buf_text) == 1 else False
            if buf_len > max_chars and not buf_is_heading_only:
                flush(p_end)
            continue

        # Body paragraph (normal or oversized)
        if len(p_text) > max_chars:
            if buf_is_heading_only and buf_text:
                # Attach the pending heading to the FIRST piece so heading is never orphaned
                pieces = _split_long_paragraph(p_text, max_chars=max(120, max_chars - buf_len))
                first = pieces[0]
                first_end = p_start + len(first)
                raw_blocks.append((current_section, "".join(buf_text) + first, buf_start, first_end))
                buf_text = []
                buf_len = 0
                buf_is_heading_only = False
                sub_start = first_end
                for piece in pieces[1:]:
                    sub_end = sub_start + len(piece)
                    raw_blocks.append((current_section, piece, sub_start, sub_end))
                    sub_start = sub_end
                buf_start = p_end
            else:
                flush(p_start)
                sub_start = p_start
                for piece in _split_long_paragraph(p_text, max_chars=max_chars):
                    sub_end = sub_start + len(piece)
                    raw_blocks.append((current_section, piece, sub_start, sub_end))
                    sub_start = sub_end
                buf_start = p_end
            continue

        # Never flush a heading-only buffer; bind this first body paragraph to it even if > target_chars
        if buf_text and not buf_is_heading_only and (buf_len + len(p_text) > target_chars):
            flush(p_start)
            buf_start = p_start

        if not buf_text:
            buf_start = p_start

        buf_text.append(p_text)
        buf_len += len(p_text)
        buf_is_heading_only = False

    flush(len(raw_text))
    return assign_block_ids(raw_blocks, modality="web_doc")
