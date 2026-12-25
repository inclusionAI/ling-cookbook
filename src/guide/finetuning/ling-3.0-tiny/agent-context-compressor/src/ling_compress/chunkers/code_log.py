"""Deterministic semantic chunker for code repositories, stack traces, and CI/test logs."""

from __future__ import annotations

import re

from ling_compress.chunkers.base import Block, assign_block_ids

_FILE_HEADER_RE = re.compile(
    r"^(?:===\s*FILE:\s*(?P<f1>.+?)\s*===|---\s*a/(?P<f2>.+?)$|diff --git a/(?P<f3>\S+)\s+b/\S+)"
)
_BOUNDARY_RE = re.compile(
    r"^(?:"
    r"(?:async\s+)?def\s+\w+|"
    r"class\s+\w+|"
    r"func\s+(?:\([^)]+\)\s*)?\w+|"
    r"Traceback \(most recent call last\):|"
    r"_{4,}\s+.+?\s+_{4,}|"
    r"={4,}\s*(?:FAILURES|ERRORS|short test summary).*?={4,}"
    r")"
)


def chunk_code_log(
    raw_text: str,
    max_lines: int = 25,
    max_chars: int = 1400,
    min_lines_before_split: int = 6,
) -> list[Block]:
    """Split code or CI/test logs along file, function, and traceback boundaries losslessly."""
    if not raw_text:
        return []

    lines = raw_text.splitlines(keepends=True)
    raw_blocks: list[tuple[str, str, int, int]] = []

    current_file: str | None = None
    buf_lines: list[str] = []
    buf_chars = 0
    buf_start_char = 0
    buf_start_line = 1  # 1-indexed within current file or stream
    file_line_cursor = 0
    char_cursor = 0

    def flush(end_char: int) -> None:
        nonlocal buf_lines, buf_chars
        if not buf_lines:
            return
        text = "".join(buf_lines)
        end_line = buf_start_line + len(buf_lines) - 1
        prefix = f"{current_file}:" if current_file else ""
        label = f"{prefix}L{buf_start_line}-L{end_line}"
        raw_blocks.append((label, text, buf_start_char, end_char))
        buf_lines = []
        buf_chars = 0

    for line in lines:
        stripped = line.rstrip("\r\n")
        file_match = _FILE_HEADER_RE.match(stripped)

        if file_match:
            flush(char_cursor)
            current_file = (
                file_match.group("f1") or file_match.group("f2") or file_match.group("f3")
            )
            file_line_cursor = 0
            buf_start_char = char_cursor
            buf_start_line = 1
            buf_lines.append(line)
            buf_chars += len(line)
            char_cursor += len(line)
            continue

        file_line_cursor += 1
        is_semantic_boundary = bool(_BOUNDARY_RE.match(stripped))

        should_split = bool(
            buf_lines
            and (
                len(buf_lines) >= max_lines
                or (buf_chars + len(line) > max_chars)
                or (is_semantic_boundary and len(buf_lines) >= min_lines_before_split)
            )
        )

        if should_split:
            flush(char_cursor)
            buf_start_char = char_cursor
            buf_start_line = file_line_cursor

        if not buf_lines:
            buf_start_char = char_cursor
            buf_start_line = file_line_cursor

        buf_lines.append(line)
        buf_chars += len(line)
        char_cursor += len(line)

    flush(char_cursor)
    return assign_block_ids(raw_blocks, modality="code_log")
