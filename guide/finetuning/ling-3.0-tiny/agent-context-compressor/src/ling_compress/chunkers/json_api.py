"""Byte-exact JSONPath-indexed chunker for large structured JSON API responses.

Uses `json.JSONDecoder().raw_decode()` to walk exact character spans directly in `raw_text`
without re-serializing, guaranteeing `raw_text[b.char_start:b.char_end] == b.text` on every
block (preserving decimal precision like `1289.50`, scientific notation `1e5`, raw Unicode
escapes like `\\u4e2d\\u6587`, large integers, and duplicate keys).
"""

from __future__ import annotations

import json

from ling_compress.chunkers.base import Block, assign_block_ids
from ling_compress.chunkers.code_log import chunk_code_log

_DECODER = json.JSONDecoder()


def _skip_ws(text: str, idx: int) -> int:
    n = len(text)
    while idx < n and text[idx] in " \t\r\n":
        idx += 1
    return idx


def _scan_value_end(text: str, start: int) -> int:
    """Advance past one complete JSON value starting at `start` and return its exact end offset."""
    _, end = _DECODER.raw_decode(text, start)
    return end


def _iter_object_members(text: str, obj_start: int, obj_end: int) -> list[tuple[str, int, int, int, int]]:
    """Return list of `(key_name, member_start, member_end, val_start, val_end)` inside a JSON object."""
    members: list[tuple[str, int, int, int, int]] = []
    idx = _skip_ws(text, obj_start + 1)
    if idx < obj_end and text[idx] == "}":
        return members

    while idx < obj_end:
        key_start = _skip_ws(text, idx)
        if key_start >= obj_end or text[key_start] == "}":
            break
        key_val, after_key = _DECODER.raw_decode(text, key_start)
        if not isinstance(key_val, str):
            raise json.JSONDecodeError("Expected string key", text, key_start)
        colon = _skip_ws(text, after_key)
        if colon >= obj_end or text[colon] != ":":
            raise json.JSONDecodeError("Expected ':'", text, colon)
        val_start = _skip_ws(text, colon + 1)
        val_end = _scan_value_end(text, val_start)
        members.append((key_val, key_start, val_end, val_start, val_end))
        idx = _skip_ws(text, val_end)
        if idx < obj_end and text[idx] == ",":
            idx += 1
            continue
        break
    return members


def _iter_array_items(text: str, arr_start: int, arr_end: int) -> list[tuple[int, int, int]]:
    """Return list of `(index, item_start, item_end)` inside a JSON array."""
    items: list[tuple[int, int, int]] = []
    idx = _skip_ws(text, arr_start + 1)
    if idx < arr_end and text[idx] == "]":
        return items

    pos = 0
    while idx < arr_end:
        item_start = _skip_ws(text, idx)
        if item_start >= arr_end or text[item_start] == "]":
            break
        item_end = _scan_value_end(text, item_start)
        items.append((pos, item_start, item_end))
        pos += 1
        idx = _skip_ws(text, item_end)
        if idx < arr_end and text[idx] == ",":
            idx += 1
            continue
        break
    return items


def _walk_raw_json(
    raw_text: str,
    start: int,
    end: int,
    path: str,
    max_chars: int,
    out: list[tuple[str, str, int, int]],
) -> None:
    """Recursively slice oversized JSON containers using exact character offsets in `raw_text`."""
    if end - start <= max_chars:
        out.append((path, raw_text[start:end], start, end))
        return

    first = raw_text[start]
    if first == "{":
        members = _iter_object_members(raw_text, start, end)
        bucket_keys: list[str] = []
        bucket_start: int | None = None
        bucket_end: int = 0

        def flush_obj_bucket() -> None:
            nonlocal bucket_keys, bucket_start, bucket_end
            if bucket_start is not None:
                preview = ",".join(bucket_keys[:4])
                if len(bucket_keys) > 4:
                    preview += ",..."
                out.append((f"{path}{{{preview}}}", raw_text[bucket_start:bucket_end], bucket_start, bucket_end))
                bucket_keys = []
                bucket_start = None
                bucket_end = 0

        for key, m_start, m_end, v_start, v_end in members:
            child_path = f"{path}.{key}" if key.isidentifier() else f"{path}[{json.dumps(key)}]"
            if m_end - m_start > max_chars:
                flush_obj_bucket()
                _walk_raw_json(raw_text, v_start, v_end, child_path, max_chars, out)
            elif bucket_start is not None and (m_end - bucket_start > max_chars):
                flush_obj_bucket()
                bucket_keys = [key]
                bucket_start = m_start
                bucket_end = m_end
            else:
                if bucket_start is None:
                    bucket_start = m_start
                bucket_keys.append(key)
                bucket_end = m_end
        flush_obj_bucket()
        return

    if first == "[":
        items = _iter_array_items(raw_text, start, end)
        bucket_indices: list[int] = []
        bucket_start = None
        bucket_end = 0

        def flush_arr_bucket() -> None:
            nonlocal bucket_indices, bucket_start, bucket_end
            if bucket_start is not None and bucket_indices:
                s_i, e_i = bucket_indices[0], bucket_indices[-1]
                label = f"{path}[{s_i}]" if s_i == e_i else f"{path}[{s_i}:{e_i + 1}]"
                out.append((label, raw_text[bucket_start:bucket_end], bucket_start, bucket_end))
                bucket_indices = []
                bucket_start = None
                bucket_end = 0

        for idx, i_start, i_end in items:
            if i_end - i_start > max_chars:
                flush_arr_bucket()
                _walk_raw_json(raw_text, i_start, i_end, f"{path}[{idx}]", max_chars, out)
            elif bucket_start is not None and (i_end - bucket_start > max_chars):
                flush_arr_bucket()
                bucket_indices = [idx]
                bucket_start = i_start
                bucket_end = i_end
            else:
                if bucket_start is None:
                    bucket_start = i_start
                bucket_indices.append(idx)
                bucket_end = i_end
        flush_arr_bucket()
        return

    # Oversized scalar literal: split cleanly by raw character range
    for pos in range(start, end, max_chars):
        piece_end = min(pos + max_chars, end)
        part_idx = (pos - start) // max_chars
        out.append((f"{path}#part{part_idx}", raw_text[pos:piece_end], pos, piece_end))


def chunk_json_api(raw_text: str, max_chars: int = 900) -> list[Block]:
    """Chunk a JSON API payload losslessly by JSONPath with byte-exact raw offsets.

    Falls back to line chunking if JSON is malformed or truncated.
    """
    if not raw_text.strip():
        return []

    root_start = _skip_ws(raw_text, 0)
    try:
        root_end = _scan_value_end(raw_text, root_start)
        trailing = _skip_ws(raw_text, root_end)
        if trailing != len(raw_text):
            raise json.JSONDecodeError("Trailing non-whitespace after JSON root", raw_text, trailing)
    except json.JSONDecodeError:
        fallback = chunk_code_log(raw_text, max_lines=25, max_chars=max_chars)
        return [
            Block(
                block_id=b.block_id,
                label=f"raw_json:{b.label}",
                text=b.text,
                modality="json_api",
                char_start=b.char_start,
                char_end=b.char_end,
                approx_tokens=b.approx_tokens,
            )
            for b in fallback
        ]

    raw_blocks: list[tuple[str, str, int, int]] = []
    _walk_raw_json(raw_text, root_start, root_end, "$", max_chars=max_chars, out=raw_blocks)
    return assign_block_ids(raw_blocks, modality="json_api")
