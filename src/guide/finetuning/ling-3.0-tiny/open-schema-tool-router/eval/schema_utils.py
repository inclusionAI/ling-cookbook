#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
schema_utils.py - Unified OpenAI JSON-Schema Adapter & Native Ling-3.0 Tool-Call Parser.

Bridges BFCL v3 tool definitions and xLAM-60k flat definitions into a single canonical
OpenAI function-calling schema, and implements 1:1 parsing/formatting for Ling-3.0-tiny's
native chat_template.jinja tool-call XML protocol:

    <tool_call>{function-name}
    <arg_key>{arg-key-1}</arg_key>
    <arg_value>{arg-value-1}</arg_value>
    ...
    </tool_call>
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


# Canonical JSON-Schema type mapping across BFCL (Python/Java/JS-flavored) & xLAM types
_TYPE_MAP = {
    "dict": "object",
    "map": "object",
    "object": "object",
    "hashmap": "object",
    "list": "array",
    "tuple": "array",
    "array": "array",
    "arraylist": "array",
    "set": "array",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "str": "string",
    "string": "string",
    "char": "string",
    "bool": "boolean",
    "boolean": "boolean",
    "any": "any",
}

VALID_JSON_SCHEMA_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def _extract_inline_generic(raw_s: str) -> Optional[str]:
    """Extract inner type from e.g. 'List[int]', 'list[List[float]]', 'tuple[str, ...]'."""
    m = re.search(r"\[(.+)\]", raw_s)
    if not m:
        return None
    inner = m.group(1).strip()
    if "," in inner:
        # e.g., tuple[int, ...] -> int; dict[str, int] -> skip for array
        first = inner.split(",", 1)[0].strip()
        return first if first else None
    return inner


def normalize_type_name(raw_type: Any) -> Tuple[str, bool, Optional[str]]:
    """Return (canonical_json_schema_type, is_optional_hint, inline_item_type_str)."""
    if not raw_type:
        return "string", False, None
    s = str(raw_type).strip()
    is_opt = False
    # Strip trailing `, optional` and `, default=...` in any order
    while True:
        prev = s
        if re.search(r",\s*optional\s*$", s, flags=re.I):
            is_opt = True
            s = re.sub(r",\s*optional\s*$", "", s, flags=re.I).strip()
        if re.search(r",\s*default\s*=.*$", s, flags=re.I):
            is_opt = True
            s = re.sub(r",\s*default\s*=.*$", "", s, flags=re.I).strip()
        if s == prev:
            break
    low = s.lower()
    if low.startswith("typing."):
        low = low[len("typing.") :]
    if low.startswith("optional[") and low.endswith("]"):
        is_opt = True
        low = low[9:-1].strip()
        if low.startswith("typing."):
            low = low[len("typing.") :]
    base = re.split(r"[\[\(]", low, maxsplit=1)[0].strip()
    canon = _TYPE_MAP.get(base, base or "string")
    inline_item = _extract_inline_generic(low) if canon == "array" else None
    return canon, is_opt, inline_item


def _coerce_default_to_type(val: Any, canon_type: str) -> Tuple[bool, Any]:
    """Return (is_valid, coerced_val) matching canon_type, dropping corrupted xLAM defaults."""
    if val is None or val == "":
        return False, None
    if canon_type == "boolean":
        if isinstance(val, bool):
            return True, val
        if isinstance(val, str) and val.strip().lower() in ("true", "false"):
            return True, val.strip().lower() == "true"
        return False, None
    if canon_type == "integer":
        if isinstance(val, bool):
            return False, None
        if isinstance(val, int):
            return True, val
        if isinstance(val, float) and val.is_integer():
            return True, int(val)
        if isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
            return True, int(val.strip())
        return False, None
    if canon_type == "number":
        if isinstance(val, bool):
            return False, None
        if isinstance(val, (int, float)):
            return True, val
        if isinstance(val, str):
            try:
                f = float(val.strip())
                return True, f
            except ValueError:
                return False, None
        return False, None
    if canon_type == "string":
        if isinstance(val, str):
            return True, val
        return False, None
    if canon_type == "array":
        if isinstance(val, list):
            return True, val
        if isinstance(val, str) and val.strip().startswith("["):
            try:
                parsed = json.loads(val.strip())
                if isinstance(parsed, list):
                    return True, parsed
            except Exception:
                pass
        return False, None
    if canon_type == "object":
        if isinstance(val, dict):
            return True, val
        return False, None
    return False, None


def _normalize_property(prop: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Normalize a single parameter schema entry into canonical JSON-Schema."""
    if not isinstance(prop, dict):
        return {"type": "string", "description": ""}, False

    raw_type = prop.get("type", "string")
    canon_type, is_opt, inline_item = normalize_type_name(raw_type)
    if prop.get("optional") is True:
        is_opt = True

    out: Dict[str, Any] = {"type": canon_type}
    if "description" in prop and prop["description"] is not None:
        out["description"] = str(prop["description"])
    if "enum" in prop and isinstance(prop["enum"], list):
        out["enum"] = prop["enum"]
    if "default" in prop and prop["default"] not in (None, ""):
        ok_def, coerced_def = _coerce_default_to_type(prop["default"], canon_type)
        if ok_def:
            out["default"] = coerced_def

    # Recursively normalize array items & nested object properties
    if canon_type == "array":
        if isinstance(prop.get("items"), dict):
            item_norm, _ = _normalize_property(prop["items"])
            out["items"] = item_norm
        elif inline_item:
            item_canon, _, sub_inline = normalize_type_name(inline_item)
            if item_canon in VALID_JSON_SCHEMA_TYPES:
                item_obj: Dict[str, Any] = {"type": item_canon}
                if item_canon == "array" and sub_inline:
                    sub_c, _, _ = normalize_type_name(sub_inline)
                    if sub_c in VALID_JSON_SCHEMA_TYPES:
                        item_obj["items"] = {"type": sub_c}
                out["items"] = item_obj
    elif canon_type == "object" and isinstance(prop.get("properties"), dict):
        nested_props = {}
        nested_req = []
        explicit_req = set(prop.get("required", [])) if isinstance(prop.get("required"), list) else None
        for k, v in prop["properties"].items():
            np, n_opt = _normalize_property(v)
            nested_props[k] = np
            if explicit_req is not None:
                if k in explicit_req:
                    nested_req.append(k)
            elif not n_opt and "default" not in np:
                nested_req.append(k)
        out["properties"] = nested_props
        if nested_req:
            out["required"] = nested_req

    return out, is_opt


def normalize_tool_to_openai(tool: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a BFCL tool dict, xLAM flat tool dict, or OpenAI tool dict into
    canonical OpenAI tool schema:
      {
        "type": "function",
        "function": {
          "name": "...",
          "description": "...",
          "parameters": {"type": "object", "properties": {...}, "required": [...]}
        }
      }
    """
    fn = tool.get("function", tool) if isinstance(tool, dict) else {}
    name = str(fn.get("name", "")).strip()
    description = str(fn.get("description", "") or "").strip()
    raw_params = fn.get("parameters") or {}

    properties: Dict[str, Any] = {}
    required: List[str] = []

    if isinstance(raw_params, dict) and isinstance(raw_params.get("properties"), dict):
        # Standard JSON-Schema / BFCL style
        explicit_req = raw_params.get("required")
        explicit_req_set = set(explicit_req) if isinstance(explicit_req, list) else None
        for pname, pdef in raw_params["properties"].items():
            norm_p, is_opt = _normalize_property(pdef)
            properties[pname] = norm_p
            if explicit_req_set is not None:
                if pname in explicit_req_set:
                    required.append(pname)
            elif not is_opt and "default" not in norm_p:
                required.append(pname)
    elif isinstance(raw_params, dict):
        # xLAM flat style: {param_name: {description, type, default}}
        for pname, pdef in raw_params.items():
            if not isinstance(pdef, dict):
                continue
            norm_p, is_opt = _normalize_property(pdef)
            properties[pname] = norm_p
            has_default = ("default" in pdef and pdef["default"] not in (None, ""))
            if not is_opt and not has_default:
                required.append(pname)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _coerce_arg_value(raw_val: str, expected_type: Optional[str] = None) -> Any:
    """
    Parse an <arg_value> text body back into a typed Python value.
    Per Ling-3.0 chat_template.jinja:
      - strings are rendered verbatim without outer quotes
      - non-strings (int, float, bool, list, dict) are rendered with `tojson`
    """
    s = raw_val.strip()

    # If schema explicitly expects string, keep raw text (unquoting only if JSON-quoted string)
    if expected_type == "string":
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
            try:
                parsed = json.loads(s)
                if isinstance(parsed, str):
                    return parsed
            except Exception:
                pass
        return s

    # Try JSON decoding first for structured/numeric/boolean values
    try:
        val = json.loads(s)
        return val
    except Exception:
        pass

    # Fallback: Python-style True/False/None or single-quoted lists/dicts occasionally emitted
    if s == "True":
        return True
    if s == "False":
        return False
    if s == "None":
        return None
    return s


def strip_thinking_prefix(raw_text: str, enable_thinking: bool = False) -> Tuple[str, bool, int]:
    """
    Split optional <think>...</think> prefix from model generation.
    Returns (post_think_text, is_thought_truncated, think_char_len).
    """
    text = (raw_text or "").strip()
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        think_body = pre.replace("<think>", "").strip()
        return post.strip(), False, len(think_body)
    if "<think>" in text or enable_thinking:
        # In enable_thinking=True mode, generation prompt already opens `<think>`,
        # so missing `</think>` means the model hit max_new_tokens mid-thought.
        if enable_thinking and "</think>" not in text:
            return "", True, len(text)
        if "<think>" in text:
            return "", True, len(text)
    return text, False, 0


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ARG_PAIR_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def parse_ling3_tool_calls(
    raw_text: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """
    Parse Ling-3.0-tiny native <tool_call>...</tool_call> XML blocks.

    Returns dict:
      {
        "post_think_text": str,
        "is_thought_truncated": bool,
        "think_chars": int,
        "has_tool_call_tag": bool,
        "format_valid": bool,      # True if 0 calls (clean text) or all <tool_call> blocks parsed cleanly
        "calls": [{"name": str, "arguments": dict}, ...],
        "parse_error": Optional[str],
      }
    """
    post_text, is_truncated, think_chars = strip_thinking_prefix(raw_text, enable_thinking)
    if is_truncated:
        return {
            "post_think_text": "",
            "is_thought_truncated": True,
            "think_chars": think_chars,
            "has_tool_call_tag": "<tool_call>" in raw_text,
            "format_valid": False,
            "calls": [],
            "parse_error": "THINK_TRUNCATED",
        }

    has_open = "<tool_call>" in post_text
    has_close = "</tool_call>" in post_text
    if not has_open and not has_close:
        return {
            "post_think_text": post_text,
            "is_thought_truncated": False,
            "think_chars": think_chars,
            "has_tool_call_tag": False,
            "format_valid": True,
            "calls": [],
            "parse_error": None,
        }

    # Build lookup for parameter expected types from canonical OpenAI tool schemas
    param_types_by_tool: Dict[str, Dict[str, str]] = {}
    for t in (tools or []):
        fn = t.get("function", t)
        tname = str(fn.get("name", "")).strip()
        props = (fn.get("parameters") or {}).get("properties") or {}
        param_types_by_tool[tname] = {
            k: str(v.get("type", "")) for k, v in props.items() if isinstance(v, dict)
        }

    blocks = _TOOL_CALL_BLOCK_RE.findall(post_text)
    # Check balanced tags
    if not blocks or post_text.count("<tool_call>") != post_text.count("</tool_call>"):
        return {
            "post_think_text": post_text,
            "is_thought_truncated": False,
            "think_chars": think_chars,
            "has_tool_call_tag": True,
            "format_valid": False,
            "calls": [],
            "parse_error": "UNBALANCED_TOOL_CALL_TAGS",
        }

    calls: List[Dict[str, Any]] = []
    for blk in blocks:
        blk_s = blk.strip()
        if not blk_s:
            return {
                "post_think_text": post_text,
                "is_thought_truncated": False,
                "think_chars": think_chars,
                "has_tool_call_tag": True,
                "format_valid": False,
                "calls": [],
                "parse_error": "EMPTY_TOOL_CALL_BLOCK",
            }

        # Fallback detection if model accidentally emitted JSON inside <tool_call>
        if blk_s.startswith("{") or blk_s.startswith("["):
            try:
                obj = json.loads(blk_s)
                items = obj if isinstance(obj, list) else [obj]
                for it in items:
                    if isinstance(it, dict) and isinstance(it.get("name"), str):
                        args = it.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        if isinstance(args, dict):
                            calls.append({"name": it["name"].strip(), "arguments": args})
                            continue
                    raise ValueError("Invalid JSON tool call item")
                continue
            except Exception:
                return {
                    "post_think_text": post_text,
                    "is_thought_truncated": False,
                    "think_chars": think_chars,
                    "has_tool_call_tag": True,
                    "format_valid": False,
                    "calls": [],
                    "parse_error": "MALFORMED_JSON_IN_TOOL_CALL",
                }

        # Standard Ling-3.0 native XML format:
        #   {function_name}\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>...
        first_arg_pos = blk_s.find("<arg_key>")
        if first_arg_pos == -1:
            # Zero-argument function call
            if "<arg_value>" in blk_s or "</arg_key>" in blk_s or "</arg_value>" in blk_s:
                return {
                    "post_think_text": post_text,
                    "is_thought_truncated": False,
                    "think_chars": think_chars,
                    "has_tool_call_tag": True,
                    "format_valid": False,
                    "calls": [],
                    "parse_error": "MALFORMED_ARG_TAGS",
                }
            fn_name = blk_s.strip()
            args_dict: Dict[str, Any] = {}
        else:
            fn_name = blk_s[:first_arg_pos].strip()
            args_part = blk_s[first_arg_pos:]
            pairs = _ARG_PAIR_RE.findall(args_part)
            if not pairs or args_part.count("<arg_key>") != len(pairs) or args_part.count("<arg_value>") != len(pairs):
                return {
                    "post_think_text": post_text,
                    "is_thought_truncated": False,
                    "think_chars": think_chars,
                    "has_tool_call_tag": True,
                    "format_valid": False,
                    "calls": [],
                    "parse_error": "UNBALANCED_ARG_TAGS",
                }
            ptypes = param_types_by_tool.get(fn_name, {})
            args_dict = {}
            for raw_k, raw_v in pairs:
                k = raw_k.strip()
                if not k:
                    return {
                        "post_think_text": post_text,
                        "is_thought_truncated": False,
                        "think_chars": think_chars,
                        "has_tool_call_tag": True,
                        "format_valid": False,
                        "calls": [],
                        "parse_error": "EMPTY_ARG_KEY",
                    }
                args_dict[k] = _coerce_arg_value(raw_v, expected_type=ptypes.get(k))

        if not fn_name:
            return {
                "post_think_text": post_text,
                "is_thought_truncated": False,
                "think_chars": think_chars,
                "has_tool_call_tag": True,
                "format_valid": False,
                "calls": [],
                "parse_error": "EMPTY_FUNCTION_NAME",
            }
        calls.append({"name": fn_name, "arguments": args_dict})

    return {
        "post_think_text": post_text,
        "is_thought_truncated": False,
        "think_chars": think_chars,
        "has_tool_call_tag": True,
        "format_valid": True,
        "calls": calls,
        "parse_error": None,
    }


def format_ling3_tool_calls(calls: List[Dict[str, Any]]) -> str:
    """Format canonical tool calls into Ling-3.0-tiny native XML format (1:1 with chat_template.jinja)."""
    blocks = []
    for c in calls:
        name = str(c["name"]).strip()
        args = c.get("arguments") or {}
        lines = [f"<tool_call>{name}"]
        for k, v in args.items():
            val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            lines.append(f"<arg_key>{k}</arg_key>\n<arg_value>{val_str}</arg_value>")
        lines.append("</tool_call>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
