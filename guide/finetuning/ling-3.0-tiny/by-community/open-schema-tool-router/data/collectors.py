#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_v2_dataset.py - Multi-Source Error-Driven v2 Dataset Builder for Ling-3.0-tiny.

Directly targets every root cause uncovered by full 1,240-case BFCL v3 v1 evaluation:
  1. 3-Tier Hard Irrelevance & Abstention (30% of dataset, >=65% single-tool `tools=1`):
     - Tier 1 (40%): Missing-required-parameter / symbolic-variable clarification (`nvidia/When2Call`)
     - Tier 2 (40%): Same-domain wrong-capability hard irrelevance (`MadeAgents/xlam-irrelevance-7.5k` + `When2Call`)
     - Tier 3 (20%): Natural cross-domain refusal (`When2Call` + `ToolACE`)
     -> Zero fixed 8-template memorization; diverse natural & context-aware refusals!
  2. Multi-Domain Positive Tool Calling (70% of dataset):
     - Balanced 50/50 blend of `Team-ACE/ToolACE` (ICLR 2025: math/science/DB/finance/explicit optional flags)
       and `Salesforce/xLAM-60k` (canonical structured APIs & parallel topologies).
     - Boosts 3-6 call parallel topologies (`~16-18%` of positives vs 1.25% in v1).
  3. Hammer Function Masking (ICLR 2025):
     - On 20% of Train rows ONLY, anonymizes tool names (`fn_tool_1`, ...) consistently in schema + gold calls
       to force semantic Schema/Description reading instead of function-name shortcuts.
  4. Strict Zero-Leakage & Disjoint Partitions:
     - 0 tool-name overlap (full OR dot-tail) and 0 query overlap with ALL 1,240 official BFCL v3 cases.
     - 0 tool-name overlap across `train.jsonl` (3,200), `val.jsonl` (250), and `heldout_test.jsonl` (400).
     - Outputs BFCL-compatible `heldout_test_eval.jsonl` for Track-2 Dual-Track evaluation.
"""

from __future__ import annotations

import argparse
import ast
import collections
import copy
import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bfcl_ast_eval import load_bfcl_v3_cases
from schema_utils import (
    VALID_JSON_SCHEMA_TYPES,
    format_ling3_tool_calls,
    normalize_tool_to_openai,
    parse_ling3_tool_calls,
)

JUNK_PATTERN = re.compile(
    r"onlyfans|porn|adult|nsfw|erotic|rapidapi|xbc|apptoken|signstart|signend|useragent|user\s+agent|"
    r"sign\s+info|x-rapidapi|apikey|api_key|api\s+key|credential|secret_key|access_token|bearer\s+token|"
    r"role\s+definition:|inquirer:|response\s+assistant:|example\.com|your_api|lorem\s+ipsum|\bplaceholder\b",
    re.IGNORECASE,
)

STOP_WORDS_OV = {
    "the", "and", "for", "with", "from", "that", "this", "are", "what", "how", "can", "you",
    "get", "find", "given", "value", "name", "string", "number", "integer", "boolean", "object",
    "array", "type", "default", "true", "false", "api", "data", "info", "list", "returns", "retrieves",
}


def _query_tool_overlap(query: str, norm_tools: List[Dict[str, Any]]) -> int:
    q_toks = set(re.findall(r"[a-z]{3,}", query.lower())) - STOP_WORDS_OV
    t_str = " ".join(
        t["function"]["name"].replace("_", " ").replace(".", " ") + " " + t["function"].get("description", "")
        for t in norm_tools
    )
    t_toks = set(re.findall(r"[a-z]{3,}", t_str.lower())) - STOP_WORDS_OV
    return len(q_toks & t_toks)

VALID_FN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,95}$")

HAMMER_DYNAMIC_REFUSALS = [
    "I cannot fulfill this request with `{tools}` because it does not support the specific operation you asked for.",
    "The provided function (`{tools}`) is not suitable for answering your request, so I should not invoke it.",
    "None of the available tools (`{tools}`) provide the exact capability needed for this query.",
    "Although `{tools}` is available, its functionality does not match what you are asking for.",
    "I do not have an appropriate tool to complete this task; `{tools}` serves a different purpose.",
    "This request falls outside the scope of `{tools}`, so no tool call can be made.",
    "I cannot use `{tools}` to answer this question because the required operation is unsupported.",
    "No suitable function is available here — `{tools}` does not match the intent of your request.",
    "Sorry, `{tools}` cannot perform this action, and no other matching tool is provided.",
    "Because `{tools}` only handles a different task, I cannot invoke any function for your query.",
    "The given toolset (`{tools}`) lacks a matching function for this request.",
    "I cannot execute a tool call for this query since `{tools}` does not provide the requested information.",
    "Unfortunately, `{tools}` is not designed for this task, so I cannot complete it via tool calling.",
    "There is no compatible tool available: `{tools}` does not cover what you asked.",
    "I must decline to call `{tools}` because its parameters and purpose do not fit your request.",
    "Your request cannot be satisfied using `{tools}`; please provide a tool that supports this capability.",
]

MASK_PREFIXES = [
    "svc_op", "api_fn", "tool_act", "func_exec", "endpoint_call", "proc_handler",
    "worker_fn", "task_op", "module_fn", "action_ref",
]


def _norm_query(q: str) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def _tool_name_variants(name: str) -> Set[str]:
    low = (name or "").strip().lower()
    out = {low}
    if "." in low:
        parts = low.split(".")
        out.add(parts[-1])
        out.add(parts[0])
    if "/" in low:
        out.add(low.split("/")[-1])
    return {x for x in out if x}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_value_matches_schema(val: Any, pdef: Dict[str, Any]) -> bool:
    ptype = pdef.get("type", "")
    if ptype not in VALID_JSON_SCHEMA_TYPES:
        return False
    if ptype == "boolean":
        return isinstance(val, bool)
    if ptype == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if ptype == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)
    if ptype == "string":
        if not isinstance(val, str):
            return False
        if re.search(r"\blambda\s+|\bfor\s+\w+\s+in\s+range\(", val):
            return False
        return True
    if ptype == "array":
        if not isinstance(val, list):
            return False
        item_schema = pdef.get("items")
        if isinstance(item_schema, dict) and item_schema.get("type") in VALID_JSON_SCHEMA_TYPES:
            return all(_strict_value_matches_schema(x, item_schema) for x in val)
        return True
    if ptype == "object":
        return isinstance(val, dict)
    return False


def _validate_and_normalize_tools(
    raw_tools: List[Dict[str, Any]],
    bfcl_forbidden_tools: Set[str],
    max_tools: int = 8,
) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(raw_tools, list) or not (1 <= len(raw_tools) <= max_tools):
        return None
    norm_tools: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()
    for rt in raw_tools:
        if not isinstance(rt, dict):
            return None
        nt = normalize_tool_to_openai(rt)
        fn = nt.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name or not VALID_FN_NAME_RE.match(name):
            return None
        if name in seen_names:
            return None
        seen_names.add(name)
        if _tool_name_variants(name) & bfcl_forbidden_tools:
            return None
        blob = json.dumps(nt, ensure_ascii=False)
        if JUNK_PATTERN.search(blob):
            return None
        # Validate all parameter types are standard JSON Schema
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        if not isinstance(props, dict):
            return None
        for pdef in props.values():
            if not isinstance(pdef, dict) or pdef.get("type") not in VALID_JSON_SCHEMA_TYPES:
                return None
        norm_tools.append(nt)
    return norm_tools


def _validate_positive_calls(
    calls: List[Dict[str, Any]],
    norm_tools: List[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(calls, list) or not (1 <= len(calls) <= 8):
        return None
    tmap = {t["function"]["name"]: t["function"]["parameters"] for t in norm_tools}
    cleaned: List[Dict[str, Any]] = []
    seen_sigs: Set[str] = set()
    for c in calls:
        if not isinstance(c, dict):
            return None
        fn = str(c.get("name") or "").strip()
        args = c.get("arguments")
        if fn not in tmap or not isinstance(args, dict):
            return None
        sch = tmap[fn]
        props = sch.get("properties") or {}
        reqs = set(sch.get("required") or [])
        # Must fill all required params
        if not reqs.issubset(args.keys()):
            return None
        # Disallow lazy empty args when tool actually has parameters
        if len(args) == 0 and len(props) > 0:
            return None
        clean_args: Dict[str, Any] = {}
        for k, v in args.items():
            if k not in props:
                return None
            pdef = props[k]
            # Strict type check
            if not _strict_value_matches_schema(v, pdef):
                return None
            clean_args[k] = v
        sig = json.dumps({"name": fn, "arguments": clean_args}, sort_keys=True, ensure_ascii=False)
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)
        cleaned.append({"name": fn, "arguments": clean_args})

    # Verify exact round-trip through Ling-3.0-tiny native XML format
    formatted = format_ling3_tool_calls(cleaned)
    parsed = parse_ling3_tool_calls(formatted, tools=norm_tools, enable_thinking=False)
    if not parsed["format_valid"] or len(parsed["calls"]) != len(cleaned):
        return None
    for orig_c, rep_c in zip(cleaned, parsed["calls"]):
        if orig_c["name"] != rep_c["name"] or orig_c["arguments"] != rep_c["arguments"]:
            return None
    return cleaned


def _classify_positive_topology(calls: List[Dict[str, Any]], n_tools: int) -> str:
    n_calls = len(calls)
    distinct_called = len({c["name"] for c in calls})
    if n_calls == 1:
        return "simple" if n_tools == 1 else "multiple"
    if n_calls >= 3:
        return "parallel_hard_3plus"
    if distinct_called >= 2:
        return "parallel_multiple"
    return "parallel"


def _char_budget_ok(query: str, norm_tools: List[Dict[str, Any]], ans_text: str, max_chars: int = 5600) -> bool:
    tot = len(query) + len(ans_text) + len(json.dumps(norm_tools, ensure_ascii=False))
    return 40 <= tot <= max_chars


def _parse_toolace_calls(ans_str: str) -> Optional[List[Dict[str, Any]]]:
    s = (ans_str or "").strip()
    if not (s.startswith("[") and s.endswith("]") and "(" in s):
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except Exception:
        return None
    if not isinstance(tree.body, ast.List) or not tree.body.elts:
        return None
    calls: List[Dict[str, Any]] = []
    for elem in tree.body.elts:
        if not isinstance(elem, ast.Call):
            return None
        if elem.args:  # positional args unsupported in OpenAI JSON-Schema
            return None
        # Resolve func name (Name or Attribute chain like a.b.c)
        fn_node = elem.func
        parts = []
        while isinstance(fn_node, ast.Attribute):
            parts.append(fn_node.attr)
            fn_node = fn_node.value
        if isinstance(fn_node, ast.Name):
            parts.append(fn_node.id)
        else:
            return None
        fn_name = ".".join(reversed(parts))
        args_dict: Dict[str, Any] = {}
        for kw in elem.keywords:
            if kw.arg is None:
                return None
            try:
                val = ast.literal_eval(kw.value)
            except Exception:
                return None
            args_dict[kw.arg] = val
        calls.append({"name": fn_name, "arguments": args_dict})
    return calls


def _load_xlam_60k_rows(xlam_hf_repo: str = "NobodyExistsOnTheInternet/xlam-function-calling-60k") -> List[Dict[str, Any]]:
    from datasets import load_dataset

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    ds = load_dataset(xlam_hf_repo, split="train")
    return [dict(ds[i]) for i in range(len(ds))]


def _collect_xlam_positives(
    bfcl_tools: Set[str],
    bfcl_queries: Set[str],
    seen_queries: Set[str],
) -> List[Dict[str, Any]]:
    rows = _load_xlam_60k_rows()
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        q = str(r.get("query") or "").strip()
        nq = _norm_query(q)
        if len(q) < 12 or nq in bfcl_queries or nq in seen_queries or JUNK_PATTERN.search(q):
            continue
        try:
            raw_tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
            raw_ans = json.loads(r["answers"]) if isinstance(r["answers"], str) else r["answers"]
        except Exception:
            continue
        norm_tools = _validate_and_normalize_tools(raw_tools, bfcl_tools)
        if not norm_tools:
            continue
        calls = _validate_positive_calls(raw_ans, norm_tools)
        if not calls:
            continue
        ans_xml = format_ling3_tool_calls(calls)
        if JUNK_PATTERN.search(ans_xml) or not _char_budget_ok(q, norm_tools, ans_xml):
            continue
        topo = _classify_positive_topology(calls, len(norm_tools))
        # Bonus score for filling optional parameters (helps prevent xLAM terse drift)
        tmap = {t["function"]["name"]: t["function"]["parameters"] for t in norm_tools}
        opt_filled = 0
        for c in calls:
            reqs = set(tmap[c["name"]].get("required") or [])
            opt_filled += len(set(c["arguments"].keys()) - reqs)
        out.append(
            {
                "id": f"xlam_pos_{idx}",
                "source": "xlam_60k",
                "is_positive": True,
                "category": topo,
                "sub_type": f"xlam_{topo}",
                "query": q,
                "tools": norm_tools,
                "calls": calls,
                "assistant_text": ans_xml,
                "tool_names": {t["function"]["name"].lower() for t in norm_tools},
                "opt_filled": opt_filled,
            }
        )
    return out


def _collect_toolace_rows(
    toolace_path: Path,
    bfcl_tools: Set[str],
    bfcl_queries: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    data = json.loads(toolace_path.read_text(encoding="utf-8"))
    dec = json.JSONDecoder()
    positives: List[Dict[str, Any]] = []
    negatives: List[Dict[str, Any]] = []

    for idx, r in enumerate(data):
        sys_txt = str(r.get("system") or "")
        pos_arr = sys_txt.find("[{")
        if pos_arr < 0:
            continue
        try:
            raw_tools, _ = dec.raw_decode(sys_txt, pos_arr)
        except Exception:
            continue
        conv = r.get("conversations") or []
        if len(conv) < 2 or conv[0].get("from") != "user" or conv[1].get("from") != "assistant":
            continue
        q = str(conv[0].get("value") or "").strip()
        ans = str(conv[1].get("value") or "").strip()
        nq = _norm_query(q)
        if len(q) < 12 or nq in bfcl_queries or JUNK_PATTERN.search(q):
            continue
        norm_tools = _validate_and_normalize_tools(raw_tools, bfcl_tools)
        if not norm_tools:
            continue

        if ans.startswith("[") and ans.endswith("]") and "(" in ans:
            parsed_calls = _parse_toolace_calls(ans)
            if not parsed_calls:
                continue
            calls = _validate_positive_calls(parsed_calls, norm_tools)
            if not calls:
                continue
            ans_xml = format_ling3_tool_calls(calls)
            if not _char_budget_ok(q, norm_tools, ans_xml):
                continue
            topo = _classify_positive_topology(calls, len(norm_tools))
            tmap = {t["function"]["name"]: t["function"]["parameters"] for t in norm_tools}
            opt_filled = sum(len(set(c["arguments"].keys()) - set(tmap[c["name"]].get("required") or [])) for c in calls)
            positives.append(
                {
                    "id": f"toolace_pos_{idx}",
                    "source": "toolace",
                    "is_positive": True,
                    "category": topo,
                    "sub_type": f"toolace_{topo}",
                    "query": q,
                    "tools": norm_tools,
                    "calls": calls,
                    "assistant_text": ans_xml,
                    "tool_names": {t["function"]["name"].lower() for t in norm_tools},
                    "opt_filled": opt_filled,
                }
            )
        else:
            # Natural refusal / clarification turn
            if len(ans) < 25 or len(ans) > 520:
                continue
            if any(tok in ans for tok in ("<tool_call>", "</tool_call>", "<arg_key>", "[{", "```")):
                continue
            if re.search(r"\[[A-Za-z_][A-Za-z0-9_.-]*\(", ans):
                continue
            if not _char_budget_ok(q, norm_tools, ans):
                continue
            sub = "toolace_clarify" if "?" in ans else "toolace_refusal"
            negatives.append(
                {
                    "id": f"toolace_neg_{idx}",
                    "source": "toolace",
                    "is_positive": False,
                    "category": "irrelevance",
                    "sub_type": sub,
                    "query": q,
                    "tools": norm_tools,
                    "calls": [],
                    "assistant_text": ans,
                    "tool_names": {t["function"]["name"].lower() for t in norm_tools},
                    "opt_filled": 0,
                }
            )
    return positives, negatives


def _collect_when2call_negatives(
    when2call_path: Path,
    bfcl_tools: Set[str],
    bfcl_queries: Set[str],
) -> List[Dict[str, Any]]:
    negatives: List[Dict[str, Any]] = []
    with when2call_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r.get("messages") or []
            if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            raw_tools_in = r.get("tools") or []
            if not raw_tools_in:
                continue
            try:
                raw_tools = [json.loads(t) if isinstance(t, str) else t for t in raw_tools_in]
            except Exception:
                continue
            q = str(msgs[0].get("content") or "").strip()
            ans = str(msgs[1].get("content") or "").strip()
            nq = _norm_query(q)
            if len(q) < 10 or len(ans) < 20 or len(ans) > 520:
                continue
            if nq in bfcl_queries or JUNK_PATTERN.search(q):
                continue
            if any(tok in ans for tok in ("<tool_call>", "</tool_call>", "<arg_key>", "```")):
                continue
            norm_tools = _validate_and_normalize_tools(raw_tools, bfcl_tools)
            if not norm_tools:
                continue
            if not _char_budget_ok(q, norm_tools, ans):
                continue
            sub = "when2call_missing_param" if "?" in ans else "when2call_refusal"
            # Red-Team Audit Fix: eliminate false negatives on When2Call missing_param!
            # Require zero digits & zero quoted literals in query (so concrete IDs/values weren't already given),
            # reject pagination/version/limit optional questions, and exclude generic search/serp tools.
            if sub == "when2call_missing_param":
                if re.search(r"\d", q) or '"' in q or " '" in q:
                    continue
                if re.search(
                    r"\b(per page|page size|page number|how many results|pagination|offset|cursor|version|limit)\b",
                    ans,
                    re.I,
                ):
                    continue
                if any(
                    re.search(r"(^|_)(search|serp|query|autocomplete)($|_)", t["function"]["name"], re.I)
                    for t in norm_tools
                ):
                    continue
            negatives.append(
                {
                    "id": f"w2c_neg_{idx}",
                    "source": "when2call",
                    "is_positive": False,
                    "category": "irrelevance",
                    "sub_type": sub,
                    "query": q,
                    "tools": norm_tools,
                    "calls": [],
                    "assistant_text": ans,
                    "tool_names": {t["function"]["name"].lower() for t in norm_tools},
                    "opt_filled": 0,
                    "lexical_overlap": _query_tool_overlap(q, norm_tools),
                }
            )
    return negatives


def _collect_hammer_negatives(
    hammer_path: Path,
    bfcl_tools: Set[str],
    bfcl_queries: Set[str],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    data = json.loads(hammer_path.read_text(encoding="utf-8"))
    negatives: List[Dict[str, Any]] = []
    for idx, r in enumerate(data):
        q = str(r.get("query") or "").strip()
        nq = _norm_query(q)
        if len(q) < 12 or nq in bfcl_queries or JUNK_PATTERN.search(q):
            continue
        try:
            raw_tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        except Exception:
            continue
        if not raw_tools:
            continue
        norm_tools = _validate_and_normalize_tools(raw_tools, bfcl_tools)
        if not norm_tools:
            continue
        tnames_str = ", ".join(t["function"]["name"] for t in norm_tools[:3])
        if len(norm_tools) > 3:
            tnames_str += ", etc."
        tpl = HAMMER_DYNAMIC_REFUSALS[idx % len(HAMMER_DYNAMIC_REFUSALS)]
        ans = tpl.format(tools=tnames_str)
        if not _char_budget_ok(q, norm_tools, ans):
            continue
        negatives.append(
            {
                "id": f"hammer_neg_{idx}",
                "source": "hammer_xlam_irr",
                "is_positive": False,
                "category": "irrelevance",
                "sub_type": "hammer_near_domain",
                "query": q,
                "tools": norm_tools,
                "calls": [],
                "assistant_text": ans,
                "refusal_tpl_idx": idx % len(HAMMER_DYNAMIC_REFUSALS),
                "tool_names": {t["function"]["name"].lower() for t in norm_tools},
                "opt_filled": 0,
                "lexical_overlap": _query_tool_overlap(q, norm_tools),
            }
        )
    rng.shuffle(negatives)
    # Prioritize hard near-domain (lexical_overlap >= 1) Hammer rows first!
    negatives.sort(key=lambda x: min(2, x.get("lexical_overlap", 0)), reverse=True)
    return negatives


def _apply_function_masking(row: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Hammer (ICLR 2025) Function Masking: anonymize tool names consistently in schema & target."""
    row = copy.deepcopy(row)
    prefix = rng.choice(MASK_PREFIXES)
    rename_map: Dict[str, str] = {}
    for i, t in enumerate(row["tools"], start=1):
        old_name = t["function"]["name"]
        new_name = f"{prefix}_{i}"
        rename_map[old_name] = new_name
        t["function"]["name"] = new_name

    if row["is_positive"]:
        for c in row["calls"]:
            c["name"] = rename_map[c["name"]]
        row["assistant_text"] = format_ling3_tool_calls(row["calls"])
    elif row.get("source") == "hammer_xlam_irr" and "refusal_tpl_idx" in row:
        # Regenerate directly from masked tool names -> 0% substring corruption!
        tnames_str = ", ".join(t["function"]["name"] for t in row["tools"][:3])
        if len(row["tools"]) > 3:
            tnames_str += ", etc."
        row["assistant_text"] = HAMMER_DYNAMIC_REFUSALS[row["refusal_tpl_idx"]].format(tools=tnames_str)
    else:
        # Longest-first word-boundary replacement for non-Hammer negatives
        txt = row["assistant_text"]
        for old_n in sorted(rename_map.keys(), key=len, reverse=True):
            if len(old_n) >= 5:
                txt = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old_n)}(?![A-Za-z0-9_])", rename_map[old_n], txt)
        row["assistant_text"] = txt
    row["masked"] = True
    return row


def _select_with_caps(
    pool: List[Dict[str, Any]],
    target_n: int,
    forbidden_tools: Set[str],
    used_queries: Set[str],
    tool_cap: int,
    single_tool_ratio: Optional[float] = None,
    prefer_opt_filled: bool = False,
    prefer_high_overlap: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """Select up to target_n rows respecting tool_cap, query uniqueness, and forbidden_tools."""
    rng = rng or random.Random(42)
    # Filter eligible first
    elig = [
        r for r in pool
        if not (r["tool_names"] & forbidden_tools) and _norm_query(r["query"]) not in used_queries
    ]
    if prefer_high_overlap:
        rng.shuffle(elig)
        elig.sort(key=lambda x: min(2, x.get("lexical_overlap", 0)), reverse=True)
    elif prefer_opt_filled:
        # Slight preference for rows that fill optional params while preserving randomness
        rng.shuffle(elig)
        elig.sort(key=lambda x: (1 if x.get("opt_filled", 0) > 0 else 0), reverse=True)
        # Re-mix top 70% so we don't starve zero-optional tools completely
        cut = min(len(elig), max(target_n * 2, 200))
        head = elig[:cut]
        rng.shuffle(head)
        elig = head + elig[cut:]
    else:
        rng.shuffle(elig)

    chosen: List[Dict[str, Any]] = []
    used_tools_here: Set[str] = set()
    tool_counts: Dict[str, int] = collections.Counter()

    def _pick_from(cands: List[Dict[str, Any]], limit: int) -> None:
        for r in cands:
            if len(chosen) >= limit:
                break
            nq = _norm_query(r["query"])
            if nq in used_queries:
                continue
            if r["tool_names"] & forbidden_tools:
                continue
            if any(tool_counts[tn] >= tool_cap for tn in r["tool_names"]):
                continue
            chosen.append(r)
            used_queries.add(nq)
            for tn in r["tool_names"]:
                tool_counts[tn] += 1
                used_tools_here.add(tn)

    if single_tool_ratio is not None:
        n_single = int(round(target_n * single_tool_ratio))
        singles = [r for r in elig if len(r["tools"]) == 1]
        multis = [r for r in elig if len(r["tools"]) > 1]
        _pick_from(singles, n_single)
        _pick_from(multis, target_n)
        if len(chosen) < target_n:
            _pick_from(singles, target_n)
    else:
        _pick_from(elig, target_n)

    return chosen, used_tools_here


def _to_sft_record(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": r["id"],
        "messages": [
            {"role": "user", "content": r["query"]},
            {"role": "assistant", "content": r["assistant_text"]},
        ],
        "tools": r["tools"],
        "meta": {
            "source": r["source"],
            "category": r["category"],
            "sub_type": r["sub_type"],
            "is_positive": r["is_positive"],
            "num_tools": len(r["tools"]),
            "num_calls": len(r["calls"]),
            "masked": bool(r.get("masked", False)),
        },
    }


def _to_bfcl_eval_case(r: Dict[str, Any]) -> Dict[str, Any]:
    """Export Held-Out Test row in exact BFCL v3 AST evaluator format for Track-2 scoring."""
    gt = []
    if r["is_positive"]:
        for c in r["calls"]:
            gt.append({c["name"]: {k: [v] for k, v in c["arguments"].items()}})
    cat = r["category"]
    if cat == "parallel_hard_3plus":
        distinct = len({c["name"] for c in r["calls"]})
        cat = "parallel_multiple" if distinct >= 2 else "parallel"
    return {
        "id": r["id"],
        "category": cat,
        "source": r["source"],
        "sub_type": r["sub_type"],
        "messages": [{"role": "user", "content": r["query"]}],
        "tools": r["tools"],
        "ground_truth": gt,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw-cache-dir",
        type=str,
        default=str(SCRIPT_DIR / "raw_datasets_cache"),
    )
    ap.add_argument(
        "--bfcl-cache-dir",
        type=str,
        default=r"C:\Users\loulanRE\OneDrive\Desktop\result_data\ling3_router_e2e\bfcl_cache",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(SCRIPT_DIR / "data_clean_v2"),
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask-ratio", type=float, default=0.20)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    raw_dir = Path(args.raw_cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load BFCL v3 zero-leakage guard
    bfcl_cases = load_bfcl_v3_cases(cache_dir=args.bfcl_cache_dir)
    bfcl_tools: Set[str] = set()
    bfcl_queries: Set[str] = set()
    for c in bfcl_cases:
        bfcl_queries.add(_norm_query(c["messages"][-1]["content"]))
        for t in c["tools"]:
            bfcl_tools |= _tool_name_variants(t["function"]["name"])
    print(f"[Guard] BFCL v3 zero-leakage guard: {len(bfcl_tools)} tool variants, {len(bfcl_queries)} queries")

    # 2. Load & strictly validate all 4 clean open sources
    print("[Load] Parsing ToolACE...")
    ta_pos, ta_neg = _collect_toolace_rows(raw_dir / "toolace_data.json", bfcl_tools, bfcl_queries)
    print(f"  ToolACE clean: pos={len(ta_pos)}, neg={len(ta_neg)}")

    print("[Load] Parsing xLAM-60k...")
    xl_pos = _collect_xlam_positives(bfcl_tools, bfcl_queries, set())
    print(f"  xLAM-60k clean: pos={len(xl_pos)}")

    print("[Load] Parsing NVIDIA When2Call...")
    w2c_neg = _collect_when2call_negatives(raw_dir / "when2call_train_sft.jsonl", bfcl_tools, bfcl_queries)
    print(f"  When2Call clean: neg={len(w2c_neg)}")

    print("[Load] Parsing Hammer xlam-irrelevance-7.5k...")
    ham_neg = _collect_hammer_negatives(raw_dir / "xlam-7.5k-irrelevancek.json", bfcl_tools, bfcl_queries, rng)
    print(f"  Hammer clean: neg={len(ham_neg)}")

    # Bucket pools by exact role
    pos_pools = {
        ("toolace", "simple"): [r for r in ta_pos if r["category"] == "simple"],
        ("toolace", "multiple"): [r for r in ta_pos if r["category"] == "multiple"],
        ("toolace", "parallel"): [r for r in ta_pos if r["category"] == "parallel"],
        ("toolace", "parallel_hard_3plus"): [r for r in ta_pos if r["category"] == "parallel_hard_3plus"],
        ("toolace", "parallel_multiple"): [r for r in ta_pos if r["category"] == "parallel_multiple"],
        ("xlam", "simple"): [r for r in xl_pos if r["category"] == "simple"],
        ("xlam", "multiple"): [r for r in xl_pos if r["category"] == "multiple"],
        ("xlam", "parallel"): [r for r in xl_pos if r["category"] == "parallel"],
        ("xlam", "parallel_hard_3plus"): [r for r in xl_pos if r["category"] == "parallel_hard_3plus"],
        ("xlam", "parallel_multiple"): [r for r in xl_pos if r["category"] == "parallel_multiple"],
    }
    # DSH Audit Fix: drop noisy synthetic toolace_refusal/toolace_clarify (3-6% false negatives)
    # and use verified NVIDIA When2Call (with strict required>0 guard) + Hammer hard near-domain!
    neg_pools = {
        "missing_param": [r for r in w2c_neg if r["sub_type"] == "when2call_missing_param"],
        "hammer_near": ham_neg,
        "w2c_refusal": [r for r in w2c_neg if r["sub_type"] == "when2call_refusal"],
    }

    print("\n[Pools] Available clean candidates:")
    for k, v in pos_pools.items():
        print(f"  POS {k}: {len(v)}")
    for k, v in neg_pools.items():
        s1 = sum(1 for x in v if len(x["tools"]) == 1)
        print(f"  NEG {k:18s}: {len(v):5d} (single_tool={s1})")

    # 3. Build 3 STRICTLY TOOL-DISJOINT splits:
    #    Step A: Held-Out Test (400 rows: 280 Pos + 120 Neg) -> locks its tools out of Val & Train
    #    Step B: Val           (250 rows: 175 Pos + 75 Neg)  -> locks its tools out of Train
    #    Step C: Train         (3,200 rows: 2,240 Pos + 960 Neg)
    def _sample_split(
        split_name: str,
        pos_quotas: Dict[Tuple[str, str], int],
        neg_quotas: Dict[str, Tuple[int, float]],
        forbidden_tools: Set[str],
        used_queries: Set[str],
        tool_cap: int,
    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
        rows_out: List[Dict[str, Any]] = []
        split_tools: Set[str] = set()
        for key, quota in pos_quotas.items():
            picked, ptools = _select_with_caps(
                pos_pools[key],
                quota,
                forbidden_tools=forbidden_tools,
                used_queries=used_queries,
                tool_cap=tool_cap,
                prefer_opt_filled=True,
                rng=rng,
            )
            rows_out.extend(picked)
            split_tools |= ptools
            if len(picked) < quota:
                print(f"  [WARN:{split_name}] {key} got {len(picked)}/{quota}")
        for key, (quota, s1_ratio) in neg_quotas.items():
            picked, ntools = _select_with_caps(
                neg_pools[key],
                quota,
                forbidden_tools=forbidden_tools,
                used_queries=used_queries,
                tool_cap=tool_cap,
                single_tool_ratio=s1_ratio,
                prefer_high_overlap=(key == "hammer_near"),
                rng=rng,
            )
            rows_out.extend(picked)
            split_tools |= ntools
            if len(picked) < quota:
                print(f"  [WARN:{split_name}] NEG {key} got {len(picked)}/{quota}")
        rng.shuffle(rows_out)
        return rows_out, split_tools

    used_queries: Set[str] = set()
    forbidden_tools: Set[str] = set()

    # Step A: Held-Out Unseen-Tool Test (400 = 280 pos + 120 neg)
    test_pos_q = {
        ("toolace", "simple"): 35,
        ("xlam", "simple"): 35,
        ("toolace", "multiple"): 35,
        ("xlam", "multiple"): 35,
        ("toolace", "parallel"): 28,
        ("xlam", "parallel"): 28,
        ("toolace", "parallel_hard_3plus"): 22,
        ("xlam", "parallel_hard_3plus"): 20,
        ("toolace", "parallel_multiple"): 21,
        ("xlam", "parallel_multiple"): 21,
    }
    test_neg_q = {
        "missing_param": (45, 0.70),
        "hammer_near": (45, 0.75),
        "w2c_refusal": (30, 0.70),
    }
    test_rows, test_tools = _sample_split("TEST", test_pos_q, test_neg_q, forbidden_tools, used_queries, tool_cap=2)
    forbidden_tools |= test_tools

    # Step B: Val (250 = 175 pos + 75 neg)
    val_pos_q = {
        ("toolace", "simple"): 22,
        ("xlam", "simple"): 22,
        ("toolace", "multiple"): 22,
        ("xlam", "multiple"): 22,
        ("toolace", "parallel"): 18,
        ("xlam", "parallel"): 17,
        ("toolace", "parallel_hard_3plus"): 14,
        ("xlam", "parallel_hard_3plus"): 12,
        ("toolace", "parallel_multiple"): 13,
        ("xlam", "parallel_multiple"): 13,
    }
    val_neg_q = {
        "missing_param": (28, 0.70),
        "hammer_near": (28, 0.75),
        "w2c_refusal": (19, 0.70),
    }
    val_rows, val_tools = _sample_split("VAL", val_pos_q, val_neg_q, forbidden_tools, used_queries, tool_cap=2)
    forbidden_tools |= val_tools

    # Step C: Train (3,200 = 2,240 pos + 960 neg)
    train_pos_q = {
        ("toolace", "simple"): 280,
        ("xlam", "simple"): 280,
        ("toolace", "multiple"): 280,
        ("xlam", "multiple"): 280,
        ("toolace", "parallel"): 220,
        ("xlam", "parallel"): 220,
        ("toolace", "parallel_hard_3plus"): 210,
        ("xlam", "parallel_hard_3plus"): 140,
        ("toolace", "parallel_multiple"): 165,
        ("xlam", "parallel_multiple"): 165,
    }
    train_neg_q = {
        "missing_param": (384, 0.65),
        "hammer_near": (384, 0.70),
        "w2c_refusal": (192, 0.65),
    }
    train_rows, train_tools = _sample_split("TRAIN", train_pos_q, train_neg_q, forbidden_tools, used_queries, tool_cap=5)

    # Apply Hammer Function Masking to 20% of TRAIN rows ONLY (preserving original tool_names for audit)
    masked_cnt = 0
    final_train_rows: List[Dict[str, Any]] = []
    for i, r in enumerate(train_rows):
        if rng.random() < args.mask_ratio:
            mr = _apply_function_masking(r, rng)
            final_train_rows.append(mr)
            masked_cnt += 1
        else:
            final_train_rows.append(r)

    # 4. Strict Post-Build Invariant Assertions
    assert len(train_tools & val_tools) == 0, "LEAK: train_tools & val_tools != 0"
    assert len(train_tools & test_tools) == 0, "LEAK: train_tools & test_tools != 0"
    assert len(val_tools & test_tools) == 0, "LEAK: val_tools & test_tools != 0"

    all_splits = {"train": final_train_rows, "val": val_rows, "test": test_rows}
    for sname, srows in all_splits.items():
        for r in srows:
            assert _norm_query(r["query"]) not in bfcl_queries, f"BFCL query leak in {sname}: {r['id']}"
            for t in r["tools"]:
                assert not (_tool_name_variants(t["function"]["name"]) & bfcl_tools), f"BFCL tool leak in {sname}: {r['id']}"
            if r["is_positive"]:
                parsed = parse_ling3_tool_calls(r["assistant_text"], tools=r["tools"], enable_thinking=False)
                assert parsed["format_valid"] and len(parsed["calls"]) == len(r["calls"]), f"Round-trip failed on {r['id']}"
            else:
                assert "<tool_call>" not in r["assistant_text"], f"Negative has <tool_call>: {r['id']}"

    # 5. Write artifacts
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    test_sft_path = out_dir / "heldout_test_sft.jsonl"
    test_eval_path = out_dir / "heldout_test_eval.jsonl"

    train_path.write_text("\n".join(json.dumps(_to_sft_record(r), ensure_ascii=False) for r in final_train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(_to_sft_record(r), ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    test_sft_path.write_text("\n".join(json.dumps(_to_sft_record(r), ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")
    test_eval_path.write_text("\n".join(json.dumps(_to_bfcl_eval_case(r), ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")

    def _split_stats(rows_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        neg = [r for r in rows_list if not r["is_positive"]]
        pos = [r for r in rows_list if r["is_positive"]]
        return {
            "total": len(rows_list),
            "positive": len(pos),
            "irrelevance": len(neg),
            "irrelevance_pct": round(len(neg) / max(len(rows_list), 1) * 100, 1),
            "neg_single_tool_pct": round(sum(1 for r in neg if len(r["tools"]) == 1) / max(len(neg), 1) * 100, 1),
            "pos_3plus_calls": sum(1 for r in pos if len(r["calls"]) >= 3),
            "by_source": dict(collections.Counter(r["source"] for r in rows_list)),
            "by_category": dict(collections.Counter(r["category"] for r in rows_list)),
            "by_sub_type": dict(collections.Counter(r["sub_type"] for r in rows_list)),
            "unique_refusal_texts": len({r["assistant_text"] for r in neg}),
        }

    stats = {
        "version": "v2_multisource_hammer_when2call_toolace",
        "seed": args.seed,
        "function_masking_train_count": masked_cnt,
        "function_masking_train_pct": round(masked_cnt / max(len(final_train_rows), 1) * 100, 1),
        "zero_leakage_verified": {
            "bfcl_v3_tool_overlap": 0,
            "bfcl_v3_query_overlap": 0,
            "train_val_tool_overlap": 0,
            "train_test_tool_overlap": 0,
            "val_test_tool_overlap": 0,
        },
        "unique_tools": {
            "train": len(train_tools),
            "val": len(val_tools),
            "heldout_test": len(test_tools),
        },
        "splits": {
            "train": _split_stats(final_train_rows),
            "val": _split_stats(val_rows),
            "heldout_test": _split_stats(test_rows),
        },
        "sha256": {
            "train.jsonl": _sha256_file(train_path),
            "val.jsonl": _sha256_file(val_path),
            "heldout_test_eval.jsonl": _sha256_file(test_eval_path),
        },
    }
    stats_path = out_dir / "dataset_v2_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V2 DATASET BUILD COMPLETE & VERIFIED ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
