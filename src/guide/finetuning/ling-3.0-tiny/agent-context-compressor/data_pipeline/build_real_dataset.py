"""Production 3-state, shortcut-free, verifiable dataset builder for Ling-Compress.

Fixes every verified P0/P1 data defect from HANDOFF.md & local audits:
1. Full 3-state labels (`high`, `partial`, `none`) across all 3 modalities:
   - `high`: Complete evidence / all multi-hop links present.
   - `partial`: Verifiable partial evidence present, missing >=1 hop or target field.
   - `none`: Zero verifiable evidence for the query target (kept_blocks = []).
2. Zero-shortcut distractors:
   - `json_api`: Multiple lookalike distractor chains ALSO carry `"severity": "P1"`,
     `"status": "CrashLoopBackOff"`, `"last_exit_code": 137`, `"auto_evict": true`, and
     `"Latency spike"`. Primary keys are guaranteed unique across the snapshot.
   - `code_log`: Lookalike distractor `Traceback (most recent call last):` / `FAILED` logs
     are injected into `high`, `partial`, AND `none` samples; `pytest_ci_summary_` is removed.
   - `web_doc` (HotpotQA): Hard distractors share topic entities with the query; `partial`
     keeps 1 supporting doc and drops the other hop.
3. Exact character-span mapping (`(start, end)`) -> overlapping blocks:
   - Eliminates orphan-heading misses on HotpotQA docs > 650 chars.
   - Eliminates duplicate-function collisions & fact-to-block mismatches on AST code chains.
4. `group_id` attached to every sample so `make_splits.py` keeps all variants of a task/entity
   family strictly inside ONE split (zero cross-split leakage).
5. Pure-pointer default (`mode="pure_pointer"`, `key_facts=[]`); hybrid mode verifies that
   every generated fact cites a block genuinely containing its entity/function.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sysconfig
from pathlib import Path
from typing import Any

from ling_compress.chunkers import Block, Modality, chunk_document, estimate_tokens
from ling_compress.prompts import PromptMode, build_messages
from ling_compress.schema import CompressorOutput, Relevance


def _normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_excluded_queries(exclude_files: list[Path], strict: bool = True) -> set[str]:
    """Load normalized queries from held-out benchmarks (e.g. LongBench) to enforce zero leakage."""
    excluded: set[str] = set()
    for path in exclude_files:
        if not path.exists():
            if strict:
                raise FileNotFoundError(f"Required --exclude-jsonl file not found: {path}")
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                q = rec.get("query") or rec.get("input") or ""
                if q:
                    excluded.add(_normalize_query(str(q)))
    return excluded


def _bucket_for_tokens(tokens: int) -> str:
    if tokens <= 4200:
        return "2k-4k"
    if tokens <= 8500:
        return "8k"
    if tokens <= 17000:
        return "16k"
    return "32k"


def _join_with_spans(parts: list[str], sep: str = "\n") -> tuple[str, list[tuple[int, int]]]:
    """Concatenate parts with `sep` and return `(full_text, [(start, end), ...])` per part."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx > 0 and sep:
            out.append(sep)
            cursor += len(sep)
        start = cursor
        out.append(part)
        cursor += len(part)
        spans.append((start, cursor))
    return "".join(out), spans


def _blocks_overlapping_spans(blocks: list[Block], gold_spans: list[tuple[int, int]]) -> list[str]:
    """Return ordered block IDs whose byte span overlaps any gold character span."""
    matched: list[str] = []
    for b in blocks:
        if any(b.char_start < g_end and b.char_end > g_start for g_start, g_end in gold_spans):
            matched.append(b.block_id)
    return matched


def _choose_state(rng: random.Random, negative_ratio: float, partial_ratio: float) -> Relevance:
    r = rng.random()
    if r < negative_ratio:
        return "none"
    if r < negative_ratio + partial_ratio:
        return "partial"
    return "high"


def _pack_record(
    sample_id: str,
    group_id: str,
    source: str,
    modality: Modality,
    query: str,
    raw_text: str,
    gold_spans: list[tuple[int, int]] | None,
    gold_markers: list[str] | None,
    gold_state: Relevance,
    fact_specs: list[tuple[str, str]],  # (verification_token_or_span_text, fact_sentence)
    gold_answer: str | None,
    missing_reason: str | None,
    mode: PromptMode,
    structured_gold: dict[str, Any] | None = None,
    schema_family: str | None = None,
) -> dict[str, Any] | None:
    blocks: list[Block] = chunk_document(raw_text, modality=modality)
    if len(blocks) < 4:
        return None
    # Verify byte-exact offset invariant on every block
    for b in blocks:
        if raw_text[b.char_start : b.char_end] != b.text:
            raise AssertionError(f"Offset mismatch in {sample_id} block {b.block_id}")

    valid_ids = [b.block_id for b in blocks]
    block_tokens = {b.block_id: b.approx_tokens for b in blocks}

    if gold_state == "none":
        gold_blocks: list[str] = []
        key_facts: list[str] = []
        final_missing = missing_reason or "未找到可证实的目标证据"
    else:
        if gold_spans is not None:
            gold_blocks = _blocks_overlapping_spans(blocks, gold_spans)
        elif gold_markers:
            gold_blocks = [b.block_id for b in blocks if any(m in b.text for m in gold_markers)]
        else:
            gold_blocks = []

        if not gold_blocks or len(gold_blocks) >= max(2, int(len(blocks) * 0.45)):
            return None

        final_missing = None if gold_state == "high" else (missing_reason or "缺失关键关联或目标字段")

        if mode == "pure_pointer":
            key_facts = []
        else:
            # Hybrid mode: strictly bind each fact to the ACTUAL block containing `needle`
            block_map = {b.block_id: b for b in blocks}
            verified_facts: list[str] = []
            for needle, text in fact_specs:
                hit_bid = next((bid for bid in gold_blocks if needle in block_map[bid].text), None)
                if hit_bid is not None:
                    verified_facts.append(f"{hit_bid}: {text[:36]}")
            key_facts = verified_facts[:3]

    output = CompressorOutput(
        modality=modality,
        relevance=gold_state,
        kept_blocks=gold_blocks,
        key_facts=key_facts,
        missing_info=final_missing,
    )

    messages = build_messages(query=query, blocks=blocks, modality=modality, mode=mode)
    assistant_json = json.dumps(output.model_dump(), ensure_ascii=False)
    messages.append({"role": "assistant", "content": assistant_json})
    approx_in = sum(estimate_tokens(m["content"], modality=modality if i == 1 else None) for i, m in enumerate(messages[:-1]))

    rec: dict[str, Any] = {
        "id": sample_id,
        "group_id": group_id,
        "source": source,
        "mode": mode,
        "modality": modality,
        "gold_state": gold_state,
        "length_bucket": _bucket_for_tokens(approx_in),
        "approx_input_tokens": approx_in,
        "query": query,
        "raw_text": raw_text,
        "valid_block_ids": valid_ids,
        "block_token_counts": block_tokens,
        "gold_blocks": gold_blocks,
        "gold_answer": None if gold_state == "none" else gold_answer,
        "is_negative": gold_state == "none",
        "messages": messages,
    }
    if structured_gold is not None:
        rec["structured_gold"] = structured_gold
    if schema_family is not None:
        rec["schema_family"] = schema_family
    return rec


# ---------------------------------------------------------------------------
# 1. Real Multi-Hop `web_doc` Builder (HotpotQA train split + 3 states)
# ---------------------------------------------------------------------------


def build_hotpotqa_web_samples(
    num_samples: int,
    lengths: list[int],
    negative_ratio: float,
    excluded_queries: set[str],
    rng: random.Random,
    partial_ratio: float = 0.20,
    mode: PromptMode = "pure_pointer",
) -> list[dict[str, Any]]:
    """Build real 3-state multi-hop web_doc samples from HotpotQA `train` with span-exact labels."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    pool_size = min(len(ds), max(4000, num_samples * 5))
    indices = rng.sample(range(len(ds)), k=pool_size)

    filler_docs: list[str] = []
    for idx in indices[:1200]:
        row = ds[idx]
        for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            body = " ".join(s.strip() for s in sents if s.strip())
            if len(body) >= 120:
                filler_docs.append(f"## {t}\n\n{body}\n\n")

    records: list[dict[str, Any]] = []
    cursor = 0
    for idx in indices:
        if len(records) >= num_samples:
            break
        row = ds[idx]
        query = str(row["question"]).strip()
        if _normalize_query(query) in excluded_queries:
            continue

        answer = str(row["answer"]).strip()
        supp_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        supp_set = set(supp_titles)

        gold_entries: list[tuple[str, str]] = []  # (title, formatted_doc)
        hard_distractors: list[str] = []
        for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            body = " ".join(s.strip() for s in sents if s.strip())
            if not body:
                continue
            formatted = f"## {t}\n\n{body}\n\n"
            if t in supp_set:
                gold_entries.append((t, formatted))
            else:
                hard_distractors.append(formatted)

        if len(gold_entries) < 2 or not hard_distractors:
            continue

        target_len = lengths[cursor % len(lengths)]
        state = _choose_state(rng, negative_ratio=negative_ratio, partial_ratio=partial_ratio)
        cursor += 1

        if state == "high":
            chosen_gold = gold_entries
            missing_reason = None
        elif state == "partial":
            chosen_gold = gold_entries[:1]
            missing_reason = "仅找到部分支撑文档"
        else:
            chosen_gold = []
            missing_reason = "缺少直接支撑的实体文档"

        # Assemble parts tracking exact (is_gold, title, text) tuples
        items: list[tuple[bool, str, str]] = [(False, "", d) for d in hard_distractors]
        est = sum(estimate_tokens(d, modality="web_doc") for d in hard_distractors) + sum(
            estimate_tokens(g[1], modality="web_doc") for g in chosen_gold
        )
        while est < target_len and filler_docs:
            extra = rng.choice(filler_docs)
            if not any(f"## {t}\n" in extra for t, _ in gold_entries):
                items.append((False, "", extra))
                est += estimate_tokens(extra, modality="web_doc")

        for title, doc_text in chosen_gold:
            items.insert(rng.randint(0, len(items)), (True, title, doc_text))

        raw_text, spans = _join_with_spans([it[2] for it in items], sep="")
        gold_spans = [sp for (is_g, _, _), sp in zip(items, spans) if is_g]
        fact_specs = [(f"## {title}", f"包含支撑实体文档 {title}") for _, title, _ in items if title]

        group_id = f"hotpot:{row.get('id', _normalize_query(query)[:40])}"
        rec = _pack_record(
            sample_id=f"real_hotpot_{len(records) + 1:05d}",
            group_id=group_id,
            source="hotpotqa_train",
            modality="web_doc",
            query=query,
            raw_text=raw_text,
            gold_spans=gold_spans,
            gold_markers=None,
            gold_state=state,
            fact_specs=fact_specs,
            gold_answer=answer if state == "high" else None,
            missing_reason=missing_reason,
            mode=mode,
        )
        if rec is not None:
            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# 2. Real AST-Scanned `code_log` Builder (Shortcut-Free + 3 States + Span Labels)
# ---------------------------------------------------------------------------


def _extract_python_functions(repo_roots: list[Path], max_files: int = 160) -> list[dict[str, Any]]:
    py_files: list[Path] = []
    for root in repo_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            if any(part in {".venv", "venv", "__pycache__", "site-packages", "test", "tests"} for part in p.parts):
                continue
            py_files.append(p)
            if len(py_files) >= max_files:
                break

    extracted: list[dict[str, Any]] = []
    for path in py_files:
        try:
            src = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines()
        rel_name = path.name if len(path.parts) < 2 else f"{path.parts[-2]}/{path.name}"

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and hasattr(node, "end_lineno"):
                start = node.lineno
                end = node.end_lineno or start
                if not (6 <= (end - start + 1) <= 45):
                    continue
                snippet = "\n".join(lines[start - 1 : end])
                called = {
                    c.func.id
                    for c in ast.walk(node)
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                }
                extracted.append(
                    {
                        "file": rel_name,
                        "name": node.name,
                        "start": start,
                        "end": end,
                        "snippet": snippet,
                        "calls": called,
                    }
                )
    return extracted


def _make_distractor_traceback(fn_a: dict[str, Any], fn_b: dict[str, Any], seed_id: int, rng: random.Random) -> str:
    err_type = rng.choice(["ValueError", "KeyError", "RuntimeError", "TypeError"])
    err_msg = f"invalid state in {fn_b['name']} during request #{2000 + seed_id}"
    return (
        f"=== FILE: pytest_ci_run_{seed_id}.log ===\n"
        f"FAILED tests/test_{fn_a['name']}.py::test_edge_case - {err_type}: {err_msg}\n"
        "Traceback (most recent call last):\n"
        f"  File \"{fn_a['file']}\", line {fn_a['start']}, in {fn_a['name']}\n"
        f"    result = {fn_b['name']}(payload)\n"
        f"  File \"{fn_b['file']}\", line {fn_b['start']}, in {fn_b['name']}\n"
        f"{err_type}: {err_msg}\n"
    )


def _make_distractor_ci_diff_log(
    fn_a: dict[str, Any],
    fn_b: dict[str, Any],
    seed_id: int,
    rng: random.Random,
) -> tuple[str, str]:
    sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
    err_type = rng.choice(["ValueError", "KeyError", "RuntimeError", "TypeError"])
    ci_log = (
        f"=== FILE: ci_runner_job_{seed_id}.log ===\n"
        f"2026-12-21T08:{rng.randint(10, 59):02d}:12Z [ERROR] Step 'unit-tests' failed (commit={sha})\n"
        f"2026-12-21T08:{rng.randint(10, 59):02d}:13Z [ERROR] {err_type} in {fn_a['file']}:{fn_a['name']} "
        f"calling {fn_b['name']} (exit_code=1)\n"
    )
    diff_lines = "\n".join(f"+{ln}" if i % 4 == 0 else f" {ln}" for i, ln in enumerate(fn_a["snippet"].splitlines()[:12]))
    diff_chunk = (
        f"diff --git a/{fn_a['file']} b/{fn_a['file']}\n"
        f"--- a/{fn_a['file']}\n"
        f"+++ b/{fn_a['file']}\n"
        f"@@ -{fn_a['start']},12 +{fn_a['start']},12 @@ def {fn_a['name']}\n"
        f"{diff_lines}\n"
    )
    return ci_log, diff_chunk


def _make_distractor_http_trace(
    fn_a: dict[str, Any],
    fn_b: dict[str, Any],
    seed_id: int,
    rng: random.Random,
) -> tuple[str, str]:
    req_id = f"req-{rng.randint(100000, 999999)}"
    trace_id = f"tr-{rng.randint(0x100000, 0xFFFFFF):06x}"
    err_type = rng.choice(["TimeoutError", "ValueError", "RuntimeError", "KeyError"])
    gw = (
        f"=== FILE: gateway_access_{seed_id}.log ===\n"
        f"2026-12-21T10:{rng.randint(10, 59):02d}:{rng.randint(10, 59):02d}Z ERROR 500 "
        f"[req_id={req_id}] route=/v1/{fn_a['name']} trace_id={trace_id} latency_ms={rng.randint(800, 4500)}\n"
    )
    app = (
        f"=== FILE: app_service_{seed_id}.log ===\n"
        f"2026-12-21T10:{rng.randint(10, 59):02d}:{rng.randint(10, 59):02d}Z ERROR "
        f"[trace_id={trace_id}] handler={fn_a['name']} callee={fn_b['name']} "
        f"exc={err_type}: upstream timeout in {fn_b['file']}\n"
    )
    return gw, app


def build_real_code_log_samples(
    num_samples: int,
    lengths: list[int],
    negative_ratio: float,
    repo_roots: list[Path],
    rng: random.Random,
    partial_ratio: float = 0.20,
    mode: PromptMode = "pure_pointer",
) -> list[dict[str, Any]]:
    """Build 3-state, shortcut-free multi-format production code/log samples with exact char spans.

    Rotates across:
    - `pytest_ast` (50%): real Python AST (caller, callee) + pytest Traceback
    - `git_diff_ci_tool` (25%): CI runner [ERROR] log + unified git diff + callee source
    - `service_http_trace_log` (25%): gateway 500 access log + app trace log + callee source
    """
    funcs = _extract_python_functions(repo_roots)
    if len(funcs) < 20:
        raise RuntimeError(f"Not enough real Python functions found under {repo_roots}")

    by_name: dict[str, list[dict[str, Any]]] = {}
    for fn in funcs:
        by_name.setdefault(fn["name"], []).append(fn)

    call_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for caller in funcs:
        for callee_name in caller["calls"]:
            if callee_name != caller["name"] and callee_name in by_name:
                callee = by_name[callee_name][0]
                if callee["snippet"] != caller["snippet"]:
                    call_pairs.append((caller, callee))

    records: list[dict[str, Any]] = []
    for idx in range(num_samples * 3):
        if len(records) >= num_samples:
            break
        target_len = lengths[idx % len(lengths)]
        state = _choose_state(rng, negative_ratio=negative_ratio, partial_ratio=partial_ratio)
        if not call_pairs:
            break

        caller, callee = rng.choice(call_pairs)
        err_type = rng.choice(["ValueError", "KeyError", "RuntimeError", "TypeError"])
        exclude_names = {caller["name"], callee["name"]}
        fmt = idx % 4

        distractor_items: list[tuple[bool, str, str, str]] = []
        if fmt in (0, 1):
            schema_family = "pytest_ast"
            err_msg = f"invalid state in {callee['name']} during request #{1000 + idx}"
            caller_chunk = f"=== FILE: {caller['file']} ===\n{caller['snippet']}\n"
            callee_chunk = f"=== FILE: {callee['file']} ===\n{callee['snippet']}\n"
            tb_chunk = (
                f"=== FILE: pytest_ci_run_{idx}.log ===\n"
                f"FAILED tests/test_{caller['name']}.py::test_edge_case - {err_type}: {err_msg}\n"
                "Traceback (most recent call last):\n"
                f"  File \"{caller['file']}\", line {caller['start']}, in {caller['name']}\n"
                f"    result = {callee['name']}(payload)\n"
                f"  File \"{callee['file']}\", line {callee['start']}, in {callee['name']}\n"
                f"{err_type}: {err_msg}\n"
            )
            query = (
                f"定位 `test_{caller['name']}` 抛出 `{err_type}` 的多跳调用链：找出报错堆栈、"
                f"入口函数 `{caller['name']}` 及其调用的底层函数 `{callee['name']}` 的源码。"
            )
            group_id = f"code:pytest:{caller['file']}:{caller['name']}:{callee['name']}:{idx}"
            if state == "high":
                gold_entries = [
                    (caller_chunk, f"def {caller['name']}(", f"入口函数 {caller['name']} 位于 {caller['file']}"),
                    (callee_chunk, f"def {callee['name']}(", f"被调用函数 {callee['name']} 位于 {callee['file']}"),
                    (tb_chunk, err_msg, f"CI 日志显示 {err_type}: {err_msg}"),
                ]
                missing_reason = None
                gold_ans: str | None = f"{caller['file']}:{caller['name']} -> {callee['file']}:{callee['name']} ({err_type})"
            elif state == "partial":
                if (idx // 4) % 2 == 0:
                    gold_entries = [
                        (caller_chunk, f"def {caller['name']}(", f"入口函数 {caller['name']} 位于 {caller['file']}"),
                        (tb_chunk, err_msg, f"CI 日志显示 {err_type}: {err_msg}"),
                    ]
                    missing_reason = "缺失底层函数源码定义"
                else:
                    gold_entries = [
                        (caller_chunk, f"def {caller['name']}(", f"入口函数 {caller['name']} 位于 {caller['file']}"),
                        (callee_chunk, f"def {callee['name']}(", f"被调用函数 {callee['name']} 位于 {callee['file']}"),
                    ]
                    missing_reason = "缺失CI报错堆栈日志"
                gold_ans = None
            else:
                gold_entries = []
                missing_reason = "未找到目标调用链与堆栈"
                gold_ans = None

            est = sum(estimate_tokens(g[0], modality="code_log") for g in gold_entries)
            for d_i in range(rng.randint(2, 3)):
                d_a, d_b = rng.choice(call_pairs)
                if d_a["name"] in exclude_names or d_b["name"] in exclude_names:
                    continue
                d_tb = _make_distractor_traceback(d_a, d_b, seed_id=idx * 10 + d_i, rng=rng)
                distractor_items.append((False, d_tb, "", ""))
                est += estimate_tokens(d_tb, modality="code_log")

        elif fmt == 2:
            schema_family = "git_diff_ci_tool"
            commit_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
            ci_chunk = (
                f"=== FILE: ci_runner_job_{idx}.log ===\n"
                f"2026-12-21T08:15:02Z [ERROR] Step 'unit-tests' failed (commit={commit_sha})\n"
                f"2026-12-21T08:15:03Z [ERROR] {err_type} in {caller['file']}:{caller['name']} "
                f"calling {callee['name']} (exit_code=1)\n"
            )
            diff_body = "\n".join(
                f"+{ln}" if i % 4 == 0 else f" {ln}"
                for i, ln in enumerate(caller["snippet"].splitlines()[:18])
            )
            diff_chunk = (
                f"diff --git a/{caller['file']} b/{caller['file']}\n"
                f"--- a/{caller['file']}\n"
                f"+++ b/{caller['file']}\n"
                f"@@ -{caller['start']},18 +{caller['start']},18 @@ def {caller['name']}\n"
                f"{diff_body}\n"
            )
            callee_chunk = f"=== FILE: {callee['file']} ===\n{callee['snippet']}\n"
            query = (
                f"排查 CI 提交 `{commit_sha}` 的失败原因：找出对应的 `[ERROR]` CI 日志、"
                f"`{caller['file']}` 的变更 diff，以及被调用底层函数 `{callee['name']}` 的源码。"
            )
            group_id = f"code:diff:{commit_sha}:{caller['name']}:{callee['name']}"
            if state == "high":
                gold_entries = [
                    (ci_chunk, commit_sha, f"CI 提交 {commit_sha} 报错 {err_type}"),
                    (diff_chunk, f"a/{caller['file']}", f"包含 {caller['file']} 变更 diff"),
                    (callee_chunk, f"def {callee['name']}(", f"底层函数 {callee['name']} 位于 {callee['file']}"),
                ]
                missing_reason = None
                gold_ans = f"{commit_sha}: {caller['file']} -> {callee['name']} ({err_type})"
            elif state == "partial":
                if (idx // 4) % 2 == 0:
                    gold_entries = [
                        (ci_chunk, commit_sha, f"CI 提交 {commit_sha} 报错 {err_type}"),
                        (diff_chunk, f"a/{caller['file']}", f"包含 {caller['file']} 变更 diff"),
                    ]
                else:
                    gold_entries = [
                        (ci_chunk, commit_sha, f"CI 提交 {commit_sha} 报错 {err_type}"),
                        (callee_chunk, f"def {callee['name']}(", f"底层函数 {callee['name']} 位于 {callee['file']}"),
                    ]
                missing_reason = "缺失底层源码或变更diff"
                gold_ans = None
            else:
                gold_entries = []
                missing_reason = "未找到目标CI报错与变更"
                gold_ans = None

            est = sum(estimate_tokens(g[0], modality="code_log") for g in gold_entries)
            for d_i in range(rng.randint(2, 3)):
                d_a, d_b = rng.choice(call_pairs)
                if d_a["name"] in exclude_names or d_b["name"] in exclude_names:
                    continue
                d_ci, d_diff = _make_distractor_ci_diff_log(d_a, d_b, seed_id=idx * 10 + d_i, rng=rng)
                distractor_items.append((False, d_ci, "", ""))
                distractor_items.append((False, d_diff, "", ""))
                est += estimate_tokens(d_ci, modality="code_log") + estimate_tokens(d_diff, modality="code_log")

        else:
            schema_family = "service_http_trace_log"
            req_id = f"req-{100000 + (idx * 7919) % 899999}"
            trace_id = f"tr-{rng.randint(0x100000, 0xFFFFFF):06x}"
            gw_chunk = (
                f"=== FILE: gateway_access_{idx}.log ===\n"
                f"2026-12-21T10:22:08Z ERROR 500 [req_id={req_id}] "
                f"route=/v1/{caller['name']} trace_id={trace_id} latency_ms={rng.randint(900, 4800)}\n"
            )
            app_chunk = (
                f"=== FILE: app_service_{idx}.log ===\n"
                f"2026-12-21T10:22:08Z ERROR [trace_id={trace_id}] "
                f"handler={caller['name']} callee={callee['name']} "
                f"exc={err_type}: failed inside {callee['file']}\n"
            )
            callee_chunk = f"=== FILE: {callee['file']} ===\n{callee['snippet']}\n"
            query = (
                f"追踪 500 请求 `{req_id}` 的 3 跳故障链：先找网关日志拿到 `trace_id`，"
                f"再定位对应应用错误日志及被调用函数 `{callee['name']}` 的源码。"
            )
            group_id = f"code:trace:{req_id}:{trace_id}:{callee['name']}"
            if state == "high":
                gold_entries = [
                    (gw_chunk, req_id, f"网关请求 {req_id} 关联 {trace_id}"),
                    (app_chunk, trace_id, f"追踪 {trace_id} 调用 {callee['name']}"),
                    (callee_chunk, f"def {callee['name']}(", f"底层函数 {callee['name']} 位于 {callee['file']}"),
                ]
                missing_reason = None
                gold_ans = f"{req_id} -> {trace_id} -> {callee['file']}:{callee['name']} ({err_type})"
            elif state == "partial":
                if (idx // 4) % 2 == 0:
                    gold_entries = [
                        (gw_chunk, req_id, f"网关请求 {req_id} 关联 {trace_id}"),
                        (app_chunk, trace_id, f"追踪 {trace_id} 调用 {callee['name']}"),
                    ]
                else:
                    gold_entries = [
                        (gw_chunk, req_id, f"网关请求 {req_id} 关联 {trace_id}"),
                        (callee_chunk, f"def {callee['name']}(", f"底层函数 {callee['name']} 位于 {callee['file']}"),
                    ]
                missing_reason = "缺失异常源码或追踪日志"
                gold_ans = None
            else:
                gold_entries = []
                missing_reason = "未找到目标请求与错误链"
                gold_ans = None

            est = sum(estimate_tokens(g[0], modality="code_log") for g in gold_entries)
            for d_i in range(rng.randint(2, 3)):
                d_a, d_b = rng.choice(call_pairs)
                if d_a["name"] in exclude_names or d_b["name"] in exclude_names:
                    continue
                d_gw, d_app = _make_distractor_http_trace(d_a, d_b, seed_id=idx * 10 + d_i, rng=rng)
                distractor_items.append((False, d_gw, "", ""))
                distractor_items.append((False, d_app, "", ""))
                est += estimate_tokens(d_gw, modality="code_log") + estimate_tokens(d_app, modality="code_log")

        attempts = 0
        while est < target_len and attempts < 400:
            attempts += 1
            cand = rng.choice(funcs)
            if cand["name"] in exclude_names:
                continue
            chunk = f"=== FILE: {cand['file']} ===\n{cand['snippet']}\n"
            distractor_items.append((False, chunk, "", ""))
            est += estimate_tokens(chunk, modality="code_log")

        combined = list(distractor_items)
        for g_text, needle, fact in gold_entries:
            combined.insert(rng.randint(0, len(combined)), (True, g_text, needle, fact))

        raw_text, spans = _join_with_spans([c[1] for c in combined], sep="\n")
        gold_spans = [sp for (is_g, _, _, _), sp in zip(combined, spans) if is_g]
        fact_specs = [(needle, fact) for is_g, _, needle, fact in combined if is_g and needle]

        rec = _pack_record(
            sample_id=f"real_code_{len(records) + 1:05d}",
            group_id=group_id,
            source="real_ast_code_log_v5",
            modality="code_log",
            query=query,
            raw_text=raw_text,
            gold_spans=gold_spans,
            gold_markers=None,
            gold_state=state,
            fact_specs=fact_specs,
            gold_answer=gold_ans,
            missing_reason=missing_reason,
            mode=mode,
            schema_family=schema_family,
        )
        if rec is not None:
            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# 3. Shortcut-Free 3-State Multi-Hop `json_api` Builder (Unique Keys + Lookalikes)
# ---------------------------------------------------------------------------


def _build_json_schema_payload(
    schema_idx: int,
    idx: int,
    target_len: int,
    state: Relevance,
    rng: random.Random,
) -> tuple[str, str, str, dict[str, Any], list[str], dict[str, Any], str | None, str | None, list[tuple[str, str]]]:
    """Construct one 3-hop relational production JSON API/MCP tool-response payload."""
    def fresh_token(prefix: str, lo: int, hi: int, seen: set[str], sep: str = "-") -> str:
        val = f"{prefix}{sep}{rng.randint(lo, hi)}"
        while val in seen:
            val = f"{prefix}{sep}{rng.randint(lo, hi)}"
        seen.add(val)
        return val

    used_a: set[str] = set()
    used_b: set[str] = set()
    used_c: set[str] = set()
    arr1: list[dict[str, Any]] = []
    arr2: list[dict[str, Any]] = []
    arr3: list[dict[str, Any]] = []

    if schema_idx == 0:
        schema_family = "k8s_incident"
        inc_id = fresh_token("INC", 10000, 99999, used_a)
        svc_id = fresh_token(f"svc-{rng.choice(['checkout', 'ledger', 'auth', 'search', 'gateway'])}", 100, 999, used_b)
        pol_id = fresh_token("pol-rate", 100, 999, used_c)
        node_id = f"node-{rng.choice(['ap-east', 'eu-west', 'us-west'])}-{rng.randint(10, 99)}"
        exit_code = rng.choice([137, 139, 143])
        quota_mb = rng.choice([512, 1024, 2048])
        query = (
            f"追踪告警工单 `{inc_id}` 的 3 跳关联信息：先查它关联的 `service_id`，"
            f"再定位该服务所在 `node_id` 及退出码，最后查出对应 `policy_id` 的内存配额上限。"
        )
        group_id = f"json:k8s:{inc_id}:{svc_id}:{pol_id}"
        hop1 = {
            "incident_id": inc_id,
            "severity": "P1",
            "service_id": svc_id,
            "summary": "Latency spike & container restart loop",
        }
        hop2 = {
            "service_id": svc_id,
            "node_id": node_id,
            "policy_id": pol_id,
            "status": "CrashLoopBackOff",
            "last_exit_code": exit_code,
        }
        hop3 = {
            "policy_id": pol_id,
            "memory_limit_mb": quota_mb,
            "cpu_burst_cores": 2.0,
            "auto_evict": True,
        }
        envelope_head: dict[str, Any] = {"snapshot_version": "2026-12-21-v2"}
        k1, k2, k3 = "incidents", "services", "policies"
        est = estimate_tokens(json.dumps({**envelope_head, k1: [hop1], k2: [hop2], k3: [hop3]}, indent=2), modality="json_api")
        n_idx = 0
        while est < target_len:
            n_idx += 1
            da = fresh_token("INC", 10000, 99999, used_a)
            db = fresh_token(f"svc-{rng.choice(['checkout', 'ledger', 'auth', 'worker'])}", 100, 999, used_b)
            dc = fresh_token("pol-rate", 100, 999, used_c)
            lk = n_idx % 3 == 0
            f1 = {
                "incident_id": da,
                "severity": "P1" if lk else rng.choice(["P2", "P3"]),
                "service_id": db,
                "summary": "Latency spike & container restart loop" if lk else "Routine metric jitter within SLA budget",
            }
            f2 = {
                "service_id": db,
                "node_id": f"node-us-east-{n_idx % 30}",
                "policy_id": dc,
                "status": "CrashLoopBackOff" if lk else "Running",
                "last_exit_code": 137 if lk else 0,
            }
            f3 = {
                "policy_id": dc,
                "memory_limit_mb": rng.choice([256, 512, 1024, 2048, 4096]),
                "cpu_burst_cores": 2.0 if lk else 1.0,
                "auto_evict": lk,
            }
            arr1.append(f1)
            arr2.append(f2)
            arr3.append(f3)
            est += estimate_tokens(json.dumps([f1, f2, f3], indent=2), modality="json_api")
        m_high = [f'"{inc_id}"', f'"{svc_id}"', f'"{pol_id}"']
        m_part = [f'"{inc_id}"', f'"{svc_id}"']
        sg_high = {"known": {"service_id": svc_id, "node_id": node_id, "last_exit_code": exit_code, "policy_id": pol_id, "memory_limit_mb": quota_mb}, "unknown": []}
        sg_part = {"known": {"service_id": svc_id, "node_id": node_id, "last_exit_code": exit_code, "policy_id": pol_id}, "unknown": ["memory_limit_mb"]}
        sg_none = {"known": {}, "unknown": ["service_id", "node_id", "last_exit_code", "policy_id", "memory_limit_mb"]}
        miss_part, miss_none = "缺失关联策略配额记录", "未找到目标工单与策略"
        ans_high = f"{inc_id} -> {svc_id} -> {node_id} (exit={exit_code}) -> {pol_id} ({quota_mb}MB)"
        fact_specs = [
            (f'"{inc_id}"', f"工单 {inc_id} 关联服务 {svc_id}"),
            (f'"node_id": "{node_id}"', f"服务 {svc_id} 在 {node_id} 退出码 {exit_code}"),
            (f'"memory_limit_mb": {quota_mb}', f"策略 {pol_id} 内存上限 {quota_mb} MB"),
        ]

    elif schema_idx == 1:
        schema_family = "github_ci_mcp"
        pr_no = fresh_token("PR", 1000, 9999, used_a)
        run_id = fresh_token("run", 100000, 999999, used_b)
        job_id = fresh_token("job", 100000, 999999, used_c)
        head_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
        err_code = rng.choice(["ERR_LINT_402", "ERR_TYPE_219", "ERR_BUILD_503"])
        artifact_uri = f"s3://ci-artifacts/{run_id}/{job_id}.tar.gz"
        failed_step = rng.choice(["pytest-integration", "cargo-check", "tsc-strict"])
        query = (
            f"排查 PR `{pr_no}` 的 CI 失败链路：先查它触发的 `run_id`，"
            f"再定位失败的 `job_id` 与步骤，最后查出作业错误码 `error_code` 与产物地址 `artifact_uri`。"
        )
        group_id = f"json:gh:{pr_no}:{run_id}:{job_id}"
        hop1 = {
            "pr_number": pr_no,
            "head_sha": head_sha,
            "run_id": run_id,
            "check_conclusion": "failure",
            "author": rng.choice(["alice", "bob", "chen", "diana"]),
        }
        hop2 = {
            "run_id": run_id,
            "job_id": job_id,
            "runner_group": rng.choice(["ubuntu-24-xl", "linux-arm64"]),
            "conclusion": "failure",
            "failed_step": failed_step,
        }
        hop3 = {
            "job_id": job_id,
            "error_code": err_code,
            "artifact_uri": artifact_uri,
            "retry_budget_left": rng.choice([0, 1, 2]),
            "exit_status": 1,
        }
        envelope_head = {
            "tool": "github_actions_mcp",
            "repository": "acme/platform-core",
            "request_id": f"ghr-{idx:06d}",
            "rate_limit_remaining": rng.randint(120, 4800),
        }
        k1, k2, k3 = "pull_requests", "workflow_runs", "job_logs"
        est = estimate_tokens(json.dumps({**envelope_head, k1: [hop1], k2: [hop2], k3: [hop3]}, indent=2), modality="json_api")
        n_idx = 0
        while est < target_len:
            n_idx += 1
            da = fresh_token("PR", 1000, 9999, used_a)
            db = fresh_token("run", 100000, 999999, used_b)
            dc = fresh_token("job", 100000, 999999, used_c)
            lk = n_idx % 3 == 0
            f1 = {
                "pr_number": da,
                "head_sha": f"{rng.randint(0x1000000, 0xFFFFFFF):07x}",
                "run_id": db,
                "check_conclusion": "failure" if lk else "success",
                "author": rng.choice(["evan", "fiona", "gao"]),
            }
            f2 = {
                "run_id": db,
                "job_id": dc,
                "runner_group": "ubuntu-24-xl",
                "conclusion": "failure" if lk else "success",
                "failed_step": "pytest-integration" if lk else "none",
            }
            f3 = {
                "job_id": dc,
                "error_code": "ERR_BUILD_503" if lk else "OK",
                "artifact_uri": f"s3://ci-artifacts/{db}/{dc}.tar.gz",
                "retry_budget_left": 0 if lk else 3,
                "exit_status": 1 if lk else 0,
            }
            arr1.append(f1)
            arr2.append(f2)
            arr3.append(f3)
            est += estimate_tokens(json.dumps([f1, f2, f3], indent=2), modality="json_api")
        m_high = [f'"{pr_no}"', f'"{run_id}"', f'"{job_id}"']
        m_part = [f'"{pr_no}"', f'"{run_id}"']
        sg_high = {"known": {"run_id": run_id, "job_id": job_id, "failed_step": failed_step, "error_code": err_code, "artifact_uri": artifact_uri}, "unknown": []}
        sg_part = {"known": {"run_id": run_id, "job_id": job_id, "failed_step": failed_step}, "unknown": ["error_code", "artifact_uri"]}
        sg_none = {"known": {}, "unknown": ["run_id", "job_id", "failed_step", "error_code", "artifact_uri"]}
        miss_part, miss_none = "缺失作业错误详情记录", "未找到目标PR及构建日志"
        ans_high = f"{pr_no} -> {run_id} -> {job_id} ({err_code}, {artifact_uri})"
        fact_specs = [
            (f'"{pr_no}"', f"PR {pr_no} 关联 {run_id}"),
            (f'"{job_id}"', f"失败作业 {job_id} ({failed_step})"),
            (f'"{err_code}"', f"错误码 {err_code}"),
        ]

    elif schema_idx == 2:
        schema_family = "sql_query_trace"
        qry_id = fresh_token("QRY", 1000, 9999, used_a)
        tx_id = fresh_token("tx", 100000, 999999, used_b)
        tbl = fresh_token(f"public.{rng.choice(['orders', 'invoices', 'sessions', 'events'])}", 10, 99, used_c, sep="_")
        owner = f"svc-{rng.choice(['billing', 'checkout', 'audit', 'analytics'])}"
        dead_ratio = round(rng.uniform(0.18, 0.62), 2)
        bloat_mb = rng.choice([240, 580, 1120])
        dur_ms = rng.randint(4200, 18500)
        query = (
            f"诊断慢查询 `{qry_id}` 的 3 跳锁阻塞链路：先查关联的 `tx_id`，"
            f"再定位被锁的 `table_name` 与锁模式，最后查出表负责人 `owner_service` 与死元组率 `dead_tuple_ratio`。"
        )
        group_id = f"json:sql:{qry_id}:{tx_id}:{tbl}"
        hop1 = {
            "query_id": qry_id,
            "tx_id": tx_id,
            "duration_ms": dur_ms,
            "state": "blocked",
            "fingerprint": "UPDATE rows SET status=$1 WHERE id=$2",
        }
        hop2 = {
            "tx_id": tx_id,
            "blocking_pid": rng.randint(12000, 58000),
            "table_name": tbl,
            "lock_mode": "AccessExclusiveLock",
            "wait_event": "Lock",
        }
        hop3 = {
            "table_name": tbl,
            "owner_service": owner,
            "dead_tuple_ratio": dead_ratio,
            "autovacuum_enabled": False,
            "index_bloat_mb": bloat_mb,
        }
        envelope_head = {
            "tool": "pg_stat_inspect",
            "cluster": "pg-prod-usw2-01",
            "captured_at": "2026-12-21T11:30:00Z",
        }
        k1, k2, k3 = "slow_queries", "lock_waits", "table_stats"
        est = estimate_tokens(json.dumps({**envelope_head, k1: [hop1], k2: [hop2], k3: [hop3]}, indent=2), modality="json_api")
        n_idx = 0
        while est < target_len:
            n_idx += 1
            da = fresh_token("QRY", 1000, 9999, used_a)
            db = fresh_token("tx", 100000, 999999, used_b)
            dc = fresh_token("public.shard", 100, 999, used_c, sep="_")
            lk = n_idx % 3 == 0
            f1 = {
                "query_id": da,
                "tx_id": db,
                "duration_ms": rng.randint(5000, 19000) if lk else rng.randint(180, 900),
                "state": "blocked" if lk else "active",
                "fingerprint": "UPDATE rows SET status=$1 WHERE id=$2" if lk else "SELECT id FROM shard WHERE k=$1",
            }
            f2 = {
                "tx_id": db,
                "blocking_pid": rng.randint(12000, 58000) if lk else None,
                "table_name": dc,
                "lock_mode": "AccessExclusiveLock" if lk else "RowShareLock",
                "wait_event": "Lock" if lk else "ClientRead",
            }
            f3 = {
                "table_name": dc,
                "owner_service": f"svc-worker-{n_idx % 9}",
                "dead_tuple_ratio": 0.45 if lk else 0.03,
                "autovacuum_enabled": not lk,
                "index_bloat_mb": 900 if lk else 12,
            }
            arr1.append(f1)
            arr2.append(f2)
            arr3.append(f3)
            est += estimate_tokens(json.dumps([f1, f2, f3], indent=2), modality="json_api")
        m_high = [f'"{qry_id}"', f'"{tx_id}"', f'"{tbl}"']
        m_part = [f'"{qry_id}"', f'"{tx_id}"']
        sg_high = {"known": {"tx_id": tx_id, "table_name": tbl, "owner_service": owner, "dead_tuple_ratio": dead_ratio}, "unknown": []}
        sg_part = {"known": {"tx_id": tx_id, "table_name": tbl}, "unknown": ["owner_service", "dead_tuple_ratio"]}
        sg_none = {"known": {}, "unknown": ["tx_id", "table_name", "owner_service", "dead_tuple_ratio"]}
        miss_part, miss_none = "缺失目标表统计信息", "未找到目标慢查询记录"
        ans_high = f"{qry_id} -> {tx_id} -> {tbl} ({owner}, dead={dead_ratio})"
        fact_specs = [
            (f'"{qry_id}"', f"慢查询 {qry_id} 关联 {tx_id}"),
            (f'"{tbl}"', f"锁表 {tbl}"),
            (f'"{owner}"', f"表负责人 {owner} dead={dead_ratio}"),
        ]

    else:
        schema_family = "stripe_billing_api"
        chg_id = fresh_token("ch", 100000, 999999, used_a, sep="_")
        dsp_id = fresh_token("dp", 100000, 999999, used_b, sep="_")
        bat_id = fresh_token("bat", 100000, 999999, used_c, sep="_")
        acct = f"acct_{rng.randint(10000, 99999)}"
        hold_cents = rng.choice([12500, 48900, 99500])
        amt_cents = hold_cents
        net_code = rng.choice(["10.4", "13.1", "4837"])
        query = (
            f"核查争议交易 `{chg_id}` 的 3 跳资金冻结链：先查关联的 `dispute_id`，"
            f"再定位对应的结算批次 `batch_id`，最后查出冻结商户账户 `merchant_account` 与冻结金额 `hold_amount_cents`。"
        )
        group_id = f"json:stripe:{chg_id}:{dsp_id}:{bat_id}"
        hop1 = {
            "charge_id": chg_id,
            "invoice_id": f"in_{rng.randint(10000, 99999)}",
            "dispute_id": dsp_id,
            "amount_cents": amt_cents,
            "status": "disputed",
            "currency": "usd",
        }
        hop2 = {
            "dispute_id": dsp_id,
            "batch_id": bat_id,
            "reason": "fraudulent",
            "network_code": net_code,
            "evidence_due_ts": "2026-12-28T23:59:59Z",
        }
        hop3 = {
            "batch_id": bat_id,
            "merchant_account": acct,
            "hold_amount_cents": hold_cents,
            "payout_frozen": True,
            "risk_tier": "high",
        }
        envelope_head = {
            "api_version": "2026-10-01",
            "livemode": True,
            "request_id": f"req_{idx:06d}",
        }
        k1, k2, k3 = "charges", "disputes", "settlement_batches"
        est = estimate_tokens(json.dumps({**envelope_head, k1: [hop1], k2: [hop2], k3: [hop3]}, indent=2), modality="json_api")
        n_idx = 0
        while est < target_len:
            n_idx += 1
            da = fresh_token("ch", 100000, 999999, used_a, sep="_")
            db = fresh_token("dp", 100000, 999999, used_b, sep="_")
            dc = fresh_token("bat", 100000, 999999, used_c, sep="_")
            lk = n_idx % 3 == 0
            f1 = {
                "charge_id": da,
                "invoice_id": f"in_{rng.randint(10000, 99999)}",
                "dispute_id": db,
                "amount_cents": rng.choice([8900, 24000, 61000]),
                "status": "disputed" if lk else "succeeded",
                "currency": "usd",
            }
            f2 = {
                "dispute_id": db,
                "batch_id": dc,
                "reason": "fraudulent" if lk else "duplicate",
                "network_code": "10.4" if lk else "12.6",
                "evidence_due_ts": "2026-12-29T23:59:59Z",
            }
            f3 = {
                "batch_id": dc,
                "merchant_account": f"acct_{rng.randint(10000, 99999)}",
                "hold_amount_cents": 45000 if lk else 0,
                "payout_frozen": lk,
                "risk_tier": "high" if lk else "low",
            }
            arr1.append(f1)
            arr2.append(f2)
            arr3.append(f3)
            est += estimate_tokens(json.dumps([f1, f2, f3], indent=2), modality="json_api")
        m_high = [f'"{chg_id}"', f'"{dsp_id}"', f'"{bat_id}"']
        m_part = [f'"{chg_id}"', f'"{dsp_id}"']
        sg_high = {"known": {"dispute_id": dsp_id, "batch_id": bat_id, "merchant_account": acct, "hold_amount_cents": hold_cents}, "unknown": []}
        sg_part = {"known": {"dispute_id": dsp_id, "batch_id": bat_id}, "unknown": ["merchant_account", "hold_amount_cents"]}
        sg_none = {"known": {}, "unknown": ["dispute_id", "batch_id", "merchant_account", "hold_amount_cents"]}
        miss_part, miss_none = "缺失结算批次冻结记录", "未找到目标交易与争议记录"
        ans_high = f"{chg_id} -> {dsp_id} -> {bat_id} ({acct}, hold={hold_cents})"
        fact_specs = [
            (f'"{chg_id}"', f"交易 {chg_id} 关联 {dsp_id}"),
            (f'"{bat_id}"', f"争议 {dsp_id} 批次 {bat_id}"),
            (f'"{acct}"', f"冻结账户 {acct} {hold_cents}分"),
        ]

    if state == "high":
        arr1.insert(rng.randint(0, len(arr1)), hop1)
        arr2.insert(rng.randint(0, len(arr2)), hop2)
        arr3.insert(rng.randint(0, len(arr3)), hop3)
        gold_markers = m_high
        structured_gold = sg_high
        missing_reason: str | None = None
        gold_ans: str | None = ans_high
    elif state == "partial":
        arr1.insert(rng.randint(0, len(arr1)), hop1)
        arr2.insert(rng.randint(0, len(arr2)), hop2)
        gold_markers = m_part
        structured_gold = sg_part
        missing_reason = miss_part
        gold_ans = None
    else:
        gold_markers = []
        structured_gold = sg_none
        missing_reason = miss_none
        gold_ans = None

    payload = {**envelope_head, k1: arr1, k2: arr2, k3: arr3}
    return schema_family, query, group_id, payload, gold_markers, structured_gold, missing_reason, gold_ans, fact_specs


def build_multihop_json_samples(
    num_samples: int,
    lengths: list[int],
    negative_ratio: float,
    rng: random.Random,
    partial_ratio: float = 0.20,
    mode: PromptMode = "pure_pointer",
) -> list[dict[str, Any]]:
    """Build 3-state, shortcut-free 3-hop relational JSON payloads across 4 production schemas."""
    records: list[dict[str, Any]] = []

    for idx in range(num_samples * 3):
        if len(records) >= num_samples:
            break
        target_len = lengths[idx % len(lengths)]
        state = _choose_state(rng, negative_ratio=negative_ratio, partial_ratio=partial_ratio)
        (
            schema_family,
            query,
            group_id,
            payload,
            gold_markers,
            structured_gold,
            missing_reason,
            gold_ans,
            fact_specs,
        ) = _build_json_schema_payload(idx % 4, idx, target_len, state, rng)
        raw_text = json.dumps(payload, ensure_ascii=False, indent=2)

        rec = _pack_record(
            sample_id=f"multihop_json_{len(records) + 1:05d}",
            group_id=group_id,
            source="multihop_json_api_v5",
            modality="json_api",
            query=query,
            raw_text=raw_text,
            gold_spans=None,
            gold_markers=gold_markers,
            gold_state=state,
            fact_specs=fact_specs,
            gold_answer=gold_ans,
            missing_reason=missing_reason,
            mode=mode,
            structured_gold=structured_gold,
            schema_family=schema_family,
        )
        if rec is not None:
            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# 4. Shortcut-Free 3/4-Hop Cross-Block Chain `web_doc` Builder (RFC / Infra)
# ---------------------------------------------------------------------------


_CHAIN_FILLER_SECTIONS = [
    "Operational runbooks require quarterly failover drills, checksum audits, and rolling canary gates across regions.",
    "Capacity planners monitor tail latency budgets, saturation alarms, and burst queue depths during peak traffic.",
    "Release engineers verify schema backward compatibility, signed artifact digests, and staged rollback checklists.",
    "Security reviews track mutual TLS rotation windows, least-privilege IAM roles, and secret vault expiration alerts.",
]


def _make_chain_docs(
    hops: int,
    svc: str,
    cluster: str,
    spec: str,
    team: str,
    region: str,
    tier: str,
    limit_rps: int,
    pager: str,
) -> list[tuple[str, str]]:
    """Return `(title_tag, markdown_section)` for a 3-hop or 4-hop service architecture chain."""
    docs = [
        (
            f"Service Profile: {svc}",
            (
                f"### Service Profile: {svc}\n\n"
                f"Service `{svc}` handles {tier} traffic and is bound to cluster `{cluster}` for primary execution.\n\n"
            ),
        ),
        (
            f"Cluster Binding: {cluster}",
            (
                f"### Cluster Binding: {cluster}\n\n"
                f"Cluster `{cluster}` operates in region `{region}` and enforces policy spec `{spec}` on ingress workloads.\n\n"
            ),
        ),
        (
            f"Policy Spec: {spec}",
            (
                f"### Policy Spec: {spec}\n\n"
                f"Policy spec `{spec}` caps steady throughput at {limit_rps} RPS and routes escalations to owner group `{team}`.\n\n"
            ),
        ),
    ]
    if hops >= 4:
        docs.append(
            (
                f"Owner Directory: {team}",
                (
                    f"### Owner Directory: {team}\n\n"
                    f"Owner group `{team}` maintains escalation alias `{pager}` with 24x7 rotation coverage.\n\n"
                ),
            )
        )
    return docs


def build_multihop_chain_web_samples(
    num_samples: int,
    lengths: list[int],
    negative_ratio: float,
    rng: random.Random,
    partial_ratio: float = 0.28,
    mode: PromptMode = "pure_pointer",
) -> list[dict[str, Any]]:
    """Build 3-state, shortcut-free 3-hop and 4-hop cross-block reference chains in `web_doc`."""
    records: list[dict[str, Any]] = []
    domains = ["edge", "ingest", "billing", "catalog", "search", "ledger", "notify", "stream"]
    regions = ["ap-east-1", "eu-west-2", "us-west-2", "us-central-1", "ap-south-1"]
    tiers = ["tier-0", "tier-1", "core-api"]

    for idx in range(num_samples * 3):
        if len(records) >= num_samples:
            break
        target_len = lengths[idx % len(lengths)]
        state = _choose_state(rng, negative_ratio=negative_ratio, partial_ratio=partial_ratio)
        hops = 4 if (idx % 2 == 0) else 3

        used_ids: set[str] = set()

        def fresh(prefix: str, lo: int, hi: int, seen: set[str] = used_ids) -> str:
            val = f"{prefix}-{rng.randint(lo, hi)}"
            while val in seen:
                val = f"{prefix}-{rng.randint(lo, hi)}"
            seen.add(val)
            return val

        svc = fresh(rng.choice(domains), 100, 999)
        cluster = fresh("cl", 100, 999)
        spec = fresh("pol", 100, 999)
        team = fresh("team", 10, 99)
        region = rng.choice(regions)
        tier = rng.choice(tiers)
        limit_rps = rng.choice([500, 1200, 2400, 4800])
        pager = f"oncall-{team}@infra.internal"

        chain_docs = _make_chain_docs(hops, svc, cluster, spec, team, region, tier, limit_rps, pager)
        if hops == 4:
            query = (
                f"追踪服务 `{svc}` 的 4 跳依赖链：找出它绑定的集群、集群执行的策略规范、"
                f"策略对应的负责团队，以及该团队的值班升级邮箱（保留全部相关文档块）。"
            )
            gold_ans: str | None = f"{svc} -> {cluster} -> {spec} -> {team} ({pager})"
        else:
            query = (
                f"追踪服务 `{svc}` 的 3 跳依赖链：找出它绑定的集群、集群执行的策略规范，"
                f"以及该策略的稳态 RPS 上限与负责团队（保留全部相关文档块）。"
            )
            gold_ans = f"{svc} -> {cluster} -> {spec} ({limit_rps} RPS, {team})"

        if state == "high":
            chosen_gold = list(chain_docs)
            missing_reason = None
        elif state == "partial":
            keep_n = rng.randint(1, hops - 1)
            chosen_gold = list(chain_docs[:keep_n])
            missing_reason = "缺失后续关联跳点文档"
            gold_ans = None
        else:
            chosen_gold = []
            missing_reason = "未找到目标关联链文档"
            gold_ans = None

        items: list[tuple[bool, str, str]] = []
        est = sum(estimate_tokens(text, modality="web_doc") for _, text in chosen_gold)

        # Inject lookalike 3-4 hop distractor chains + filler paragraphs so lexical shortcuts fail
        d_count = 0
        while est < target_len:
            d_count += 1
            if d_count % 2 == 1:
                d_svc = fresh(rng.choice(domains), 100, 999)
                d_cl = fresh("cl", 100, 999)
                d_sp = fresh("pol", 100, 999)
                d_tm = fresh("team", 10, 99)
                d_docs = _make_chain_docs(
                    hops, d_svc, d_cl, d_sp, d_tm,
                    rng.choice(regions), tier, rng.choice([500, 1200, 2400]),
                    f"oncall-{d_tm}@infra.internal",
                )
                for _, d_text in d_docs:
                    items.append((False, "", d_text))
                    est += estimate_tokens(d_text, modality="web_doc")
            else:
                filler = f"### Ops Note {d_count:02d}\n\n{rng.choice(_CHAIN_FILLER_SECTIONS)}\n\n"
                items.append((False, "", filler))
                est += estimate_tokens(filler, modality="web_doc")

        for title, doc_text in chosen_gold:
            items.insert(rng.randint(0, len(items)), (True, title, doc_text))

        raw_text, spans = _join_with_spans([it[2] for it in items], sep="")
        gold_spans = [sp for (is_g, _, _), sp in zip(items, spans) if is_g]
        fact_specs = [(f"### {title}", f"包含跳点文档 {title}") for _, title, _ in items if title]

        rec = _pack_record(
            sample_id=f"chain_web_{len(records) + 1:05d}",
            group_id=f"chain:{svc}:{cluster}:{spec}",
            source="multihop_chain_web_v4",
            modality="web_doc",
            query=query,
            raw_text=raw_text,
            gold_spans=gold_spans,
            gold_markers=None,
            gold_state=state,
            fact_specs=fact_specs,
            gold_answer=gold_ans,
            missing_reason=missing_reason,
            mode=mode,
        )
        if rec is not None:
            records.append(rec)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 3-state, shortcut-free real dataset for Ling-Compress."
    )
    parser.add_argument("--mode", choices=["pure_pointer", "hybrid"], default="pure_pointer")
    parser.add_argument("--num-web", type=int, default=200)
    parser.add_argument("--num-code", type=int, default=200)
    parser.add_argument("--num-json", type=int, default=200)
    parser.add_argument("--num-chain", type=int, default=0)
    parser.add_argument("--skip-hf-web", action="store_true")
    parser.add_argument("--code-repos", type=Path, nargs="*", default=[])
    parser.add_argument("--length-schedule", type=str, default="3000,6000,12000")
    parser.add_argument("--negative-ratio", type=float, default=0.20)
    parser.add_argument("--partial-ratio", type=float, default=0.20)
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="*",
        default=[],
        help="Held-out benchmark JSONLs whose queries must be strictly excluded (fails if missing).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("data/processed/real_multihop_v2.jsonl"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    lengths = [int(x.strip()) for x in args.length_schedule.split(",") if x.strip()]
    excluded = load_excluded_queries(args.exclude_jsonl, strict=True)

    all_records: list[dict[str, Any]] = []
    if not args.skip_hf_web and args.num_web > 0:
        web_recs = build_hotpotqa_web_samples(
            num_samples=args.num_web,
            lengths=lengths,
            negative_ratio=args.negative_ratio,
            partial_ratio=args.partial_ratio,
            excluded_queries=excluded,
            rng=rng,
            mode=args.mode,
        )
        all_records.extend(web_recs)
        print(f"Built {len(web_recs)} real HotpotQA 3-state web_doc samples")

    if args.num_code > 0:
        stdlib_dir = Path(sysconfig.get_path("stdlib"))
        repos = (
            list(args.code_repos)
            if args.code_repos
            else [Path("src"), stdlib_dir / "http", stdlib_dir / "json", stdlib_dir / "urllib", stdlib_dir / "email"]
        )
        code_recs = build_real_code_log_samples(
            num_samples=args.num_code,
            lengths=lengths,
            negative_ratio=args.negative_ratio,
            partial_ratio=args.partial_ratio,
            repo_roots=repos,
            rng=rng,
            mode=args.mode,
        )
        all_records.extend(code_recs)
        print(f"Built {len(code_recs)} real AST 3-state code_log samples")

    if args.num_json > 0:
        json_recs = build_multihop_json_samples(
            num_samples=args.num_json,
            lengths=lengths,
            negative_ratio=args.negative_ratio,
            partial_ratio=args.partial_ratio,
            rng=rng,
            mode=args.mode,
        )
        all_records.extend(json_recs)
        print(f"Built {len(json_recs)} 3-state shortcut-free json_api samples")

    if args.num_chain > 0:
        chain_recs = build_multihop_chain_web_samples(
            num_samples=args.num_chain,
            lengths=lengths,
            negative_ratio=args.negative_ratio,
            partial_ratio=args.partial_ratio,
            rng=rng,
            mode=args.mode,
        )
        all_records.extend(chain_recs)
        print(f"Built {len(chain_recs)} 3/4-hop cross-block chain web_doc samples")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    from collections import Counter

    state_counts = dict(Counter(r["gold_state"] for r in all_records))
    print(f"Saved {len(all_records)} records ({state_counts}) to {args.output}")


if __name__ == "__main__":
    main()
