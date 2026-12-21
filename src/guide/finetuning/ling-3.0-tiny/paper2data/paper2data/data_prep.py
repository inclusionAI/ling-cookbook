"""Data loading, strict paper-level splitting, length-aware chunking, and dataset generation."""

from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from paper2data.evaluator import extract_gold_aliases, normalize_gold_record
from paper2data.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    build_user_prompt,
    format_target_json,
)
from paper2data.scanner import (
    Candidate,
    annotate_table_with_candidates,
    candidates_from_mltables,
    compute_table_hash,
    group_candidates,
    scan_latex_numeric_candidates,
)

DATASET_VERSION = "mltables@66e610d937e4dfbd4c553410596c3ae8af556a90"
FROZEN_VAL_PAPERS = frozenset({"2211.05739", "2211.05770"})


def base_paper_id(table_id: str) -> str:
    raw_pid = table_id.split("_table")[0]
    return re.sub(r"v\d+$", "", raw_pid)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_split_mltables(raw_dir: Path) -> Dict[str, Any]:
    """Load pinned MLTables JSONs and produce strictly paper-isolated train/val/test splits."""
    raw_files = {}
    raw_hashes = {}
    for split in ("train", "dev", "test"):
        fp = raw_dir / f"{split}.json"
        if not fp.exists():
            raise FileNotFoundError(f"Missing MLTables raw file: {fp}")
        raw_hashes[f"{split}.json"] = file_sha256(fp)
        raw_files[split] = json.loads(fp.read_text(encoding="utf-8"))

    # Merge original train + dev (since all 4 dev papers appear in train)
    merged_train_dev: Dict[str, Any] = {}
    for src in ("train", "dev"):
        for tid, item in raw_files[src].items():
            if tid in merged_train_dev:
                raise ValueError(f"Duplicate table_id across train and dev: {tid}")
            merged_train_dev[tid] = item

    splits: Dict[str, Dict[str, Any]] = {"train": {}, "val": {}, "test": {}}
    for tid, item in sorted(merged_train_dev.items()):
        pid = base_paper_id(tid)
        if pid in FROZEN_VAL_PAPERS:
            splits["val"][tid] = item
        else:
            splits["train"][tid] = item

    for tid, item in sorted(raw_files["test"].items()):
        splits["test"][tid] = item

    # Strict paper-level isolation assertions
    split_papers = {s: sorted({base_paper_id(tid) for tid in tbls}) for s, tbls in splits.items()}
    assert not (set(split_papers["train"]) & set(split_papers["val"])), "Train/Val paper overlap!"
    assert not (set(split_papers["train"]) & set(split_papers["test"])), "Train/Test paper overlap!"
    assert not (set(split_papers["val"]) & set(split_papers["test"])), "Val/Test paper overlap!"

    # Check table_code hash overlaps across splits
    split_table_hashes = {
        s: {compute_table_hash(t["table_code"]): tid for tid, t in tbls.items()}
        for s, tbls in splits.items()
    }
    hash_overlaps = {
        "train_val": len(set(split_table_hashes["train"]) & set(split_table_hashes["val"])),
        "train_test": len(set(split_table_hashes["train"]) & set(split_table_hashes["test"])),
        "val_test": len(set(split_table_hashes["val"]) & set(split_table_hashes["test"])),
    }

    return {
        "dataset_version": DATASET_VERSION,
        "raw_sha256": raw_hashes,
        "splits": splits,
        "split_papers": split_papers,
        "hash_overlaps": hash_overlaps,
    }


def _extract_caption_block(table_code: str) -> str:
    m = re.search(r"\\caption\s*(?:\[[^\]]*\])?\s*\{", table_code)
    if not m:
        return ""
    # Balanced brace scan for caption
    depth = 0
    start = m.start()
    i = m.end() - 1
    while i < len(table_code):
        ch = table_code[i]
        if ch == "\\" and i + 1 < len(table_code):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return table_code[start : i + 1]
        i += 1
    return ""


def _slice_table_by_rows(
    annotated_table: str,
    target_ids: Sequence[str],
    max_chars: int,
) -> Tuple[str, bool]:
    """Keep table header + caption + row window covering all target `[[Nxxx]]` markers.

    Returns: (chunked_table, all_targets_preserved)
    """
    lines = annotated_table.splitlines()
    # Identify header boundary: up to first \midrule or \hline after \begin{tabular}
    header_end = 0
    seen_tabular = False
    for idx, line in enumerate(lines):
        if r"\begin{tabular" in line:
            seen_tabular = True
        if seen_tabular and (r"\midrule" in line or r"\hline" in line):
            header_end = idx + 1
            if idx >= 2:
                break
    if header_end == 0:
        header_end = min(6, len(lines))

    target_line_idxs = [
        idx
        for idx, line in enumerate(lines)
        if any(f"[[{tid}]]" in line for tid in target_ids)
    ]
    if not target_line_idxs:
        return annotated_table[:max_chars], False

    lo = min(target_line_idxs)
    hi = max(target_line_idxs)

    # Expand context rows symmetrically around [lo, hi] while within max_chars
    header_lines = lines[:header_end]
    caption = _extract_caption_block(annotated_table)
    caption_line = [caption] if (caption and caption not in "\n".join(header_lines)) else []

    body_lo = max(header_end, lo)
    body_hi = max(header_end, hi)

    def _assemble(b_lo: int, b_hi: int) -> str:
        parts = list(header_lines)
        if b_lo > header_end:
            parts.append("% ... rows omitted ...")
        parts.extend(lines[b_lo : b_hi + 1])
        if b_hi + 1 < len(lines):
            parts.append("% ... rows omitted ...")
        if caption_line:
            parts.extend(caption_line)
        return "\n".join(parts)

    best = _assemble(body_lo, body_hi)
    # Expand outwards while fitting in max_chars
    step_lo, step_hi = body_lo, body_hi
    while len(best) < max_chars:
        expanded = False
        if step_lo > header_end:
            cand = _assemble(step_lo - 1, step_hi)
            if len(cand) <= max_chars:
                step_lo -= 1
                best = cand
                expanded = True
        if step_hi + 1 < len(lines):
            cand = _assemble(step_lo, step_hi + 1)
            if len(cand) <= max_chars:
                step_hi += 1
                best = cand
                expanded = True
        if not expanded:
            break

    all_ok = all(f"[[{tid}]]" in best for tid in target_ids)
    return best, all_ok


_CTX_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
        "has", "had", "our", "all", "not", "can", "use", "used", "using", "table", "tabular",
        "toprule", "midrule", "bottomrule", "centering", "textbf", "textit", "multicolumn",
        "multirow", "begin", "end", "hline", "cline", "cmidrule", "caption", "label", "resizebox",
        "textwidth", "small", "large", "vspace", "hspace", "textcolor", "rgb", "model", "models",
        "method", "methods", "results", "result", "data", "dataset", "datasets", "metric",
    }
)

_EXPERIMENT_ANCHOR_RE = re.compile(
    r"\b(?:dataset|benchmark|evaluat\w*|metric|accuracy|backbone|architecture|model|"
    r"baseline|trained\s+on|test\s+set|tested\s+on|report\w*|performance|score|"
    r"f1|fid|bleu|rouge|wer|ppl|perplexity|miou|iou|ap|auc|auroc|top-1|top-5)\b",
    re.IGNORECASE,
)


def _extract_table_anchor_tokens(table_code: str) -> Tuple[Optional[str], set]:
    """Extract optional \\label key and distinctive identifier tokens from table_code."""
    lbl_m = re.search(r"\\label\s*\{([^}]+)\}", table_code)
    label_key = lbl_m.group(1).strip() if lbl_m else None
    # Strip LaTeX commands like \textbf, \multicolumn
    plain = re.sub(r"\\[A-Za-z]+\*?", " ", table_code)
    tokens = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-_]{2,}", plain):
        low = tok.lower()
        if low in _CTX_STOPWORDS:
            continue
        # Keep distinctive tokens (contains uppercase, digit, hyphen, or length >= 4)
        if len(tok) >= 4 or any(c.isupper() or c.isdigit() or c in "-_" for c in tok):
            tokens.add(low)
    return label_key, tokens


def select_relevant_context(
    table_code: str,
    context_text: str,
    count_tokens_fn: Callable[[str], int],
    max_ctx_tokens: int,
) -> str:
    """Table-anchored sentence selector: keeps full context if it fits, otherwise selects
    highest-relevance sentences mentioning the table, its headers/models, or experimental setup,
    preserving original document order.
    """
    if not context_text or max_ctx_tokens <= 0:
        return ""
    if count_tokens_fn(context_text) <= max_ctx_tokens:
        return context_text.strip()

    # Split into clean sentences while merging tiny fragments
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", context_text.strip())
    sentences: List[str] = []
    buf = ""
    for p in raw_parts:
        p = p.strip()
        if not p:
            continue
        if buf:
            buf = buf + " " + p
        else:
            buf = p
        if len(buf) >= 50:
            sentences.append(buf)
            buf = ""
    if buf:
        if sentences:
            sentences[-1] = sentences[-1] + " " + buf
        else:
            sentences.append(buf)

    if not sentences:
        return ""

    label_key, anchor_tokens = _extract_table_anchor_tokens(table_code)
    scored: List[Tuple[float, int, int, str]] = []
    for idx, sent in enumerate(sentences):
        low = sent.lower()
        score = 0.0
        if label_key and label_key.lower() in low:
            score += 10.0
        if re.search(r"\b(?:table|tab\.?)\s*\d*|\b\\ref\b", low):
            score += 6.0
        sent_words = set(re.findall(r"[A-Za-z][A-Za-z0-9\-_]{2,}", low))
        overlap = len(sent_words & anchor_tokens)
        score += min(15.0, overlap * 2.5)
        exp_hits = len(_EXPERIMENT_ANCHOR_RE.findall(sent))
        score += min(8.0, exp_hits * 2.0)
        if idx < 2:
            score += 1.5
        toks = count_tokens_fn(sent)
        scored.append((score, idx, toks, sent))

    # Greedily select top-scoring sentences that fit within max_ctx_tokens
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_idxs: List[int] = []
    used = 0
    for score, idx, toks, sent in scored:
        overhead = 3 if chosen_idxs else 0
        if used + toks + overhead <= max_ctx_tokens:
            chosen_idxs.append(idx)
            used += toks + overhead

    if not chosen_idxs:
        # Fallback: truncate highest-scoring sentence to fit
        best_sent = scored[0][3]
        lo, hi = 0, len(best_sent)
        best_sub = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = best_sent[:mid].rstrip()
            if count_tokens_fn(cand) <= max_ctx_tokens:
                best_sub = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best_sub

    chosen_idxs.sort()
    out_parts: List[str] = []
    prev_idx = -1
    for idx in chosen_idxs:
        if prev_idx != -1 and idx > prev_idx + 1:
            out_parts.append("...")
        out_parts.append(sentences[idx])
        prev_idx = idx
    return " ".join(out_parts)


def compact_prompt_table(annotated_table: str) -> str:
    """Collapse redundant horizontal alignment spaces in the prompt copy ONLY.

    Original `table_code` and `char_span` offsets are NEVER modified; this simply removes
    20-40 char LaTeX visual-padding runs so 30-40% more table & context fit inside 2048 tokens.
    """
    lines = []
    for line in annotated_table.splitlines():
        s = re.sub(r"[ \t]{2,}", " ", line).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def build_budgeted_inputs(
    table_code: str,
    context_text: str,
    target_candidates: Sequence[Candidate],
    count_tokens_fn: Callable[[str], int],
    max_user_tokens: int = 1350,
    anchored_context: bool = True,
    compact_ws: bool = True,
) -> Tuple[str, str, bool, bool]:
    """Fit annotated table + context excerpt within `max_user_tokens`.

    Priority per v0.2 Section 4.2 + v2 enhancement:
    1. Keep full annotated table and full context if within budget.
    2. Keep full annotated table and select highest-relevance context sentences within budget.
    3. If annotated table alone exceeds budget, reserve a compact context budget (~220 tokens
       when context exists) and chunk table rows while repeating header & caption.
       Verify all target markers survive; otherwise flag `overflow_failed=True`.

    Returns: (annotated_table_used, context_used, was_chunked, overflow_failed)
    """
    annotated = annotate_table_with_candidates(table_code, target_candidates)
    if compact_ws:
        annotated = compact_prompt_table(annotated)
    target_ids = [c.evidence_id for c in target_candidates]

    full_prompt = build_user_prompt(annotated, target_candidates, context_text)
    if count_tokens_fn(full_prompt) <= max_user_tokens:
        return annotated, context_text, False, False

    # Try keeping full table and selecting anchored context within remaining budget
    no_ctx_prompt = build_user_prompt(annotated, target_candidates, "")
    no_ctx_toks = count_tokens_fn(no_ctx_prompt)
    if no_ctx_toks <= max_user_tokens:
        if not context_text:
            return annotated, "", False, False
        rem_budget = max_user_tokens - no_ctx_toks - 12  # reserve header "Relevant Paper Excerpt:\n"
        if rem_budget <= 20:
            return annotated, "", False, False
        if anchored_context:
            best_ctx = select_relevant_context(table_code, context_text, count_tokens_fn, rem_budget)
            # Final safety trim if overhead pushed slightly over
            while best_ctx and count_tokens_fn(build_user_prompt(annotated, target_candidates, best_ctx)) > max_user_tokens:
                best_ctx = best_ctx[: int(len(best_ctx) * 0.9)].rstrip()
            return annotated, best_ctx, False, False
        lo, hi = 0, len(context_text)
        best_ctx = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            cand_ctx = context_text[:mid].rstrip()
            if count_tokens_fn(build_user_prompt(annotated, target_candidates, cand_ctx)) <= max_user_tokens:
                best_ctx = cand_ctx
                lo = mid + 1
            else:
                hi = mid - 1
        return annotated, best_ctx, False, False

    # Table itself exceeds budget -> reserve a small anchored context snippet so model/dataset info survives!
    ctx_reserve = min(220, max_user_tokens // 6) if (context_text and anchored_context) else 0
    ctx_snippet = (
        select_relevant_context(table_code, context_text, count_tokens_fn, ctx_reserve)
        if ctx_reserve > 0
        else ""
    )
    table_budget = max_user_tokens - (count_tokens_fn(ctx_snippet) + 16 if ctx_snippet else 0)

    est_chars = int(len(annotated) * (table_budget / max(no_ctx_toks, 1)) * 0.90)
    est_chars = max(400, est_chars)
    chunked, all_ok = _slice_table_by_rows(annotated, target_ids, est_chars)
    while count_tokens_fn(build_user_prompt(chunked, target_candidates, ctx_snippet)) > max_user_tokens and est_chars > 300:
        est_chars = int(est_chars * 0.85)
        chunked, all_ok = _slice_table_by_rows(annotated, target_ids, est_chars)

    still_over = count_tokens_fn(build_user_prompt(chunked, target_candidates, ctx_snippet)) > max_user_tokens
    if still_over and ctx_snippet:
        ctx_snippet = ""
        still_over = count_tokens_fn(build_user_prompt(chunked, target_candidates, "")) > max_user_tokens
    overflow_failed = (not all_ok) or still_over
    return chunked, ctx_snippet, True, overflow_failed


def canonical_training_field(raw_field: Any) -> Optional[str]:
    """Pick first non-placeholder alias for canonical SFT target, or None if missing."""
    aliases, allows_null = extract_gold_aliases(raw_field)
    if aliases:
        # Preserve original casing from raw_field for the first non-placeholder item
        items = raw_field if isinstance(raw_field, list) else [raw_field]
        for it in items:
            if it is None:
                continue
            s = re.sub(r"\s+", " ", str(it)).strip()
            if s and s.lower() != "xx" and s.lower() not in ("none", "null", "n/a", "na"):
                return s
    return None


def build_split_requests(
    tables: Dict[str, Any],
    mode: str,
    count_tokens_fn: Callable[[str], int],
    max_user_tokens: int = 1350,
    group_size: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build per-group requests and coverage statistics for a split in 'fixed' or 'auto_scan' mode."""
    assert mode in ("fixed", "auto_scan")
    requests: List[Dict[str, Any]] = []

    total_tables = len(tables)
    zero_cand_tables = 0
    total_candidates = 0
    total_gold_results = 0
    hit_gold_results = 0
    overlap_with_fixed = 0
    total_fixed_cands = 0
    chunked_requests = 0
    overflow_failed_requests = 0
    negative_groups = 0

    for tid, t in sorted(tables.items()):
        pid = base_paper_id(tid)
        table_code = t["table_code"]
        context_text = t.get("text_chunk_selected") or ""
        table_hash = compute_table_hash(table_code)

        fixed_cands = candidates_from_mltables(t.get("table_numeric_cells", []), table_code)
        total_fixed_cands += len(fixed_cands)

        if mode == "fixed":
            cands = fixed_cands
        else:
            cands = scan_latex_numeric_candidates(table_code)

        fixed_span_set = {c.char_span for c in fixed_cands}
        cand_span_set = {c.char_span for c in cands}
        overlap_with_fixed += len(fixed_span_set & cand_span_set)

        if len(cands) == 0:
            zero_cand_tables += 1
        total_candidates += len(cands)

        # Map gold Results by exact char_span
        gold_results = [g for g in t.get("cell_list_gold", []) if g.get("type") == "Result"]
        total_gold_results += len(gold_results)
        gold_by_span: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for g in gold_results:
            sp = (int(g["char_index"][0]), int(g["char_index"][1]))
            gold_by_span[sp] = g
            if sp in cand_span_set:
                hit_gold_results += 1

        groups = group_candidates(cands, group_size=group_size)
        for g_idx, grp in enumerate(groups):
            ann_table, ctx_used, was_chunked, overflow_failed = build_budgeted_inputs(
                table_code=table_code,
                context_text=context_text,
                target_candidates=grp,
                count_tokens_fn=count_tokens_fn,
                max_user_tokens=max_user_tokens,
            )
            if was_chunked:
                chunked_requests += 1
            if overflow_failed:
                overflow_failed_requests += 1

            # Build canonical training targets for candidates in this group that are Results
            target_records = []
            for c in grp:
                g = gold_by_span.get(c.char_span)
                if g is not None:
                    target_records.append(
                        {
                            "model": canonical_training_field(g.get("model")),
                            "test_dataset": canonical_training_field(g.get("test data/set")),
                            "metric": canonical_training_field(g.get("metric")),
                            "evidence_id": c.evidence_id,
                        }
                    )
            is_neg = len(target_records) == 0
            if is_neg:
                negative_groups += 1

            user_prompt = build_user_prompt(ann_table, grp, ctx_used)
            assistant_target = format_target_json(target_records)

            requests.append(
                {
                    "request_id": f"{tid}__g{g_idx:03d}",
                    "paper_id": pid,
                    "table_id": tid,
                    "table_hash": table_hash,
                    "group_index": g_idx,
                    "mode": mode,
                    "target_candidates": [c.to_dict() for c in grp],
                    "is_negative_group": is_neg,
                    "n_gold_in_group": len(target_records),
                    "was_chunked": was_chunked,
                    "overflow_failed": overflow_failed,
                    "user_prompt": user_prompt,
                    "assistant_target": assistant_target,
                }
            )

    stats = {
        "mode": mode,
        "tables": total_tables,
        "zero_candidate_tables": zero_cand_tables,
        "total_candidates": total_candidates,
        "candidates_per_table": round(total_candidates / total_tables, 3) if total_tables else 0.0,
        "total_requests": len(requests),
        "negative_groups": negative_groups,
        "total_gold_results": total_gold_results,
        "gold_result_hits": hit_gold_results,
        "gold_result_recall": round(hit_gold_results / total_gold_results, 6) if total_gold_results else 0.0,
        "overlap_with_fixed_candidates": overlap_with_fixed,
        "fixed_candidate_total": total_fixed_cands,
        "fixed_overlap_rate": round(overlap_with_fixed / total_fixed_cands, 6) if total_fixed_cands else 0.0,
        "chunked_requests": chunked_requests,
        "chunked_rate": round(chunked_requests / len(requests), 6) if requests else 0.0,
        "overflow_failed_requests": overflow_failed_requests,
    }
    return requests, stats


def build_table_gold_index(tables: Dict[str, Any]) -> Dict[str, Any]:
    """Build evaluation ground-truth index per table (full denominator, including any missed candidates)."""
    table_golds: Dict[str, List[Dict[str, Any]]] = {}
    table_paper_map: Dict[str, str] = {}
    table_dup_gold_spans: Dict[str, List[List[int]]] = {}

    for tid, t in sorted(tables.items()):
        table_paper_map[tid] = base_paper_id(tid)
        code = t["table_code"]
        val_counts = collections.Counter(c[0] for c in t.get("table_numeric_cells", []))
        golds = []
        dup_spans = []
        for g in t.get("cell_list_gold", []):
            if g.get("type") != "Result":
                continue
            norm_g = normalize_gold_record(g)
            golds.append(norm_g)
            if val_counts[g["value"]] > 1:
                dup_spans.append(norm_g["char_span"])
        table_golds[tid] = golds
        table_dup_gold_spans[tid] = dup_spans

    return {
        "table_golds": table_golds,
        "table_paper_map": table_paper_map,
        "table_dup_gold_spans": table_dup_gold_spans,
    }


_AUG_MODEL_POOL = [
    "DeBERTa-v3-Large", "RoBERTa-XL", "SwinV2-Base", "RegNetY-16G", "ConvFormer-L",
    "Falcon-3B", "Mistral-Mini", "GraphSAGE-Pro", "DenseNet-201", "MobileViT-S",
    "Electra-Base", "Longformer-XL", "T5-Large", "Flan-Base", "ViT-Small",
    "EfficientNet-B4", "WaveNet-Lite", "Conformer-M", "BiLSTM-CRF", "XGBoost-Deep",
]

_AUG_DATASET_POOL = [
    "MultiWOZ-2.2", "OpenImages-Val", "ADE20K-Val", "WikiText-103", "SNLI-Hard",
    "Caltech-256", "DocVQA-Test", "MedQA-US", "HotpotQA-Dev", "AudioSet-Eval",
    "SST-5", "CoNLL-2003", "TriviaQA", "RACE-High", "PubMedQA",
]


def _replace_with_span_tracking(
    text: str,
    replacements: List[Tuple[str, str]],
    protected_spans: Sequence[Tuple[int, int]],
) -> Tuple[str, Callable[[int, int], Optional[Tuple[int, int]]]]:
    """Apply non-overlapping word-boundary string replacements that NEVER intersect `protected_spans`.

    Returns: (new_text, map_span_fn) where map_span_fn(a, b) returns the exact shifted (a', b')
    in new_text (asserting exact substring preservation).
    """
    # Collect all non-overlapping matches sorted left-to-right
    matches: List[Tuple[int, int, str]] = []
    # Sort longer keys first so multi-word names match before sub-tokens
    sorted_reps = sorted(replacements, key=lambda kv: -len(kv[0]))
    occupied = [False] * (len(text) + 1)
    for pa, pb in protected_spans:
        for k in range(max(0, pa), min(len(text), pb)):
            occupied[k] = True

    for old, new in sorted_reps:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(old) + r"(?![A-Za-z0-9_])")
        for m in pat.finditer(text):
            a, b = m.start(), m.end()
            if any(occupied[a:b]):
                continue
            for k in range(a, b):
                occupied[k] = True
            matches.append((a, b, new))

    matches.sort(key=lambda x: x[0])
    if not matches:
        return text, lambda a, b: (a, b)

    out_parts: List[str] = []
    # Build piecewise offset shifts: list of (orig_pos, cumulative_delta)
    edits: List[Tuple[int, int, int]] = []  # (orig_start, orig_end, delta)
    cur = 0
    for a, b, new in matches:
        out_parts.append(text[cur:a])
        out_parts.append(new)
        edits.append((a, b, len(new) - (b - a)))
        cur = b
    out_parts.append(text[cur:])
    new_text = "".join(out_parts)

    def map_span(sa: int, sb: int) -> Optional[Tuple[int, int]]:
        shift = 0
        for ea, eb, delta in edits:
            if eb <= sa:
                shift += delta
            elif ea >= sb:
                break
            else:
                return None  # overlapped an edit (should never happen for protected_spans)
        return (sa + shift, sb + shift)

    return new_text, map_span


def build_augmented_train_tables(train_tables: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
    """Generate 1 synchronized entity-renamed copy per eligible training table (v0.2 Section 7.2).

    Strictly operates ONLY on the 8 training papers! Skips tables with no clean verbatim
    model/dataset strings. Every numeric candidate span and gold Result span is deterministically
    remapped and asserted to slice the exact same `value_raw`.
    """
    import copy
    import random

    rng = random.Random(seed)
    aug_tables: Dict[str, Any] = {}

    for tid, t in sorted(train_tables.items()):
        code = t["table_code"]
        ctx = t.get("text_chunk_selected") or ""
        golds = t.get("cell_list_gold", [])
        cands_raw = t.get("table_numeric_cells", [])

        # Protect ALL numeric spans (both fixed candidates and gold cells) from ever being edited
        protected: List[Tuple[int, int]] = []
        for c in cands_raw:
            protected.append((int(c[2]), int(c[3])))
        for g in golds:
            if "char_index" in g:
                protected.append((int(g["char_index"][0]), int(g["char_index"][1])))

        # Collect distinct verbatim model & dataset names appearing in gold Results
        model_names: List[str] = []
        ds_names: List[str] = []
        for g in golds:
            if g.get("type") != "Result":
                continue
            m_val = canonical_training_field(g.get("model"))
            d_val = canonical_training_field(g.get("test data/set"))
            if m_val and len(m_val) >= 3 and not re.fullmatch(r"[\d.\-+%]+", m_val) and m_val not in model_names:
                model_names.append(m_val)
            if d_val and len(d_val) >= 3 and not re.fullmatch(r"[\d.\-+%]+", d_val) and d_val not in ds_names:
                ds_names.append(d_val)

        m_pool = list(_AUG_MODEL_POOL)
        d_pool = list(_AUG_DATASET_POOL)
        rng.shuffle(m_pool)
        rng.shuffle(d_pool)

        model_map: Dict[str, str] = {}
        ds_map: Dict[str, str] = {}
        reps: List[Tuple[str, str]] = []
        for i, m in enumerate(model_names):
            if i < len(m_pool) and (m in code or m in ctx):
                model_map[m] = m_pool[i]
                reps.append((m, m_pool[i]))
        for i, d in enumerate(ds_names):
            if i < len(d_pool) and d not in model_map and (d in code or d in ctx):
                ds_map[d] = d_pool[i]
                reps.append((d, d_pool[i]))

        if not reps:
            continue

        new_code, map_span = _replace_with_span_tracking(code, reps, protected)
        if new_code == code:
            continue
        new_ctx, _ = _replace_with_span_tracking(ctx, reps, [])

        # Remap table_numeric_cells and cell_list_gold with strict verification
        new_cands = []
        ok = True
        for c in cands_raw:
            sp1 = map_span(int(c[2]), int(c[3]))
            if sp1 is None or new_code[sp1[0] : sp1[1]] != code[int(c[2]) : int(c[3])]:
                ok = False
                break
            new_c = list(c)
            new_c[2], new_c[3] = sp1[0], sp1[1]
            new_c[4], new_c[5] = sp1[0], sp1[1]
            new_cands.append(new_c)
        if not ok:
            continue

        new_golds = []
        for g in golds:
            ng = copy.deepcopy(g)
            a, b = int(g["char_index"][0]), int(g["char_index"][1])
            sp = map_span(a, b)
            if sp is None or new_code[sp[0] : sp[1]] != g["value"]:
                ok = False
                break
            ng["char_index"] = [sp[0], sp[1]]
            if g.get("type") == "Result":
                m_can = canonical_training_field(g.get("model"))
                d_can = canonical_training_field(g.get("test data/set"))
                if m_can in model_map:
                    ng["model"] = model_map[m_can]
                if d_can in ds_map:
                    ng["test data/set"] = ds_map[d_can]
            new_golds.append(ng)
        if not ok:
            continue

        aug_tid = f"{tid}__aug"
        aug_tables[aug_tid] = {
            **t,
            "table_code": new_code,
            "text_chunk_selected": new_ctx,
            "table_numeric_cells": new_cands,
            "cell_list_gold": new_golds,
        }

    return aug_tables


def select_fixed_few_shot_examples(train_requests: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Select 2 deterministic, compact few-shot examples strictly from training papers:
    1) A positive example with multiple results (from 2211.05596v1_table1__g000, compact table).
    2) A negative example (0 results, e.g., parameter counts / hyperparameters) to teach abstention.
    """
    pos_ex = None
    neg_ex = None

    # Prefer 2211.05596v1_table1__g000 (the clean example shown in the plan)
    for r in train_requests:
        if r["request_id"] == "2211.05596v1_table1__g000":
            pos_ex = r
            break
    if pos_ex is None:
        pos_cands = [r for r in train_requests if r["n_gold_in_group"] >= 2 and len(r["user_prompt"]) < 2500]
        pos_cands.sort(key=lambda r: len(r["user_prompt"]))
        pos_ex = pos_cands[0]

    # Pick a concise all-negative example from a different training table (preferably different paper)
    neg_cands = [
        r
        for r in train_requests
        if r["is_negative_group"] and r["paper_id"] != pos_ex["paper_id"] and len(r["user_prompt"]) < 2200
    ]
    if not neg_cands:
        neg_cands = [r for r in train_requests if r["is_negative_group"]]
    neg_cands.sort(key=lambda r: (len(r["user_prompt"]), r["request_id"]))
    neg_ex = neg_cands[0]

    return [
        {
            "example_id": pos_ex["request_id"],
            "paper_id": pos_ex["paper_id"],
            "role_type": "positive_multi_result",
            "user": pos_ex["user_prompt"],
            "assistant": pos_ex["assistant_target"],
        },
        {
            "example_id": neg_ex["request_id"],
            "paper_id": neg_ex["paper_id"],
            "role_type": "negative_abstention",
            "user": neg_ex["user_prompt"],
            "assistant": neg_ex["assistant_target"],
        },
    ]
