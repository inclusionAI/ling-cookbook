"""Zero-GPU training-free compression baselines (`bm25` and `head_tail`).

Used as strong, honest reference points alongside No Compression, LLMLingua-2,
base Ling-3.0-tiny, and fine-tuned Ling-Compress.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

from ling_compress.chunkers.base import Block, Modality

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-\.]+|[\u4e00-\u9fff]")


def _tokenize_simple(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def bm25_select_blocks(
    query: str,
    blocks: list[Block],
    max_token_frac: float = 0.25,
    min_blocks: int = 1,
    max_blocks: int = 8,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[str]:
    """Select top BM25-ranked blocks within a token budget (returns ordered block IDs)."""
    if not blocks:
        return []
    docs = [_tokenize_simple(blk.text) for blk in blocks]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)

    df: Counter[str] = Counter()
    for d in docs:
        for tok in set(d):
            df[tok] += 1

    q_toks = set(_tokenize_simple(query))
    scores: list[tuple[float, int]] = []
    for idx, d in enumerate(docs):
        tf = Counter(d)
        denom_norm = k1 * (1.0 - b + b * (len(d) / max(1.0, avgdl)))
        score = 0.0
        for tok in q_toks:
            freq = tf.get(tok, 0)
            if freq > 0:
                idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
                score += idf * (freq * (k1 + 1.0)) / (freq + denom_norm)
        scores.append((score, idx))

    scores.sort(key=lambda pair: (-pair[0], pair[1]))
    total_tokens = max(1, sum(blk.approx_tokens for blk in blocks))
    budget = max(1, int(total_tokens * max_token_frac))

    selected_indices: list[int] = []
    used = 0
    for score, idx in scores:
        if len(selected_indices) >= max_blocks:
            break
        blk_tok = blocks[idx].approx_tokens
        if len(selected_indices) >= min_blocks and (score <= 0.0 or used + blk_tok > budget):
            continue
        selected_indices.append(idx)
        used += blk_tok
        if used >= budget and len(selected_indices) >= min_blocks:
            break

    selected_indices.sort()
    return [blocks[i].block_id for i in selected_indices]


def head_tail_select_blocks(
    blocks: list[Block],
    max_token_frac: float = 0.25,
) -> list[str]:
    """Keep leading and trailing blocks within a token budget (naïve truncation baseline)."""
    if not blocks:
        return []
    total_tokens = max(1, sum(blk.approx_tokens for blk in blocks))
    budget = max(blocks[0].approx_tokens, int(total_tokens * max_token_frac))

    chosen: list[int] = []
    used = 0
    lo, hi = 0, len(blocks) - 1
    take_head = True
    while lo <= hi:
        idx = lo if take_head else hi
        blk_tok = blocks[idx].approx_tokens
        if chosen and used + blk_tok > budget:
            break
        chosen.append(idx)
        used += blk_tok
        if take_head:
            lo += 1
        else:
            hi -= 1
        take_head = not take_head

    chosen.sort()
    return [blocks[i].block_id for i in chosen]


def format_baseline_json(
    modality: Modality,
    kept_blocks: list[str],
) -> str:
    """Wrap baseline block selection in the canonical pure-pointer JSON contract."""
    payload = {
        "modality": modality,
        "relevance": "high" if kept_blocks else "none",
        "kept_blocks": kept_blocks,
        "key_facts": [],
        "missing_info": None if kept_blocks else "BM25/截断基线未命中任何块",
    }
    return json.dumps(payload, ensure_ascii=False)
