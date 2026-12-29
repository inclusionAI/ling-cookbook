"""Build targeted Recall-RLVR GRPO prompt dataset (`grpo_v6_prompts.jsonl`) with zero leakage.

Targets the exact two weak spots found in v5 E2E GLM evaluation:
1. Long-context (5K-10.5K) free-text multi-hop QA (`2WikiMultiHopQA` + `MuSiQue` + `HotpotQA` train)
   so GRPO learns not to over-compress away a supporting hop on 16K LongBench.
2. 3-hop & 4-hop cross-block reference chains (`chain_web`, 4.5K-9.5K) to boost transitive
   variable tracking (RULER `vt`) while keeping zero overlap with RULER format.
3. Anchor retention mix from `splits_v5/train_5090.jsonl` (`code_log` + `json_api` across all 3
   states) so GRPO preserves our 100% Unseen OOD accuracy and 0% overclaim rate.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.build_real_dataset import (
    _choose_state,
    _join_with_spans,
    _pack_record,
    build_hotpotqa_web_samples,
    build_multihop_chain_web_samples,
    load_excluded_queries,
)
from ling_compress.chunkers import estimate_tokens


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _build_hf_multihop_qa_samples(
    hf_candidates: list[tuple[str, str | None, str]],
    source_tag: str,
    num_samples: int,
    lengths: list[int],
    excluded_queries: set[str],
    rng: random.Random,
    partial_ratio: float = 0.15,
    negative_ratio: float = 0.10,
) -> list[dict[str, Any]]:
    """Try loading a real multi-hop QA train split (e.g. 2WikiMQA / MuSiQue) from HF Hub."""
    from datasets import load_dataset

    ds = None
    for repo_id, config_name, split in hf_candidates:
        try:
            ds = load_dataset(repo_id, config_name, split=split) if config_name else load_dataset(repo_id, split=split)
            print(f"Loaded {source_tag} from {repo_id} ({split}): {len(ds)} rows", flush=True)
            break
        except (OSError, ValueError, RuntimeError, KeyError, ConnectionError) as exc:
            print(f"Skipping {repo_id}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    if ds is None or len(ds) == 0:
        return []

    pool_n = min(len(ds), max(2500, num_samples * 8))
    indices = rng.sample(range(len(ds)), k=pool_n)

    # Extract normalized (question, answer, gold_docs, distractor_docs) across common schemas
    parsed_pool: list[tuple[str, str, str, list[tuple[str, str]], list[str]]] = []
    filler_docs: list[str] = []

    for idx in indices:
        row = ds[idx]
        query = str(row.get("question") or "").strip()
        if not query or _norm_q(query) in excluded_queries:
            continue
        answer = str(row.get("answer") or "").strip()
        gold_docs: list[tuple[str, str]] = []
        dist_docs: list[str] = []

        # Schema 1: MuSiQue (`paragraphs`: list[{title, paragraph_text, is_supporting}])
        if isinstance(row.get("paragraphs"), list):
            for p in row["paragraphs"]:
                title = str(p.get("title", "Passage")).strip()
                body = str(p.get("paragraph_text", "")).strip()
                if not body:
                    continue
                doc = f"## {title}\n\n{body}\n\n"
                if p.get("is_supporting"):
                    gold_docs.append((title, doc))
                else:
                    dist_docs.append(doc)
                    if len(body) >= 120:
                        filler_docs.append(doc)
        # Schema 2: HotpotQA / 2WikiMQA (`context`: dict or list of [title, sents], `supporting_facts`)
        elif row.get("context") is not None and row.get("supporting_facts") is not None:
            sf = row["supporting_facts"]
            supp_titles = (
                set(sf["title"])
                if isinstance(sf, dict) and "title" in sf
                else {str(x[0]) for x in sf if isinstance(x, (list, tuple)) and x}
            )
            ctx = row["context"]
            pairs: list[tuple[str, list[str]]] = []
            if isinstance(ctx, dict) and "title" in ctx and "sentences" in ctx:
                pairs = list(zip(ctx["title"], ctx["sentences"]))
            elif isinstance(ctx, list):
                for item in ctx:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        pairs.append((str(item[0]), list(item[1])))
            for title, sents in pairs:
                body = " ".join(str(s).strip() for s in sents if str(s).strip())
                if not body:
                    continue
                doc = f"## {title}\n\n{body}\n\n"
                if title in supp_titles:
                    gold_docs.append((title, doc))
                else:
                    dist_docs.append(doc)
                    if len(body) >= 120:
                        filler_docs.append(doc)

        if len(gold_docs) >= 2 and dist_docs:
            rid = str(row.get("id") or row.get("_id") or idx)
            parsed_pool.append((rid, query, answer, gold_docs, dist_docs))

    records: list[dict[str, Any]] = []
    for cursor, (rid, query, answer, gold_docs, dist_docs) in enumerate(parsed_pool):
        if len(records) >= num_samples:
            break
        target_len = lengths[cursor % len(lengths)]
        state = _choose_state(rng, negative_ratio=negative_ratio, partial_ratio=partial_ratio)
        if state == "high":
            chosen_gold = gold_docs
            miss = None
        elif state == "partial":
            chosen_gold = gold_docs[: max(1, len(gold_docs) - 1)]
            miss = "缺失关键支撑文档"
        else:
            chosen_gold = []
            miss = "缺少目标实体支撑文档"

        items: list[tuple[bool, str, str]] = [(False, "", d) for d in dist_docs]
        est = sum(estimate_tokens(d, modality="web_doc") for d in dist_docs) + sum(
            estimate_tokens(g[1], modality="web_doc") for g in chosen_gold
        )
        attempts = 0
        while est < target_len and filler_docs and attempts < 200:
            attempts += 1
            extra = rng.choice(filler_docs)
            if not any(f"## {t}\n" in extra for t, _ in gold_docs):
                items.append((False, "", extra))
                est += estimate_tokens(extra, modality="web_doc")

        for title, doc_text in chosen_gold:
            items.insert(rng.randint(0, len(items)), (True, title, doc_text))

        raw_text, spans = _join_with_spans([it[2] for it in items], sep="")
        gold_spans = [sp for (is_g, _, _), sp in zip(items, spans) if is_g]
        rec = _pack_record(
            sample_id=f"grpo_{source_tag}_{len(records) + 1:05d}",
            group_id=f"{source_tag}:{rid}",
            source=f"grpo_{source_tag}",
            modality="web_doc",
            query=query,
            raw_text=raw_text,
            gold_spans=gold_spans,
            gold_markers=None,
            gold_state=state,
            fact_specs=[],
            gold_answer=answer if state == "high" else None,
            missing_reason=miss,
            mode="pure_pointer",
            schema_family=f"grpo_{source_tag}",
        )
        if rec is not None:
            records.append(rec)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Recall-RLVR GRPO training prompt mix.")
    parser.add_argument("--sft-train-file", type=Path, default=Path("data/processed/splits_v5/train_5090.jsonl"))
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="All held-out benchmark & test JSONL files to strictly exclude.",
    )
    parser.add_argument("--num-2wiki", type=int, default=90)
    parser.add_argument("--num-musique", type=int, default=90)
    parser.add_argument("--num-hotpot-long", type=int, default=80)
    parser.add_argument("--num-chain-long", type=int, default=100)
    parser.add_argument("--num-anchor-code", type=int, default=70)
    parser.add_argument("--num-anchor-json", type=int, default=70)
    parser.add_argument("--max-approx-tokens", type=int, default=10800)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--output", type=Path, default=Path("data/processed/grpo_v6_prompts.jsonl"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    excluded = load_excluded_queries(args.exclude_jsonl, strict=True)
    # Also exclude any query in sft_train_file from newly generated web QA so we bring fresh long-doc questions
    sft_rows = [json.loads(l) for l in args.sft_train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    sft_qs = {_norm_q(r["query"]) for r in sft_rows}
    web_excluded = excluded | sft_qs

    all_recs: list[dict[str, Any]] = []

    # 1. Real 2WikiMultiHopQA train (4.5K-9K body -> ~6K-10.5K total tokens)
    wiki_recs = _build_hf_multihop_qa_samples(
        hf_candidates=[
            ("framolfese/2WikiMultihopQA", None, "train"),
            ("scholarly-shadows-syndicate/2WikiMultiHopQA", None, "train"),
            ("xanhho/2WikiMultihopQA", None, "train"),
        ],
        source_tag="2wikimqa",
        num_samples=args.num_2wiki,
        lengths=[4500, 6800, 8600],
        excluded_queries=web_excluded,
        rng=rng,
    )
    all_recs.extend(wiki_recs)

    # 2. Real MuSiQue train (4.5K-9K body -> ~6K-10.5K total tokens)
    musique_recs = _build_hf_multihop_qa_samples(
        hf_candidates=[
            ("dgslibisey/MuSiQue", None, "train"),
            ("bdsaglam/musique", "answerable", "train"),
            ("bdsaglam/musique", "default", "train"),
        ],
        source_tag="musique",
        num_samples=args.num_musique,
        lengths=[4500, 6800, 8600],
        excluded_queries=web_excluded,
        rng=rng,
    )
    all_recs.extend(musique_recs)

    # 3. Long HotpotQA fallback/supplement (absorbs any shortfall if 2Wiki/MuSiQue HF mirror unavailable)
    shortfall = max(0, (args.num_2wiki - len(wiki_recs)) + (args.num_musique - len(musique_recs)))
    hotpot_target = args.num_hotpot_long + shortfall
    if hotpot_target > 0:
        hp_recs = build_hotpotqa_web_samples(
            num_samples=hotpot_target,
            lengths=[4800, 7200, 8800],
            negative_ratio=0.10,
            partial_ratio=0.15,
            excluded_queries=web_excluded,
            rng=rng,
            mode="pure_pointer",
        )
        for i, r in enumerate(hp_recs, start=1):
            r["id"] = f"grpo_hotpot_long_{i:05d}"
            r["source"] = "grpo_hotpot_long"
        all_recs.extend(hp_recs)

    # 4. Long 3-hop & 4-hop cross-block reference chains (boosts RULER vt recall)
    chain_recs = build_multihop_chain_web_samples(
        num_samples=args.num_chain_long,
        lengths=[3800, 5800, 7400],
        negative_ratio=0.12,
        partial_ratio=0.18,
        rng=rng,
        mode="pure_pointer",
    )
    for i, r in enumerate(chain_recs, start=1):
        r["id"] = f"grpo_chain_long_{i:05d}"
        r["source"] = "grpo_chain_long"
    all_recs.extend(chain_recs)

    # 5. Anchor retention mix from splits_v5/train_5090 (preserves 100% Unseen OOD & 0% Overclaim)
    for mod, want in (("code_log", args.num_anchor_code), ("json_api", args.num_anchor_json)):
        pool = [r for r in sft_rows if r["modality"] == mod and _norm_q(r["query"]) not in excluded]
        rng.shuffle(pool)
        # Stratify evenly across high / partial / none
        by_st = {st: [r for r in pool if r.get("gold_state") == st] for st in ("high", "partial", "none")}
        picked: list[dict[str, Any]] = []
        idx = 0
        while len(picked) < want:
            added = False
            for st in ("high", "partial", "none"):
                if idx < len(by_st[st]) and len(picked) < want:
                    picked.append(by_st[st][idx])
                    added = True
            if not added:
                break
            idx += 1
        all_recs.extend(picked)

    # Filter max_approx_tokens & double-check zero leakage against excluded benchmarks
    final_recs = [
        r
        for r in all_recs
        if r["approx_input_tokens"] <= args.max_approx_tokens and _norm_q(r["query"]) not in excluded
    ]
    rng.shuffle(final_recs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for r in final_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Saved {len(final_recs)} GRPO prompts to {args.output}\n"
        f"  by_source={dict(Counter(r['source'] for r in final_recs))}\n"
        f"  by_mod_state={dict(Counter((r['modality'], r['gold_state']) for r in final_recs))}\n"
        f"  tokens=[{min(r['approx_input_tokens'] for r in final_recs)}, {max(r['approx_input_tokens'] for r in final_recs)}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
