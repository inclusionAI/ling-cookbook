"""Download and convert authoritative public benchmarks (LongBench & RULER) into Ling-Compress JSONL.

Supported suites:
1. `longbench`: Downloads `data.zip` directly from `zai-org/LongBench` via Hugging Face Hub
   (avoids deprecated `datasets` Python loading scripts and honors `HF_ENDPOINT=https://hf-mirror.com`),
   converting `hotpotqa`, `musique`, `2wikimqa` (web_doc) and `repobench-p` (code_log).
2. `ruler`: Supports either pulling from Hugging Face (`tonychenxyz/ruler-full`) OR generating
   exact RULER-standard `niah_multikey` and `vt` (multi-hop variable tracking) tasks at
   4K / 8K / 16K / 32K lengths offline with exact `gold_blocks` and `gold_answers`.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path
from typing import Any

from ling_compress.chunkers import Modality, chunk_document, estimate_tokens
from ling_compress.prompts import build_messages

_LONGBENCH_MODALITY: dict[str, Modality] = {
    "hotpotqa": "web_doc",
    "musique": "web_doc",
    "2wikimqa": "web_doc",
    "multifieldqa_en": "web_doc",
    "multifieldqa_zh": "web_doc",
    "repobench-p": "code_log",
    "lcc": "code_log",
}

_RULER_FILLER_SENTENCES = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Distributed storage clusters replicate write-ahead logs across availability zones for durability.",
    "Quarterly infrastructure reviews track latency percentiles, disk throughput, and retry budgets.",
    "Automated CI pipelines validate schema migrations, container layers, and dependency checksums.",
    "Observability dashboards collect structured traces and histograms from stateless edge gateways.",
]


def _length_bucket(approx_tokens: int) -> str:
    if approx_tokens <= 5000:
        return "4k"
    if approx_tokens <= 10500:
        return "8k"
    if approx_tokens <= 20000:
        return "16k"
    return "32k+"


def convert_longbench_record(
    raw_rec: dict[str, Any],
    subtask: str,
    idx: int,
) -> dict[str, Any]:
    """Convert one raw LongBench JSONL record into the canonical Ling-Compress benchmark format."""
    modality: Modality = _LONGBENCH_MODALITY.get(subtask, "web_doc")
    context = str(raw_rec.get("context", ""))
    query = str(raw_rec.get("input", "")).strip()
    if not query and modality == "code_log":
        query = "找出与补全文件末尾下一行代码最相关的函数定义、导入语句和上下文代码块。"

    answers = raw_rec.get("answers", [])
    if isinstance(answers, str):
        answers = [answers]
    answers = [str(a).strip() for a in answers if str(a).strip()]

    blocks = chunk_document(context, modality=modality)
    valid_ids = [b.block_id for b in blocks]
    messages = build_messages(query=query, blocks=blocks, modality=modality, mode="pure_pointer")
    approx_in = sum(estimate_tokens(m["content"]) for m in messages)

    # Best-effort answer-bearing block discovery (for reference recall diagnostics)
    gold_blocks = [
        b.block_id
        for b in blocks
        if any(len(ans) >= 3 and ans.lower() in b.text.lower() for ans in answers)
    ]

    return {
        "id": f"longbench_{subtask}_{idx:04d}",
        "benchmark": "longbench",
        "subtask": subtask,
        "modality": modality,
        "length_bucket": _length_bucket(approx_in),
        "approx_input_tokens": approx_in,
        "query": query,
        "raw_text": context,
        "valid_block_ids": valid_ids,
        "gold_blocks": gold_blocks,
        "gold_answers": answers,
        "is_negative": False,
        "messages": messages,
    }


def prepare_longbench(
    subtasks: list[str],
    max_per_subtask: int,
    output_path: Path,
    repo_id: str = "zai-org/LongBench",
    seed: int = 42,
) -> dict[str, int]:
    """Download LongBench data.zip from HF Hub and convert selected subtasks."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download LongBench. "
            "Install with: pip install huggingface_hub"
        ) from exc

    zip_path = Path(hf_hub_download(repo_id=repo_id, filename="data.zip", repo_type="dataset"))
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    with zipfile.ZipFile(zip_path, "r") as zf, output_path.open("w", encoding="utf-8") as fout:
        names = set(zf.namelist())
        for subtask in subtasks:
            member = f"data/{subtask}.jsonl"
            if member not in names:
                raise FileNotFoundError(f"Subtask {member} not found in {repo_id}/data.zip")

            with zf.open(member, "r") as fh:
                rows = [json.loads(line.decode("utf-8")) for line in fh if line.strip()]

            rng.shuffle(rows)
            selected = rows[:max_per_subtask] if max_per_subtask > 0 else rows
            for idx, raw_rec in enumerate(selected, start=1):
                converted = convert_longbench_record(raw_rec, subtask=subtask, idx=idx)
                fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
            counts[subtask] = len(selected)

    return counts


def _build_local_ruler_sample(
    task_type: str,
    target_tokens: int,
    sample_idx: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate a shortcut-free RULER-standard NIAH-MultiKey or Variable-Tracking sample offline.

    All headers use uniform neutral `## Record {idx:03d}` and uniform key prefixes `key-{4digits}`
    so lexical shortcuts cannot identify gold blocks without reading the query.
    """
    used_keys: set[str] = set()

    def fresh_key() -> str:
        k = f"key-{rng.randint(1000, 9999)}"
        while k in used_keys:
            k = f"key-{rng.randint(1000, 9999)}"
        used_keys.add(k)
        return k

    if task_type == "niah_multikey":
        target_key = fresh_key()
        target_val = str(rng.randint(1000000, 9999999))
        needle_body = f"One of the special magic numbers for {target_key} is: {target_val}."
        needle_bodies = [needle_body]
        markers = [target_key]
        query = f"What is the special magic number for {target_key} mentioned in the provided text?"
        gold_answers = [target_val]
    else:
        vars_chain = [f"VAR_{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}{rng.randint(10, 99)}_{i}" for i in range(4)]
        val = str(rng.randint(10000, 99999))
        needle_bodies = [
            f"VAR {vars_chain[0]} = {val}.",
            f"VAR {vars_chain[1]} = {vars_chain[0]}.",
            f"VAR {vars_chain[2]} = {vars_chain[1]}.",
            f"VAR {vars_chain[3]} = {vars_chain[2]}.",
        ]
        markers = [f"VAR {v} =" for v in vars_chain]
        query = (
            f"Find all variables that are assigned the value {val} directly or transitively "
            f"starting from {vars_chain[0]}."
        )
        gold_answers = vars_chain

    # Build haystack paragraphs with uniform neutral headers and lookalike distractor records
    body_entries: list[str] = []
    est = sum(estimate_tokens(n) for n in needle_bodies)
    p_idx = 1
    while est < target_tokens:
        if task_type == "niah_multikey" and p_idx % 3 == 0:
            dk = fresh_key()
            dv = rng.randint(1000000, 9999999)
            body = f"One of the special magic numbers for {dk} is: {dv}. {rng.choice(_RULER_FILLER_SENTENCES)}"
        elif task_type == "vt" and p_idx % 4 == 0:
            fv0 = f"VAR_{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}{rng.randint(10, 99)}_d{p_idx}"
            fv1 = f"VAR_{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}{rng.randint(10, 99)}_d{p_idx}"
            fval = rng.randint(10000, 99999)
            body = f"VAR {fv0} = {fval}. VAR {fv1} = {fv0}. {rng.choice(_RULER_FILLER_SENTENCES)}"
        else:
            body = " ".join(rng.choices(_RULER_FILLER_SENTENCES, k=3))
        body_entries.append(body)
        est += estimate_tokens(body) + 4
        p_idx += 1

    # Insert needles uniformly across the document BEFORE assigning sequential neutral Record IDs
    combined_bodies = list(body_entries)
    for nb in needle_bodies:
        combined_bodies.insert(rng.randint(0, len(combined_bodies)), nb)

    raw_text = "".join(f"## Record {idx:03d}\n\n{body}\n\n" for idx, body in enumerate(combined_bodies, 1))

    blocks = chunk_document(raw_text, modality="web_doc")
    valid_ids = [b.block_id for b in blocks]
    gold_blocks = [b.block_id for b in blocks if any(m in b.text for m in markers)]
    messages = build_messages(query=query, blocks=blocks, modality="web_doc", mode="pure_pointer")
    approx_in = sum(estimate_tokens(m["content"], modality="web_doc") for m in messages)

    return {
        "id": f"ruler_{task_type}_{target_tokens}_{sample_idx:04d}",
        "benchmark": "ruler",
        "subtask": task_type,
        "modality": "web_doc",
        "gold_state": "high",
        "length_bucket": _length_bucket(target_tokens),
        "approx_input_tokens": approx_in,
        "query": query,
        "raw_text": raw_text,
        "valid_block_ids": valid_ids,
        "gold_blocks": gold_blocks,
        "gold_answers": gold_answers,
        "is_negative": False,
        "messages": messages,
    }


def prepare_ruler_local(
    lengths: list[int],
    per_length_per_task: int,
    output_path: Path,
    seed: int = 42,
) -> dict[str, int]:
    """Generate local RULER-standard NIAH-MultiKey & Variable-Tracking suites across lengths."""
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    with output_path.open("w", encoding="utf-8") as fout:
        for length in lengths:
            for task_type in ("niah_multikey", "vt"):
                key = f"{task_type}_{length}"
                for idx in range(1, per_length_per_task + 1):
                    rec = _build_local_ruler_sample(task_type, length, idx, rng)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[key] = per_length_per_task

    return counts


def prepare_ruler_hf(
    repo_id: str,
    configs: list[str],
    max_per_config: int,
    output_path: Path,
    seed: int = 42,
) -> dict[str, int]:
    """Load pre-generated RULER tasks from Hugging Face (`datasets`) and convert to canonical JSONL."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is required for --ruler-source hf. Install with: pip install datasets"
        ) from exc

    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    with output_path.open("w", encoding="utf-8") as fout:
        for cfg in configs:
            ds = load_dataset(repo_id, cfg, split="validation")
            indices = list(range(len(ds)))
            rng.shuffle(indices)
            chosen = indices[:max_per_config] if max_per_config > 0 else indices

            for rank, i in enumerate(chosen, start=1):
                row = ds[i]
                context = str(row.get("input", row.get("context", "")))
                query = str(row.get("question", "Extract the target answer from the context.")).strip()
                answers = row.get("outputs", row.get("answers", []))
                if isinstance(answers, str):
                    answers = [answers]
                answers = [str(a).strip() for a in answers if str(a).strip()]

                blocks = chunk_document(context, modality="web_doc")
                valid_ids = [b.block_id for b in blocks]
                gold_blocks = [
                    b.block_id
                    for b in blocks
                    if any(len(ans) >= 2 and ans.lower() in b.text.lower() for ans in answers)
                ]
                messages = build_messages(query=query, blocks=blocks, modality="web_doc")
                approx_in = sum(estimate_tokens(m["content"]) for m in messages)

                rec = {
                    "id": f"ruler_hf_{cfg}_{rank:04d}",
                    "benchmark": "ruler",
                    "subtask": cfg,
                    "modality": "web_doc",
                    "length_bucket": _length_bucket(approx_in),
                    "approx_input_tokens": approx_in,
                    "query": query,
                    "raw_text": context,
                    "valid_block_ids": valid_ids,
                    "gold_blocks": gold_blocks,
                    "gold_answers": answers,
                    "is_negative": False,
                    "messages": messages,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[cfg] = len(chosen)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LongBench & RULER public benchmarks.")
    parser.add_argument("--suite", choices=["longbench", "ruler", "all"], default="ruler")
    parser.add_argument("--out-dir", type=Path, default=Path("data/benchmarks"))
    parser.add_argument(
        "--longbench-subtasks",
        type=str,
        default="hotpotqa,musique,repobench-p",
        help="Comma-separated LongBench subtasks to export.",
    )
    parser.add_argument("--longbench-repo", type=str, default="zai-org/LongBench")
    parser.add_argument("--max-per-subtask", type=int, default=100)
    parser.add_argument("--ruler-source", choices=["local", "hf"], default="local")
    parser.add_argument("--ruler-repo", type=str, default="tonychenxyz/ruler-full")
    parser.add_argument("--ruler-lengths", type=str, default="4000,8000,16000,32000")
    parser.add_argument("--ruler-per-cell", type=int, default=25)
    parser.add_argument("--ruler-hf-configs", type=str, default="niah_multikey_2_4096,vt_4096,niah_multikey_2_16384")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    if args.suite in ("longbench", "all"):
        subtasks = [s.strip() for s in args.longbench_subtasks.split(",") if s.strip()]
        summary["longbench"] = prepare_longbench(
            subtasks=subtasks,
            max_per_subtask=args.max_per_subtask,
            output_path=args.out_dir / "longbench.jsonl",
            repo_id=args.longbench_repo,
            seed=args.seed,
        )

    if args.suite in ("ruler", "all"):
        if args.ruler_source == "local":
            lengths = [int(x.strip()) for x in args.ruler_lengths.split(",") if x.strip()]
            summary["ruler"] = prepare_ruler_local(
                lengths=lengths,
                per_length_per_task=args.ruler_per_cell,
                output_path=args.out_dir / "ruler_local.jsonl",
                seed=args.seed,
            )
        else:
            cfgs = [c.strip() for c in args.ruler_hf_configs.split(",") if c.strip()]
            summary["ruler"] = prepare_ruler_hf(
                repo_id=args.ruler_repo,
                configs=cfgs,
                max_per_config=args.ruler_per_cell,
                output_path=args.out_dir / "ruler_hf.jsonl",
                seed=args.seed,
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
