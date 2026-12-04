# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Batch rewrites and replay frozen BM25 metrics. The score command is CPU-only."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

from prepare_data import BM25, ndcg

ROOT = Path(__file__).resolve().parent
CANDIDATES = ("step-0040", "step-0120", "final")
DECODE = {"batch_size": 8, "batching": "equal_token_length", "max_new_tokens": 48,
          "use_cache": True, "do_sample": False}
ADAPTER = "adapter_model.safetensors"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def frozen_inputs(data_dir, split):
    manifest_path = data_dir / "manifest.json"
    manifest = read_json(manifest_path)
    for filename in ("corpus.jsonl", f"{split}.jsonl"):
        if digest(data_dir / filename) != manifest["sha256"][filename]:
            raise ValueError(f"Frozen input has changed: {filename}")
    return (read_jsonl(data_dir / f"{split}.jsonl"),
            read_jsonl(data_dir / "corpus.jsonl"), digest(manifest_path))


def history_baseline_queries(row):
    follow_up = row["follow_up"]
    history = row["history"]
    return {
        "history_user": " ".join([item["content"] for item in history if item["role"] == "user"] + [follow_up]),
        "history_all": " ".join([item["content"] for item in history] + [follow_up]),
    }


def measure(rows, corpus, predictions):
    if not rows:
        raise ValueError("Evaluation requires at least one labeled case")
    outputs = {row["id"]: row["queries"] for row in predictions}
    if len(outputs) != len(predictions) or set(outputs) != {row["id"] for row in rows}:
        raise ValueError("Predictions must cover each split ID exactly once")
    method_names = sorted(next(iter(outputs.values())))
    if "raw" not in method_names or "base" not in method_names:
        raise ValueError("Predictions must contain original follow-up and base rewrite")
    rank = BM25(corpus)
    document_ids = {doc["doc_id"] for doc in corpus}
    scored = []
    for row in rows:
        queries = outputs[row["id"]]
        if sorted(queries) != method_names or queries["raw"] != row["follow_up"]:
            raise ValueError(f"Methods or original follow-up changed for {row['id']}")
        relevant = row["relevance"]
        if not relevant or not relevant.keys() <= document_ids:
            raise ValueError(f"Invalid relevance labels for {row['id']}")
        results = {}
        for name, query in queries.items():
            if not isinstance(query, str):
                raise TypeError(f"Expected text for {row['id']}/{name}")
            ranked = rank.rank(query)
            results[name] = {"nDCG@10": ndcg(ranked, relevant), "doc_ids": ranked}
        scored.append({"id": row["id"], "project": row["project"], "category": row["category"],
                       "relevance": relevant, "methods": results})

    def means(items):
        return {name: statistics.fmean(item["methods"][name]["nDCG@10"] for item in items)
                for name in method_names}

    def grouped(key):
        groups = defaultdict(list)
        for item in scored:
            groups[item[key]].append(item)
        return {tag: {"n": len(items), "nDCG@10": means(items)} for tag, items in sorted(groups.items())}

    aggregate = {"n": len(scored), "nDCG@10": means(scored),
                 "by_project": grouped("project"), "by_category": grouped("category")}
    if "qlora" in method_names:
        for baseline in ("base", "history_user"):
            if baseline not in method_names:
                continue
            differences = [
                item["methods"]["qlora"]["nDCG@10"] - item["methods"][baseline]["nDCG@10"]
                for item in scored
            ]
            aggregate[f"qlora_minus_{baseline}"] = {
                "mean": statistics.fmean(differences),
                "improved": sum(delta > 1e-12 for delta in differences),
                "unchanged": sum(abs(delta) <= 1e-12 for delta in differences),
                "degraded": sum(delta < -1e-12 for delta in differences),
            }
    return aggregate, scored


def evaluation_inputs(args):
    rows, corpus, manifest_sha = frozen_inputs(args.data_dir, args.split)
    cases = getattr(args, "diagnostic_cases", None)
    if cases:
        return read_jsonl(cases), corpus, manifest_sha, digest(cases)
    return rows, corpus, manifest_sha, None


def score(args):
    rows, corpus, manifest_sha, diagnostic_sha = evaluation_inputs(args)
    predictions = read_jsonl(args.predictions)
    if getattr(args, "history_baselines", False):
        cases = {row["id"]: row for row in rows}
        for prediction in predictions:
            case = cases.get(prediction["id"])
            if case is None:
                raise ValueError(f"Unknown evaluation case: {prediction['id']}")
            prediction["queries"].update(history_baseline_queries(case))
    result, ranked = measure(rows, corpus, predictions)
    result["data_manifest_sha256"] = manifest_sha
    if diagnostic_sha:
        result["diagnostic_cases_sha256"] = diagnostic_sha
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "metrics.json", result)
        write_jsonl(args.output / "ranking.jsonl", ranked)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def generator(model, tokenizer, torch, decode):
    from transformers import GenerationConfig

    config = GenerationConfig(
        do_sample=decode["do_sample"], max_new_tokens=decode["max_new_tokens"],
        use_cache=decode["use_cache"], eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, top_k=50, top_p=1.0,
    )

    @torch.inference_mode()
    def run(batch):
        input_ids = torch.tensor(batch, device="cuda")
        output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                generation_config=config, use_model_defaults=False)
        return [text.strip() for text in tokenizer.batch_decode(
            output[:, input_ids.shape[1]:], skip_special_tokens=True,
        )]

    return run


def predict(args):
    import os
    from train_qlora import MODEL_REVISION, SYSTEM_PROMPT, prompt_ids, load_base, setup_gpu

    rows, corpus, manifest_sha, diagnostic_sha = evaluation_inputs(args)
    if diagnostic_sha and args.split != "test":
        raise SystemExit("Use --split test to keep the selected adapter fixed for diagnostics")
    if args.split == "dev":
        if args.train_run is None:
            raise SystemExit("Pass --train-run to select on dev")
        train_config = read_json(args.train_run / "config.json")
        if train_config["model_revision"] != MODEL_REVISION or train_config["system_prompt"] != SYSTEM_PROMPT:
            raise ValueError("Training base revision or prompt does not match this evaluation")
        if train_config["train_data_sha256"] != read_json(args.data_dir / "manifest.json")["sha256"]["train.jsonl"]:
            raise ValueError("Training manifest mismatch")
        adapters = {tag: args.train_run / "checkpoints" / tag for tag in CANDIDATES}
    else:
        if args.adapter is None or args.selection is None:
            raise SystemExit("Pass the dev --selection and its --adapter for final test")
        selection = read_json(args.selection)
        if (selection["data_manifest_sha256"] != manifest_sha
                or selection["adapter_sha256"] != digest(args.adapter / ADAPTER)
                or selection["model_revision"] != MODEL_REVISION
                or selection["decode"] != DECODE
                or selection["system_prompt"] != SYSTEM_PROMPT):
            raise ValueError("Test uses a different adapter, data, revision, prompt or decode configuration")
        adapters = {"qlora": args.adapter}

    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "protocol.json"
    protocol = {
        "split": args.split, "data_manifest_sha256": manifest_sha, "model_revision": MODEL_REVISION,
        "model_index_sha256": digest(args.model / "model.safetensors.index.json"),
        "system_prompt": SYSTEM_PROMPT, "decode": DECODE,
        "adapters": {name: digest(path / ADAPTER) for name, path in adapters.items()},
    }
    if args.split == "test" and selection["model_index_sha256"] != protocol["model_index_sha256"]:
        raise ValueError("Test base weight index does not match dev")
    if diagnostic_sha:
        protocol["diagnostic_cases_sha256"] = diagnostic_sha
    if lock.exists():
        raise FileExistsError(f"Choose an unused prediction output directory: {args.output}")
    write_json(lock, protocol)
    torch = setup_gpu(args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    from peft import PeftModel

    model, tokenizer = load_base(args.model)
    model.eval()
    sequences = [prompt_ids(tokenizer, row) for row in rows]
    queries = [{"id": row["id"], "queries": {"raw": row["follow_up"]}} for row in rows]
    lengths = defaultdict(list)
    for index, sequence in enumerate(sequences):
        lengths[len(sequence)].append(index)
    batch_size = DECODE["batch_size"]
    batches = [ids[start:start + batch_size]
               for _, ids in sorted(lengths.items()) for start in range(0, len(ids), batch_size)]
    for name, path in {"base": None, **adapters}.items():
        if path is not None:
            if isinstance(model, PeftModel):
                model.load_adapter(str(path), adapter_name=name, is_trainable=False)
                model.set_adapter(name)
            else:
                model = PeftModel.from_pretrained(model, str(path), adapter_name=name, is_trainable=False)
            model.eval()
        generate = generator(model, tokenizer, torch, DECODE)
        if args.split == "dev" and name == "base":
            # Compare an unpadded pair against unbatched decoding before using this protocol.
            pair = next((ids[:2] for ids in batches if len(ids) >= 2), [])
            if pair:
                first = [sequences[index] for index in pair]
                together = generate(first)
                separate = [generate([item])[0] for item in first]
                if together != separate:
                    raise RuntimeError(f"Same-length batch disagreement: {together!r} vs {separate!r}")
                print(json.dumps({"event": "same_length_batch_check", "n": len(pair)}), flush=True)
        start = time.monotonic()
        processed = 0
        for batch in batches:
            outputs = generate([sequences[index] for index in batch])
            for index, text in zip(batch, outputs, strict=True):
                queries[index]["queries"][name] = text
            processed += len(batch)
            print(json.dumps({"event": "batch", "split": args.split, "method": name,
                              "count": processed, "total": len(rows),
                              "seconds": round(time.monotonic() - start, 2)}), flush=True)
        write_jsonl(args.output / f"rewrites-{name}.jsonl",
                    ({"id": row["id"], "rewrite": row["queries"][name]} for row in queries))
    summary, ranked = measure(rows, corpus, queries)
    summary["data_manifest_sha256"] = manifest_sha
    if diagnostic_sha:
        summary["diagnostic_cases_sha256"] = diagnostic_sha
    write_jsonl(args.output / "predictions.jsonl", queries)
    write_jsonl(args.output / "ranking.jsonl", ranked)
    write_json(args.output / "metrics.json", summary)
    if args.split == "dev":
        best = max(CANDIDATES, key=summary["nDCG@10"].__getitem__)
        manifest = {key: value for key, value in protocol.items() if key not in {"split", "adapters"}}
        write_json(args.output / "selection.json", {
            **manifest, "checkpoint": best, "adapter_sha256": protocol["adapters"][best],
            "rule": "highest dev nDCG@10; ties choose earlier checkpoint",
            "candidates": {name: summary["nDCG@10"][name] for name in CANDIDATES},
            "dev_base": summary["nDCG@10"]["base"],
        })
    print(json.dumps({"event": "complete", "split": args.split, **summary}, ensure_ascii=False), flush=True)


def rewrite(args):
    import os
    from peft import PeftModel
    from train_qlora import load_base, prompt_ids, setup_gpu

    example = read_json(args.dialogue)
    torch = setup_gpu(args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    model, tokenizer = load_base(args.model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    generate = generator(model, tokenizer, torch, DECODE)
    query = generate([prompt_ids(tokenizer, example)])[0]
    if getattr(args, "version_order", False):
        from version_order import correct_version_order

        query = correct_version_order(example["history"], example["follow_up"], query)
    print(query)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")

    def data_options(command):
        command.add_argument("--data-dir", type=Path, default=ROOT / "data")
        command.add_argument("--split", choices=("dev", "test"), required=True)
        command.add_argument("--diagnostic-cases", type=Path,
                             help="Optional labeled cases evaluated with the same frozen corpus")

    def model_options(command):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--adapter", type=Path)
        command.add_argument("--gpu", help="The same single CUDA device set in CUDA_VISIBLE_DEVICES")

    cpu = commands.add_parser("score", help="Replay scores from saved predictions and the fixed corpus")
    data_options(cpu)
    cpu.add_argument("--predictions", type=Path, required=True)
    cpu.add_argument("--history-baselines", action="store_true",
                     help="Score user-only and full-history concatenation with the same BM25")
    cpu.add_argument("--output", type=Path)
    cpu.set_defaults(handler=score)

    gpu = commands.add_parser("predict", help="Generate and score rewrites with one GPU")
    data_options(gpu)
    model_options(gpu)
    gpu.add_argument("--train-run", type=Path)
    gpu.add_argument("--selection", type=Path)
    gpu.add_argument("--output", type=Path, required=True)
    gpu.set_defaults(handler=predict)

    demo = commands.add_parser("rewrite", help="Rewrite one dialogue")
    model_options(demo)
    demo.add_argument("--dialogue", type=Path, required=True)
    demo.add_argument("--version-order", action="store_true",
                      help="Correct explicit ordinal references in same-project version lists")
    demo.set_defaults(handler=rewrite)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
