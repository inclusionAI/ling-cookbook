# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Generate frozen public-scenario rewrites with one request per CUDA batch."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from evaluate import ADAPTER, DECODE, digest, frozen_inputs, generator, read_json, read_jsonl, write_json, write_jsonl
from train_qlora import MODEL_REVISION, SYSTEM_PROMPT, load_base, prompt_ids, setup_gpu


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--cases", type=Path, default=ROOT / "public-scenarios.jsonl")
    parser.add_argument("--protocol", type=Path, default=ROOT / "public-scenarios-protocol.json")
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    parser.add_argument("--allocator-gib", type=float, default=11.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.allocator_gib <= 0:
        parser.error("--allocator-gib must be positive")

    _, _, manifest_sha = frozen_inputs(args.data_dir, "test")
    selection = read_json(args.selection)
    protocol = read_json(args.protocol)
    if (selection["data_manifest_sha256"] != manifest_sha
            or protocol["data_manifest_sha256"] != manifest_sha
            or protocol["cases_sha256"] != digest(args.cases)
            or selection["model_revision"] != MODEL_REVISION
            or selection["model_index_sha256"] != digest(args.model / "model.safetensors.index.json")
            or selection["adapter_sha256"] != digest(args.adapter / ADAPTER)
            or selection["system_prompt"] != SYSTEM_PROMPT or selection["decode"] != DECODE):
        raise ValueError("The cases, selected adapter, data, base or decoder differ from the frozen protocol")

    cases = read_jsonl(args.cases)
    if len(cases) != protocol["n"]:
        raise ValueError("Unexpected public scenario count")
    args.output.mkdir(parents=True, exist_ok=False)
    torch = setup_gpu(args.gpu)
    requested = args.allocator_gib * 1024**3
    total = torch.cuda.get_device_properties(0).total_memory
    free, _ = torch.cuda.mem_get_info()
    if free < requested + 1024**3:
        raise RuntimeError("The reserved CUDA budget is currently unavailable")
    torch.cuda.set_per_process_memory_fraction(min(1.0, requested / total), 0)
    from peft import PeftModel

    model, tokenizer = load_base(args.model)
    sequences = [prompt_ids(tokenizer, case) for case in cases]
    max_prompt = protocol["generation"]["max_prompt_tokens"]
    if any(len(sequence) > max_prompt for sequence in sequences):
        raise ValueError("One of the frozen histories exceeds the measured prompt budget")
    predictions = [{"id": row["id"], "queries": {"raw": row["follow_up"]}} for row in cases]
    for name in ("base", "qlora"):
        if name == "qlora":
            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        model.eval()
        generate = generator(model, tokenizer, torch, DECODE)
        start = time.monotonic()
        for prediction, sequence in zip(predictions, sequences):
            prediction["queries"][name] = generate([sequence])[0]
        torch.cuda.synchronize()
        print(json.dumps({"generated":name,"n":len(sequences),"seconds":round(time.monotonic()-start,2)}),flush=True)
    runtime = {
        "n":len(cases),
        "batch_size":1,
        "cases_sha256":protocol["cases_sha256"],
        "adapter_sha256":selection["adapter_sha256"],
        "model_revision":MODEL_REVISION,
        "max_prompt_tokens":max(map(len,sequences)),
        "max_new_tokens":DECODE["max_new_tokens"],
        "peak_allocated_MiB":round(torch.cuda.max_memory_allocated()/1024**2),
        "peak_reserved_MiB":round(torch.cuda.max_memory_reserved()/1024**2),
        "allocator_limit_GiB":args.allocator_gib,
    }
    write_jsonl(args.output/"public-scenarios-predictions.jsonl",predictions)
    write_json(args.output/"public-scenarios-runtime.json",runtime)
    print(json.dumps(runtime),flush=True)


if __name__ == "__main__":
    main()
