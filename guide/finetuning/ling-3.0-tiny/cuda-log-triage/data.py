"""Generate deterministic synthetic logs with trace-family-disjoint splits."""

import argparse
import hashlib
import json
import random
from pathlib import Path

CATEGORIES = (
    "out_of_memory",
    "cuda_runtime",
    "dtype_mismatch",
    "triton_compile",
    "distributed_timeout",
    "unknown",
)

# Each tuple is a different diagnostic template. The last two for each category
# are reserved for tests. All text is synthetic and uses no real system logs.
TRACES = {
    "out_of_memory": (
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate {mib} MiB.",
        "RuntimeError: CUDA error: out of memory while allocating optimizer state",
        "torch.cuda.OutOfMemoryError: allocator cannot reserve {mib} MiB for backward",
        "CUBLAS_STATUS_ALLOC_FAILED: GPU allocation of {mib} MiB failed for the workspace",
        "allocator: OOM on device {gpu}, memory request {mib} MiB exceeds the available pool",
    ),
    "cuda_runtime": (
        "RuntimeError: Found no NVIDIA driver on your system",
        "CUDA initialization: the installed NVIDIA driver is too old for this CUDA runtime",
        "CUDA driver error: CUDA_ERROR_SYSTEM_DRIVER_MISMATCH during cuInit",
        "cudaGetDeviceCount failed: no CUDA-capable device is detected",
        "CUDA runtime startup failed: driver version is insufficient for CUDA runtime version",
    ),
    "dtype_mismatch": (
        "RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float",
        "RuntimeError: expected scalar type Half but found Float",
        "RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.BFloat16Tensor) must match",
        "attention received query dtype torch.bfloat16 and key dtype torch.float32; operands must share one dtype",
        "RuntimeError: expected all tensors in this operation to use torch.float16; bias is torch.float32",
    ),
    "triton_compile": (
        "triton.compiler.errors.CompilationError: blocked layout is incompatible with dot operands",
        "Triton compilation failed in TTGIR lowering: cannot convert the requested layout",
        "triton.runtime.errors.OutOfResources: shared memory required {mib} KiB exceeds device limit during compilation",
        "ptxas fatal: illegal instruction emitted while assembling the Triton kernel",
        "MLIR pass TritonGPUToLLVM failed during JIT compilation with a vector conversion error",
    ),
    "distributed_timeout": (
        "[Rank {gpu}] Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)",
        "torch.distributed.DistStoreError: timed out waiting for clients at rendezvous",
        "ProcessGroupNCCL: timed out waiting for collective completion on rank {gpu}",
        "torch.distributed: broadcast synchronization exceeded the configured deadline on rank {gpu}",
        "Distributed barrier on rank {gpu} exceeded the collective timeout",
    ),
    "unknown": (
        "worker exited with status 1; stderr was not captured",
        "runner stopped before reporting the result",
        "job ended unexpectedly; no traceback available",
        "supervisor reported a nonzero worker exit code; diagnostic details unavailable",
        "training was interrupted after startup; the failure message is missing",
    ),
}

CONTEXT = (
    "INFO CUDA device selected for this attempt",
    "INFO precision config: BF16, accumulation enabled",
    "INFO Triton kernel cache initialized",
    "INFO distributed setup: rank {gpu}, process group ready",
    "INFO allocator warmup requested {mib} MiB successfully",
    "INFO input batch loaded from the test fixture",
    "INFO prior OOM report was cleared before this run",
    "INFO single-rank smoke check passed",
)
TAIL = (
    "ERROR worker returned a nonzero exit status",
    "INFO training process is shutting down",
    "INFO diagnostics collection complete",
)


def build_rows(seed):
    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    for category, traces in TRACES.items():
        for template, diagnostic in enumerate(traces):
            if template < 2:
                split, count = "train", 40
            elif template == 2:
                split, count = "validation", 12
            else:
                split, count = "test", 8
            for n in range(count):
                params = {"gpu": rng.randrange(4), "mib": rng.randrange(96, 1600, 16)}
                lines = [f"INFO run={rng.getrandbits(48):012x} step={rng.randrange(100, 20000)}"]
                lines.extend(item.format(**params) for item in rng.sample(CONTEXT, rng.randint(2, 5)))
                slot = rng.randint(1, len(lines))
                lines.insert(slot, diagnostic.format(**params))
                lines.append(rng.choice(TAIL))
                splits[split].append({
                    "id": f"{split}-{category}-{template}-{n:03d}",
                    "template_id": f"{category}-{template}",
                    "log": "\n".join(lines),
                    "answer": {"category": category, "evidence_lines": [] if category == "unknown" else [slot + 1]},
                })
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path, rows):
    Path(path).write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/data"))
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "splits": {}}
    for split, rows in build_rows(args.seed).items():
        path = args.out_dir / f"{split}.jsonl"
        write_jsonl(path, rows)
        manifest["splits"][split] = {
            "rows": len(rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "template_ids": sorted({row["template_id"] for row in rows}),
        }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: info["rows"] for name, info in manifest["splits"].items()}))


if __name__ == "__main__":
    main()
