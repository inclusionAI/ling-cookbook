"""Re-evaluate a saved adapter with the full model, without training or a prefix cache."""

import argparse
import time
from pathlib import Path

from audit import link_stats, paired
from corpus import lines, questions, save, sha, write
from infer import infer, inspect_adapter, parse, record
from ling import Guard, load_model, vram
from metrics import dataset, decode, prop_vocab, rows_of, score


def synthetic(model, guard, tok, out, name, a):
    input_path = Path(a.examples)
    xs = [parse(row) for row in lines(input_path)]
    pred, margins = infer(model, guard, tok, xs, a.budget, a.prompt_mode)
    write(
        out / (name + "_examples.jsonl"),
        (record(x, pred[x["uid"]], margins[x["uid"]], name) for x in xs),
    )
    print("Examples", name, len(xs), sum(map(len, pred.values())), "predicted links", flush=True)


def run(a):
    from peft import PeftModel
    from transformers import AutoTokenizer

    start = time.monotonic()
    adapter = inspect_adapter(a.adapter, a.prompt_mode)
    out = Path(a.out)
    guard = Guard()
    model = load_model(a.model, guard)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False, local_files_only=True)
    info = {"adapter_sha": sha(Path(adapter) / "adapter_model.safetensors"), "budget": a.budget}
    if not a.examples_only:
        xs = lines(Path(a.data) / (a.split + ".input.jsonl"))
    results = {}
    synthetic_contrasts = {}
    for name in ["base", "tuned"]:
        guard.watch(force=True)
        if name == "tuned":
            peft = PeftModel.from_pretrained(
                model, adapter, local_files_only=True, is_trainable=False
            ).eval()
            if peft.get_base_model() is not model:
                raise RuntimeError("Unexpected PEFT base")
        synthetic(model, guard, tok, out, name, a)
        if a.contrast:
            from contrast import suite

            examples, _ = suite()
            _, checks = infer(model, guard, tok, examples, a.budget, a.prompt_mode)
            synthetic_contrasts[name] = dict(checks)
            print("Separate minimal pairs", name, len(checks), "sentences", flush=True)
        if a.examples_only:
            continue
        pred, margins = infer(model, guard, tok, xs, a.budget, a.prompt_mode)
        results[name] = pred
        write(out / (a.split + "_" + name + ".jsonl"), rows_of(xs, pred))
        write(
            out / (a.split + "_" + name + "_decisions.jsonl"),
            (dict(uid=x["uid"], decisions=margins[x["uid"]]) for x in xs),
        )
        print(
            "Inferred", name, len(xs), sum(map(len, pred.values())), "predicted links", flush=True
        )
    if not a.examples_only:
        train = lines(Path(a.data) / "train.input.jsonl")
        xs, gold = dataset(a.data, a.split)
        for name, pred in results.items():
            info[name] = score(xs, gold, pred, seen_props=prop_vocab(train))
            info[name]["extra"] = link_stats(xs, gold, pred, train)
            print(a.split, name, info[name]["metrics"]["all"], flush=True)
            if a.compare:
                cached, issues = decode(
                    xs, lines(Path(a.compare) / (a.split + "_" + name + ".jsonl"))
                )
                if any(issues.values()):
                    raise ValueError("Invalid predictions in comparison folder")
                changes = sum(len(pred[x["uid"]] ^ cached[x["uid"]]) for x in xs)
                info[name]["cache_disagreements"] = changes
                info[name]["decision_count"] = sum(1 for q in questions(xs))
                print("Cache differences", name, changes, flush=True)
        info["contrast"] = paired(xs, gold, results["base"], results["tuned"])
    if a.contrast:
        from contrast import produce, verify

        guard.watch(force=True)
        contrast = produce(a.data, synthetic_contrasts, adapter, a.prompt_mode)
        verify(contrast)
        save(out / "contrast.json", contrast)
    save(
        out / ("examples_check.json" if a.examples_only else a.split + "_direct.json"),
        {**info, **vram(), "wall_seconds": round(time.monotonic() - start, 2)},
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--adapter", required=True)
    a.add_argument("--model", default="Ling-3.0-tiny")
    a.add_argument("--prompt-mode", choices=["plain", "context"], default="context")
    a.add_argument("--data", default="data")
    a.add_argument("--out", default="direct")
    a.add_argument("--budget", type=int, default=3072)
    a.add_argument("--split", choices=["validation", "test"], default="test")
    a.add_argument("--examples", default=str(Path(__file__).with_name("examples.jsonl")))
    a.add_argument("--examples-only", action="store_true")
    a.add_argument(
        "--contrast",
        action="store_true",
        help="Extra synthetic check. Needs train data for CPU control.",
    )
    a.add_argument("--compare", help="Optional folder containing the cached predictions")
    args = a.parse_args()
    if args.compare and Path(args.compare).resolve() == Path(args.out).resolve():
        raise ValueError("Keep the original predictions in a separate directory")
    run(args)
