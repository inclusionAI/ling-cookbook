"""Validation and locked test stages. All runs reuse the same quantized causal model."""

import argparse
import gc
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from corpus import read, save, sha
from extract import batches, get_inputs, run_split, tokens
from ling import Guard, load_model, projection_last, vram
from scoring import publish_eval
from train import evaluate, load_cache, train_one

ARMS = ["tuned", "random_drop", "no_competitors"]


def settings(a):
    return dict(
        data=a.data,
        features=Path(a.features),
        out=Path(a.out),
        **read(getattr(a, "recipe", None) or Path(__file__).with_name("recipe.json")),
    )


def unload(peft):
    net = peft.base_model.unload()
    if hasattr(net, "peft_config"):
        delattr(net, "peft_config")
    net.eval()
    net.requires_grad_(False)
    if any("lora_" in n for n, p in net.named_parameters()):
        raise RuntimeError("Adapter not fully removed")
    return net


def reload_check(model, guard, a, tag, split, expected=None):
    from peft import PeftModel

    base = Path(a.out) / tag / "adapter"
    peft = PeftModel.from_pretrained(
        model, str(base.resolve()), local_files_only=True, is_trainable=False
    ).eval()
    cache = load_cache(a.features, split)
    out = evaluate(model, guard, cache)
    stats = {}
    if expected is not None:
        stats["reload_max_delta"] = float(abs(out - expected).max())
        stats["reload_decision_disagreements"] = int(np.sum(out.argmax(1) != expected.argmax(1)))
        if stats["reload_max_delta"] > 0.3:
            raise ValueError("Adapter reload mismatch")
    if tag == "tuned":
        p = Path(a.features) / split
        data = tokens(p)
        budget = read(p / "runtime.json")["batch_tokens"]
        packs = list(batches(data[0], budget))
        diffs = []
        wrong = 0
        count = 0
        for idx in (packs[0], packs[len(packs) // 2], packs[-1]):
            guard.watch()
            batch, lengths = get_inputs(data, idx, model.config.pad_token_id)
            direct = projection_last(model, batch, lengths, False)["logits"].cpu().numpy()
            diffs.append(float(abs(direct - out[idx]).max()))
            wrong += int((direct.argmax(1) != out[idx].argmax(1)).sum())
            count += len(idx)
        stats.update(n=count, full_vs_cache_max_delta=max(diffs), decision_disagreements=wrong)
        print("Full path check", split, stats, flush=True)
        if max(diffs) > 0.35 or wrong > max(1, 0.01 * count):
            raise ValueError("Cached vs full logit discrepancy")
    save(Path(a.out) / tag / (split + "_check.json"), stats)
    return unload(peft), out


def register(out, arms=ARMS):
    # Freeze the winning checkpoints chosen on validation before running any test inference.
    return {
        tag: dict(
            adapter_sha=sha(out / tag / "adapter" / "adapter_model.safetensors"),
            adapter_config_sha=sha(out / tag / "adapter" / "adapter_config.json"),
            config_sha=sha(out / tag / "config.json"),
            selection=read(out / tag / "selection.json"),
        )
        for tag in arms
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "fit", "test", "probe"])
    p.add_argument("--data", default="data")
    p.add_argument("--features", default="features")
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--recipe", help="Override recipe.json for a separate validation run")
    p.add_argument("--budget", type=int, default=3072)
    a = p.parse_args()
    f = Path(a.features)
    out = Path(a.out)
    start = time.monotonic()
    if a.stage == "test" and register(out) != read(out / "frozen.json"):
        raise RuntimeError("Run the validation and freeze step first")
    if a.stage == "test" and read(f / "test/info.json").get("prompt_mode", "plain") != read(
        out / "tuned/config.json"
    ).get("prompt_mode", "plain"):
        raise ValueError("Use the selected prompt mode on the held-out set")
    guard = Guard()
    model = load_model(a.model, guard)
    if a.stage in ("extract", "probe"):
        for split in ["validation", "train"]:
            run_split(model, guard, f / split, a.budget, a.stage == "probe")
            if a.stage == "probe":
                return
        publish_eval(a.data, a.features, "validation", out, {})
    if a.stage == "fit":
        train = load_cache(f, "train")
        dev = load_cache(f, "validation")
        config = settings(a)
        results = {}
        control = ["dense_control"] if config.get("mode") == "mla" else []
        for tag in ["smoke"] + ARMS + control:
            guard.watch(force=True)
            if tag == "smoke":
                if not (out / "smoke/report.json").is_file():
                    fit = train_one(
                        model,
                        guard,
                        SimpleNamespace(**config, variant="tuned", smoke=True),
                        train,
                        dev,
                    )
                    model = unload(fit)
                    del fit
                curve = read(out / "smoke/report.json")["loss_curve"]
                if not curve[-1][1] < curve[0][1]:
                    raise RuntimeError("Check smoke training loss")
                continue
            if not (out / tag / "complete.json").exists():
                opts = dict(config, variant=tag, smoke=False)
                if tag == "dense_control":
                    opts.update(mode="dense", matched_dense=True, variant="tuned")
                fit = train_one(model, guard, SimpleNamespace(**opts), train, dev)
                model = unload(fit)
                del fit
                save(
                    out / tag / "complete.json",
                    {"sha": sha(out / tag / "adapter" / "adapter_model.safetensors")},
                )
            model, v = reload_check(
                model, guard, a, tag, "validation", np.load(out / tag / "validation.npy")
            )
            results[tag] = v
            gc.collect()
        publish_eval(a.data, a.features, "validation", out, results)
        save(out / "frozen.json", register(out))
    if a.stage == "test":
        run_split(model, guard, f / "test", a.budget)
        outputs = {}
        for tag in ARMS:
            model, arr = reload_check(model, guard, a, tag, "test")
            outputs[tag] = arr
            np.save(out / tag / "test.npy", arr)
        publish_eval(a.data, a.features, "test", out, outputs)
    save(
        out / (a.stage + "_runtime.json"),
        dict(last_session_s=round(time.monotonic() - start, 2), **vram()),
    )


if __name__ == "__main__":
    main()
