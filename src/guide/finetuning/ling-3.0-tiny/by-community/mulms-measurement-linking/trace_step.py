"""Recreate one real training example. No evaluation data or new adapter files are written."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
from attention import adapt
from corpus import VALUE, prompt, read, save, sha
from experiment import unload
from ling import Guard, load_model, vram
from scoring import pairs
from train import decisions, load_cache, supervised

UID = "electrolysis_03:31763:31874"
EDGE = (2, VALUE, 3)


def training_example(data, features):
    _, refs, order = pairs(data, "train", features)
    cfg = read(Path(features) / "train/info.json")
    if cfg["prompt_mode"] != "context" or cfg["class_ids"] != [32, 33]:
        raise ValueError("Use the selected context inputs")
    found = [u for u, (x, i, j, k) in enumerate(order) if x["uid"] == UID and (i, k, j) == EDGE]
    if len(found) != 1 or EDGE not in refs[UID]:
        raise ValueError("Use the fixed public training split")
    row = found[0]
    print("Actual training question", row, prompt(*order[row]), flush=True)
    return row, supervised(refs, order, "tuned", 42)


def inspect_scores(logits, target):
    import torch

    a, b = logits.detach().float().cpu()
    p = torch.softmax(torch.stack((a, b)), dim=-1)
    return dict(
        logits=[float(a), float(b)],
        probabilities=p.tolist(),
        prediction="A" if a > b else "B",
        expected="AB"[target],
        loss=float(-torch.log(p[target])),
        derivative_logits=[float(v) - int(j == target) for j, v in enumerate(p)],
    )


def snapshot(named, grads):
    """Choose one large single-example derivative to illustrate direction and batch effects."""
    import torch

    j = max(range(len(named)), key=lambda i: float(grads[i].detach().abs().max()))
    name, p = named[j]
    location = int(torch.argmax(grads[j].detach().abs()))
    pos = tuple(map(int, np.unravel_index(location, tuple(p.shape))))
    return (
        dict(
            name=name,
            index=list(pos),
            before=float(p[pos].detach()),
            single_contribution=float(grads[j].detach()[pos]),
        ),
        p,
        pos,
    )


def sample_step(model, net, params, cache, row, target, guard, lr):
    """Didactic control: no dropout. One example only. Discard the entire adapter afterwards."""
    import torch

    model.eval()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    trajectory = []
    idx = np.asarray([row])
    for step in range(1, 11):
        guard.watch()
        opt.zero_grad(set_to_none=True)
        logits = decisions(net, cache, idx, True)
        loss = torch.nn.functional.cross_entropy(logits, torch.as_tensor([target], device="cuda"))
        before = inspect_scores(logits[0], target)
        loss.backward()
        param, p, pos = snapshot(named, [p.grad for p in params])
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        param["gradient_after_clipping"] = float(p.grad[pos])
        opt.step()
        param["after"] = float(p[pos].detach())
        with torch.no_grad():
            after = inspect_scores(decisions(net, cache, idx, True)[0], target)
        trajectory.append(
            dict(step=step, lr=lr, grad_norm=float(norm), before=before, param=param, after=after)
        )
        print(
            "One-example study",
            step,
            before["prediction"],
            after["prediction"],
            before["loss"],
            after["loss"],
            param,
            flush=True,
        )
        if after["prediction"] == after["expected"] and after["loss"] < before["loss"]:
            break
    return trajectory


def attach_fresh(net, cfg):
    import torch

    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    return adapt(net, cfg["rank"], cfg["alpha"], cfg["dropout"])


def reproduce(net, cache, row, spec, cfg, run, guard):
    """Replay the real batches and compare to the original log and checkpoint in memory."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    model, pars = attach_fresh(net, cfg)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert all(p is v for (_, p), v in zip(named, pars, strict=True))
    selected, weights, _, yy = spec
    target = int(yy[row])
    batch = cfg["batch"]
    total = math.ceil(len(selected) / batch) * cfg["epochs"]
    warmup = max(1, round(0.06 * total))
    history = read(run / "report.json")["latest_session_trace"]
    milestones = {x[0]: x[1:] for x in history}
    chosen = read(run / "selection.json")["epoch"]
    rng = np.random.default_rng(cfg["seed"])
    opt = torch.optim.AdamW(pars, lr=cfg["lr"], weight_decay=0.01)
    model.eval()
    with torch.no_grad():
        decisions(net, cache, selected[:24], True)

    def clean():
        model.eval()
        with torch.no_grad():
            res = inspect_scores(decisions(net, cache, np.asarray([row]), True)[0], target)
        model.train()
        return res

    step = 0
    details = []
    max_gap = [0.0, 0.0, 0.0]
    before = clean()
    observed = 0
    for epoch in range(1, chosen + 1):
        ids = rng.permutation(selected)
        model.train()
        for j, u in enumerate(range(0, len(ids), batch)):
            guard.watch()
            idx = ids[u : u + batch]
            opt.zero_grad(set_to_none=True)
            t = min(1.0, (step + 1) / warmup) * (
                0.2
                + 0.8
                * 0.5
                * (1 + math.cos(math.pi * max(step - warmup, 0) / max(1, total - warmup)))
            )
            lr = cfg["lr"] * t
            for group in opt.param_groups:
                group["lr"] = lr
            examine = row in idx
            if examine:
                clean_before = clean()
            logits = decisions(net, cache, idx, True)
            per = torch.nn.functional.cross_entropy(
                logits, torch.as_tensor(yy[idx], device="cuda"), reduction="none"
            )
            weighted = per * torch.as_tensor(weights[idx], device="cuda")
            loss = weighted.mean()
            if examine:
                at = int(np.flatnonzero(idx == row)[0])
                grad = torch.autograd.grad(weighted[at] / len(idx), pars, retain_graph=True)
                evidence, p, pos = snapshot(named, grad)
                training = inspect_scores(logits[at], target)
                training["weighted_loss_contribution"] = float(weighted[at].detach() / len(idx))
            loss.backward()
            if examine:
                evidence["batch_gradient_before_clipping"] = float(p.grad[pos])
            norm = float(torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True))
            if examine:
                evidence["batch_gradient_after_clipping"] = float(p.grad[pos])
            opt.step()
            step += 1
            if step in milestones:
                observed += 1
                for k, (a, b) in enumerate(
                    zip((float(loss.detach()), norm, lr), milestones[step], strict=True)
                ):
                    max_gap[k] = max(max_gap[k], abs(a - b))
            if examine:
                evidence["after"] = float(p.detach()[pos])
                evidence["moment1_after"] = float(opt.state[p]["exp_avg"][pos])
                evidence["moment2_after"] = float(opt.state[p]["exp_avg_sq"][pos])
                record = dict(
                    epoch=epoch,
                    batch=j + 1,
                    row_in_batch=at + 1,
                    step=step,
                    batch_size=len(idx),
                    lr=lr,
                    weight=float(weights[row]),
                    observed_in_training=training,
                    eval_before=clean_before,
                    eval_after=clean(),
                    parameter=evidence,
                    batch_loss=float(loss.detach()),
                    grad_norm=norm,
                    logged=milestones.get(step),
                )
                details.append(record)
                print("Replay", epoch, step, record, flush=True)
        details[-1]["epoch_end"] = clean()
        print("Epoch", epoch, "gaps", max_gap, flush=True)
    reference = load_file(str(run / "adapter/adapter_model.safetensors"))
    now = get_peft_model_state_dict(model, save_embedding_layers=False)
    if set(reference) != set(now):
        raise ValueError("Different adapter keys")
    err = max(float((now[k].detach().cpu() - reference[k]).abs().max()) for k in now)
    print("Selected checkpoint", chosen, "max absolute difference", err, flush=True)
    data = dict(
        initial=before,
        records=details,
        checkpoint_epoch=chosen,
        checkpoint_max_delta=err,
        logged_steps_checked=observed,
        max_abs_error_loss_norm_lr=max_gap,
        full_replay_matches=(err == 0 and all(x == 0 for x in max_gap) and observed == step),
    )
    return unload(model), data


def main(a):
    import torch
    from peft import PeftModel

    run = Path(a.runs) / "tuned"
    cfg = read(run / "config.json")
    if cfg["seed"] != 42 or cfg["batch"] != 32 or cfg["mode"] != "mla":
        raise ValueError("This lesson follows only the main run")
    adapter = run / "adapter/adapter_model.safetensors"
    digest = sha(adapter)
    if digest != read(Path(a.runs) / "frozen.json")["tuned"]["adapter_sha"]:
        raise ValueError("Expected the locked main run")
    row, spec = training_example(a.data, a.features)
    target = int(spec[-1][row])
    guard = Guard()
    net = load_model(a.model, guard)
    cache = load_cache(a.features, "train")
    raw = inspect_scores(cache["logits"][row], target)
    model, params = attach_fresh(net, cfg)
    lesson = sample_step(model, net, params, cache, row, target, guard, cfg["lr"])
    net = unload(model)
    del model, params
    summary = dict(index=row, uid=UID, edge=EDGE, adapter_sha=digest, base=raw, isolated=lesson)
    save(a.out, summary)
    net, summary["replay"] = reproduce(net, cache, row, spec, cfg, run, guard)
    guard.watch(force=True)
    official = PeftModel.from_pretrained(
        net, str((run / "adapter").resolve()), local_files_only=True, is_trainable=False
    ).eval()
    with torch.no_grad():
        logits = decisions(official.get_base_model(), cache, np.asarray([row]), True)
    summary["released_adapter"] = inspect_scores(logits[0], target)
    summary["vram"] = vram()
    assert sha(adapter) == digest
    save(a.out, summary)
    print("Exercise complete, frozen adapter unchanged", summary["released_adapter"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--features", default="features")
    p.add_argument("--data", default="data")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="diagnostics/train_example.json")
    main(p.parse_args())
