"""Fit a version-specific Ling projection, then learn first-hit priorities on held-out folds."""
import argparse
from pathlib import Path

from triage import (ALPHA, HERE, WIDTH, check, digest, lines, load_views, order, prefix, probabilities,
                    priority, read, schedule, selected, states, write)


def repository(item):
    return item["urls"][0].split("github.com/")[1].rsplit("/issues/", 1)[0].lower()


def recovery(rows, labels, smoothing):
    counts = {k: [smoothing, 2 * smoothing] for k in ("v", "letter", "other")}
    for row, label in zip(rows, labels, strict=True):
        if label["ranks"] is None:
            continue
        for text, rank in zip(row["turns"], label["ranks"], strict=True):
            bin_counts = counts[prefix(text)]
            bin_counts[0] += int(1 <= rank <= 5)
            bin_counts[1] += 1
    return {k: hits / n for k, (hits, n) in counts.items()}


def fit(x, margins, y, penalty, contrast, steps):
    import torch
    center = x.mean(0)
    scale = (x - center).square().sum(1).mean().sqrt().clamp(min=1e-8)
    mu, sd = margins.mean(0), margins.std(0).clamp(min=1e-8)
    z = torch.cat([(x - center) / scale, (margins - mu) / sd], 1)
    w = torch.zeros(z.shape[1], dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, bias], max_iter=steps, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        ce = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + bias, y, reduction="sum")
        value = ce + penalty * w[:WIDTH].square().sum() + 0.5 * w[WIDTH:].square().sum()
        value.backward()
        return value

    optimizer.step(loss)
    delta = w.detach()[:WIDTH] / scale
    scales = w.detach()[WIDTH:] / sd
    return dict(delta=delta.tolist(), scales=scales.tolist(), residual=contrast,
                bias=float(bias.detach() - center @ delta - mu @ scales))


def coverage(rows, labels, scores):
    # Summing the remaining prefix lengths at each first hit equals the area.
    seq = order(rows, scores)
    found = set()
    area = 0
    for i, slot in enumerate(seq):
        j, k = divmod(slot, 2)
        if j not in found and labels[j]["gold"][k] == "1" and labels[j]["ranks"][k]:
            found.add(j)
            area += len(seq) - i
    return area / len(seq)


def select_cutoff(scores, labels, grid):
    results = []
    for cut in grid:
        exact = strict = 0
        for s, r in zip(scores, labels, strict=True):
            match = selected(s, cut) == r["gold"]
            exact += match
            if match and r["ranks"] and "1" in r["gold"]:
                strict += all(z == "0" or rank > 0 for z, rank in zip(r["gold"], r["ranks"]))
        results.append((strict, exact, -abs(cut), cut))
    minimum = max(r[1] for r in results) - len(labels) // 100
    return max(r for r in results if r[1] >= minimum)[-1]


def fit_projection(x, margins, y, cfg, marked=None, example_weight=None):
    """Fit each normalization on the training side and fold it into the saved weights."""
    import torch
    center = x.mean(0)
    h = (x - center).reshape(len(y), -1, WIDTH // 2)
    if cfg["standardize"]:
        scale = h.std(0).clamp(min=1e-4)
    else:
        scale = torch.ones_like(h[0])
    scale = scale * (h / scale).square().sum(2).mean(0).sqrt()[:, None]
    weight = x.new_tensor(cfg["view_scale"]).repeat_interleave(2)
    scale = (scale * weight.norm() / weight[:, None]).flatten().clamp(min=1e-9)
    mu, sd = margins.mean(0), margins.std(0).clamp(min=1e-8)
    z = torch.cat([(x - center) / scale, (margins - mu) / sd], dim=1)
    width = x.size(1)
    w = torch.zeros(z.size(1), dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w, bias], max_iter=cfg["iterations"], line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        logits = z @ w + bias
        terms = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        ce = terms.sum() if example_weight is None else (terms * example_weight.repeat_interleave(2)).sum()
        if marked is not None:
            # A single failure calls for a preference, even when the two views share most words.
            a, b = logits.reshape(-1, 2).unbind(1)
            first, last = y.reshape(-1, 2).unbind(1)
            direction = first - last
            scale = cfg["contrast"] + marked * cfg["marked_contrast"]
            if example_weight is not None:
                scale = scale * example_weight
            ce = ce + (direction.abs() * scale * torch.nn.functional.softplus(direction*(b-a))).sum()
        value = ce + cfg["penalty"] * w[:width].square().sum() + 0.5 * w[width:].square().sum()
        value.backward()
        return value

    opt.step(loss)
    delta = w.detach()[:width] / scale
    scales = w.detach()[width:] / sd
    return dict(delta=delta.tolist(), scales=scales.tolist(),
                bias=float(bias.detach() - center @ delta - mu @ scales))


def paired_fit(logits, rates, hit, eligible, cfg, trace=None):
    """Minimize a smooth approximation of the two losses over all budget prefixes."""
    import torch
    import torch.nn.functional as F
    p = logits.sigmoid()
    q = p.flip(1)
    design = torch.stack((logits/1.6, torch.ones_like(p), p, q, p*q, p*p, p*p*q, q*q, p*q*q), 2)
    start = logits.new_tensor([1.] + [0.]*8)
    weights = start.clone().requires_grad_()
    both, any_hit = hit.all(1), hit.any(1)
    opt = torch.optim.LBFGS([weights], max_iter=cfg["iterations"], line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        raw = (design @ weights).sigmoid() * rates
        lower = F.one_hot(1 - raw.argmax(1), 2)
        prob = raw * (1 - ALPHA * raw.flip(1) * lower)
        # For each i, approximate rank_i = 1 + count(j whose score exceeds i).
        score = torch.logit(prob.clamp(1e-12, 1-1e-12)).flatten()
        soft = ((score[:, None] - score[None, :]) / cfg["smooth"]).sigmoid()
        ranks = (0.5 + soft.sum(0)).reshape_as(raw)
        # Each unit earlier at the first valid hit adds one covered budget.
        first = F.one_hot(prob.masked_fill(~hit, -1).argmax(1), 2)
        first_rank = (ranks * first).sum(1)
        second_rank = (ranks * (1 - first)).sum(1)
        ordinary = (score.numel() + 1 - first_rank) * any_hit
        # With one required request, only the interval before a false request counts.
        # With two, only budgets from the later request through the end count.
        strict = torch.where(both, score.numel() + 1 - second_rank,
                             (second_rank - first_rank).clamp(min=0)) * eligible
        # The extra term rewards *first* successful requests at small budgets.
        # No gradient comes from the timing of an irrelevant second request here.
        cap = cfg.get("early_fraction", 0.0) * score.numel()
        early = torch.zeros_like(ordinary)
        if cap:
            early = (cap + 1 - first_rank).clamp(min=0) * any_hit
        loss = -(ordinary + cfg["strict_weight"] * strict +
                 cfg.get("early_weight", 0.) * early).sum() / score.numel()
        loss = loss + cfg["shrink"] * (weights - start).square().sum()
        if trace is not None:
            trace.append(float(loss.detach()))
        loss.backward()
        return loss

    opt.step(objective)
    return weights.detach().tolist()


def train(data, cache, cfg, practice_cache=None, omit=None, adapt_cache=None, role_cache=None, practice_roles=None):
    base, log = train_layer(data, cache, cfg, practice_cache, omit)
    from attribution import fit_attribution
    part = {**cfg, **cfg["contrast_layer"]}
    contrast, extra = fit_attribution(data, part, base["rates"], practice_cache, omit,
                                     adapt_cache, role_cache, practice_roles)
    base["contrast_layer"] = contrast
    log["contrast_layer"] = extra
    log["parameters"] += extra["parameters"]
    return base, log


def train_layer(data, cache, cfg, practice_cache=None, omit=None):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    rows = lines(data / "dev-inputs.jsonl")
    labels = lines(data / "development.jsonl")
    check(cfg["scheduler"] == ALPHA, "Changing the scheduler invalidates this comparison")
    check(all(r["id"] == t["id"] for r, t in zip(rows, labels, strict=True)), "Label alignment")
    # Keep the previous historical probabilities unchanged for every system.
    limit = cfg["history"]
    rates = recovery(rows[:limit], labels[:limit], cfg["smoothing"])
    check(rates == read(data / "previous.json")["1053"]["rates"], "Historical rate mismatch")
    from focus_pair import practice
    extra = lines(data / "practice-inputs.jsonl")
    check(extra == practice(rows), "Practice must come from training text only")
    mapping = {r["id"]: r for r in labels}
    original_n = len(rows)
    labels += [mapping[s["id"]] for s in extra]
    rows += extra
    sources = ((rows[:original_n], cache), (extra, practice_cache or data / "practice.bin"))
    views = [v for sample, path in sources for pair in load_views(sample, path, cfg["views"]) for v in pair]
    x = torch.tensor([v[0] for v in views], dtype=torch.float64)
    m = torch.tensor([v[1] for v in views], dtype=x.dtype)
    del views
    y = torch.tensor([int(b) for r in labels for b in r["gold"]], dtype=x.dtype)
    marked = torch.arange(len(labels)) >= original_n
    if omit is not None:
        keep = [i for i, r in enumerate(labels) if int(digest(("omit/"+repository(r)).encode()), 16) % 5 != omit]
        examples = torch.tensor(keep)
        select = torch.stack([2*examples, 2*examples+1], 1).flatten()
        rows, labels = [rows[i] for i in keep], [labels[i] for i in keep]
        x, m, y, marked = x[select], m[select], y[select], marked[examples]
    groups = [int(digest(repository(r).encode()), 16) % cfg["folds"] for r in labels]
    held = torch.empty_like(y)
    for k in range(cfg["folds"]):
        mask = (torch.tensor(groups) == k).repeat_interleave(2)
        model = fit_projection(x[~mask], m[~mask], y[~mask], cfg, marked[~mask[::2]])
        held[mask] = (x[mask] @ x.new_tensor(model["delta"]) +
                      m[mask] @ m.new_tensor(model["scales"]) + model["bias"])
    scores = held.view(-1, 2)
    # Use one ranking record per original. A deterministic fraction uses the harder marked views.
    augmented = {r["id"]: i for i, r in enumerate(rows) if marked[i]}
    logged = [augmented.get(r["id"], i) for i, r in enumerate(labels) if not marked[i] and r["ranks"] is not None]
    prob = x.new_tensor([[rates[prefix(t)] for t in rows[i]["turns"]] for i in logged])
    positive = y.view(-1, 2)[logged].bool()
    hit = (torch.tensor([labels[i]["ranks"] for i in logged]) > 0) & positive
    eligible = hit.any(1) & (hit == positive).all(1)
    trace = []
    weights = paired_fit(scores[logged], prob, hit, eligible, cfg, trace)
    cutoff = select_cutoff(scores.tolist(), labels, cfg["cutoffs"])
    head = fit_projection(x, m, y, cfg, marked)
    out = dict(head=head, priority=weights, cutoff=cutoff, rates=rates, views=cfg["views"])
    audit = dict(folds=groups, logits=scores.tolist(), logged=len(logged), parameters=len(head["delta"]) +
                 len(head["scales"]) + 1 + len(weights))
    audit.update(objective=trace, augmented=len(augmented))
    return out, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "records")
    p.add_argument("--states", type=Path)
    p.add_argument("--practice-states", type=Path)
    p.add_argument("--adapt-states", type=Path)
    p.add_argument("--adapt-roles", type=Path)
    p.add_argument("--practice-roles", type=Path)
    p.add_argument("--output", type=Path, default=Path("refit.json"))
    p.add_argument("--config", type=Path, default=HERE / "config.json")
    args = p.parse_args()
    model, grid = train(args.data, args.states or args.data / "dev.bin", read(args.config), args.practice_states,
                        adapt_cache=args.adapt_states, role_cache=args.adapt_roles, practice_roles=args.practice_roles)
    write(args.output, model)
    write(args.output.with_suffix(".grid.json"), grid)
    print(grid["parameters"], model["rates"], model["cutoff"])


if __name__ == "__main__":
    main()
