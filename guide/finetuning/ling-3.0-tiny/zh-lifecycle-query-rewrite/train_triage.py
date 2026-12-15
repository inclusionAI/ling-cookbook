"""CPU-only fitting of a two-view report head and a three-bin lookup model."""
import argparse
from pathlib import Path

from triage import (ALPHA, HERE, WIDTH, check, digest, lines, order, prefix, probabilities,
                    read, schedule, selected, states, write)


def repository(item):
    return item["urls"][0].split("github.com/")[1].split("/issues/")[0].lower()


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


def train(data, cache, cfg):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    rows = lines(data / "dev-inputs.jsonl")
    labels = lines(data / "development.jsonl")
    check(cfg["scheduler"] == ALPHA, "Changing the scheduler invalidates this comparison")
    check(all(r["id"] == t["id"] for r, t in zip(rows, labels, strict=True)), "Label alignment")
    views = [v for pair in states(rows, cache) for v in pair]
    x = torch.tensor([v[0] for v in views], dtype=torch.float64)
    margins = torch.tensor([v[1] for v in views], dtype=x.dtype)
    y = torch.tensor([int(b) for r in labels for b in r["gold"]], dtype=x.dtype)
    groups = [int(digest(repository(r).encode()), 16) % cfg["folds"] for r in labels]
    logged = [i for i, t in enumerate(labels) if t["ranks"] is not None]
    inputs, refs = [rows[i] for i in logged], [labels[i] for i in logged]
    rates = []
    masks = []
    for k in range(cfg["folds"]):
        train_ids = [j for j, g in enumerate(groups) if g != k]
        rates.append(recovery([rows[j] for j in train_ids], [labels[j] for j in train_ids], cfg["smoothing"]))
        masks.append((torch.tensor(groups) == k).repeat_interleave(2))

    best = None
    grid = []
    for contrast in cfg["contrast"]:
        u = x - contrast * x.reshape(-1, 2, WIDTH).flip(1).reshape_as(x)
        for penalty in cfg["l2"]:
            held = torch.empty_like(y)
            for mask in masks:
                head = fit(u[~mask], margins[~mask], y[~mask], penalty, contrast, cfg["iterations"])
                held[mask] = (u[mask] @ x.new_tensor(head["delta"]) +
                              margins[mask] @ x.new_tensor(head["scales"]) + head["bias"])
            for temp in cfg["temperatures"]:
                scores = (held / temp).reshape(-1, 2).tolist()
                queues = [schedule(probabilities(scores[j], rows[j], rates[groups[j]])) for j in logged]
                area = coverage(inputs, refs, queues)
                plain = coverage(inputs, refs, [schedule(probabilities(scores[j], rows[j])) for j in logged])
                grid.append(dict(l2=penalty, contrast=contrast, temperature=temp, area=area, plain=plain))
                if best is None or (area, plain) > best[:2]:
                    best = area, plain, grid[-1], scores
            print("Completed", contrast, penalty, "best out-of-fold mean", round(best[0], 4), flush=True)
    _, _, params, scores = best
    contrast = params["contrast"]
    u = x - contrast * x.reshape(-1, 2, WIDTH).flip(1).reshape_as(x)
    head = fit(u, margins, y, params["l2"], contrast, cfg["iterations"])
    for k in ("delta", "scales"):
        head[k] = [v / params["temperature"] for v in head[k]]
    head["bias"] /= params["temperature"]
    model = dict(head=head, cutoff=select_cutoff(scores, labels, cfg["cutoffs"]),
                 rates=recovery(rows, labels, cfg["smoothing"]), selection=params)
    return model, grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "records")
    p.add_argument("--states", type=Path)
    p.add_argument("--output", type=Path, default=Path("refit.json"))
    p.add_argument("--config", type=Path, default=HERE / "config.json")
    args = p.parse_args()
    model, grid = train(args.data, args.states or args.data / "dev.bin", read(args.config))
    write(args.output, model)
    write(args.output.with_suffix(".grid.json"), grid)
    print(model["selection"], model["rates"], model["cutoff"])


if __name__ == "__main__":
    main()
