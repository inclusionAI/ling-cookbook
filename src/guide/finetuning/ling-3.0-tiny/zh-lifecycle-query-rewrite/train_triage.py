"""Shared training utilities and the original projection control. Run train_sets.py to train."""
from triage import WIDTH, prefix, order, selected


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
