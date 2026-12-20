"""Independent query-candidate comparisons. No labels or retrieval ranks in the prompt."""

from metrics import SLOTS
from selector import batches, label_ids, prompt, scores

PAIR_WIDTH = 192


def ordered_indices(row):
    # Stable ordering avoids numerical changes from moving pairs within a batch.
    return sorted(range(5), key=lambda i: row["candidates"][i])


def restore(order, values):
    if sorted(order) != list(range(len(SLOTS))) or len(values) != len(SLOTS):
        raise ValueError("Expected a permutation and five scores")
    restored = [0.0] * len(SLOTS)
    for i, score in zip(order, values):
        restored[i] = score
    return restored


def margins(base, tokenizer, rows, batch_size=8):
    """Return a vector of Y minus N logits in the caller's original slot order."""
    import torch

    ids = label_ids(tokenizer, "YN")
    result = []
    with torch.no_grad():
        for group in batches(rows, batch_size):
            orders = [ordered_indices(r) for r in group]
            prompts = [
                prompt(tokenizer, row, i)
                for row, order in zip(group, orders)
                for i in order
            ]
            logits = scores(base, prompts, ids, pad_to=PAIR_WIDTH)
            diff = (logits[:, 0] - logits[:, 1]).view(-1, 5)
            if not torch.isfinite(diff).all():
                raise ValueError("Non-finite pair score")
            for order, values in zip(orders, diff.tolist()):
                result.append(restore(order, values))
    return result


def check_splits(groups):
    seen = set()
    for rows in groups:
        ids = set()
        for r in rows:
            ids.add(r["id"])
            for number in [
                r.get("query_id"),
                r.get("gold_id"),
                r.get("extra_candidate_id"),
                *r.get("candidate_ids", []),
            ]:
                if number is not None:
                    ids.add(f"{r['repo']}#{number}")
        if seen & ids:
            raise ValueError(
                "Overlapping queries, originals or candidates across splits"
            )
        seen.update(ids)
