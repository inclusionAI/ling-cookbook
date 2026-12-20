"""Five-candidate duplicate selection, rejection and order sensitivity."""

from math import isfinite

SLOTS = "ABCDE"
# After a left rotation the first candidate (new A) was originally B.
TO_ORIGINAL = dict(zip(SLOTS, SLOTS[1:] + SLOTS[:1]))
TO_ORIGINAL["N"] = "N"
TO_ROTATED = {old: new for new, old in TO_ORIGINAL.items()}


def pointwise(margins, threshold=0.0) -> str:
    """Choose the unique highest Y-minus-N score strictly above the threshold."""
    scores = list(margins)
    if len(scores) != len(SLOTS) or not all(map(isfinite, scores)):
        raise ValueError("expected five finite candidate scores")
    if not isfinite(threshold):
        raise ValueError("expected a finite threshold")
    best = max(scores)
    if best <= threshold or scores.count(best) > 1:
        return "N"
    return SLOTS[scores.index(best)]


def _validate(labels, n):
    if len(labels) != n:
        raise ValueError(f"expected {n} predictions, got {len(labels)}")
    if any(label not in TO_ORIGINAL for label in labels):
        raise ValueError("labels and predictions must be A, B, C, D, E or N")


def _left(values):
    if len(values) != len(SLOTS):
        raise ValueError("expected five candidates and their matching IDs")
    return values[1:] + values[:1]


def rotate(row) -> dict:
    """Return a left-rotated candidate list with its gold label remapped."""
    label = row["label"]
    _validate([label], 1)
    result = {**row, "label": TO_ROTATED[label], "candidates": _left(row["candidates"])}
    if "candidate_ids" in row:
        result["candidate_ids"] = _left(row["candidate_ids"])
    if "bm25_scores" in row:
        result["bm25_scores"] = _left(row["bm25_scores"])
    if "bm25_top1" in row:
        result["bm25_top1"] = TO_ROTATED[row["bm25_top1"]]
    return result


def _rate(count, total):
    return count / total if total else None


def accepted_stats(rows, predictions):
    """Among explicit choices, count incorrect matches even on covered queries."""
    _validate(predictions, len(rows))
    selected = sum(p != "N" for p in predictions)
    correct = sum(p != "N" and p == r["label"] for p, r in zip(predictions, rows))
    return {"selected": selected, "precision": _rate(correct, selected)}


def summarize(rows, predictions, rotated_predictions=None) -> dict:
    """Score each query once. Gold N means the match is absent from the list.

    Use raw predictions from the rotated prompts. Accuracy and order consistency
    use all n rows. Selection accuracy uses covered rows, false selection uses
    missing rows, and balanced accuracy requires both groups.
    """
    n = len(rows)
    gold = [row["label"] for row in rows]
    _validate(gold, n)
    _validate(predictions, n)
    missing = gold.count("N")
    covered = n - missing
    correct = sum(g == p for g, p in zip(gold, predictions))
    rejected = sum(g == p == "N" for g, p in zip(gold, predictions))
    selection = _rate(correct - rejected, covered)
    balanced = (selection + rejected / missing) / 2 if covered and missing else None

    consistency = rotated_accuracy = None
    if rotated_predictions is not None:
        _validate(rotated_predictions, n)
        mapped = [TO_ORIGINAL[p] for p in rotated_predictions]
        consistency = _rate(sum(p == r for p, r in zip(predictions, mapped)), n)
        rotated_accuracy = _rate(sum(g == r for g, r in zip(gold, mapped)), n)

    return {
        "n": n,
        "covered": covered,
        "missing": missing,
        "accuracy": _rate(correct, n),
        "retrieval_coverage": _rate(covered, n),
        "selection_accuracy": selection,
        "false_selection_rate": _rate(missing - rejected, missing),
        "balanced_accuracy": balanced,
        "rotation_consistency": consistency,
        "rotated_accuracy": rotated_accuracy,
    }
