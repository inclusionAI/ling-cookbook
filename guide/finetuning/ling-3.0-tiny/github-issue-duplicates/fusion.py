"""Scoring and abstention for five candidates. Does not require PyTorch for replay."""

import math
from dataclasses import dataclass

from metrics import SLOTS


def _vector(values, name):
    if len(values) != 5 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"Expected five finite {name} scores")
    return list(values)


def lexical(row):
    raw = _vector(row["bm25_scores"], "BM25")
    mass = row["query_idf"]
    if not math.isfinite(mass) or mass <= 0 or min(raw) < 0 or max(raw) == 0:
        raise ValueError("Invalid BM25 score or query IDF")
    return [
        [math.log1p(s), s / mass, s / max(raw), 1 / (1 + sum(v > s for v in raw))]
        for s in raw
    ]


def candidates(row, values):
    # Features use only corpus statistics and Y-N margins. Never use the gold rank.
    return [features + [v] for features, v in zip(lexical(row), _vector(values, "LM"))]


def linear(model, inputs):
    if len(inputs) != len(model["weights"]):
        raise ValueError("Wrong feature count")
    y = model["bias"] + math.fsum(w * x for w, x in zip(model["weights"], inputs))
    if not math.isfinite(y):
        raise ValueError("Non-finite prediction")
    return y


def rank_scores(row, values, mode, ranker=None):
    if mode == "bm25":
        return [x[1] for x in lexical(row)]
    if mode == "lm":
        return _vector(values, "LM")
    if mode != "fusion" or not ranker:
        raise ValueError("Missing fusion ranker or invalid scoring mode")
    return [linear(ranker, x) for x in candidates(row, values)]


def gap(scores, i):
    return scores[i] - max(v for j, v in enumerate(scores) if j != i)


def gate_features(row, values, mode, ranks, i, *, compact=False):
    if compact:
        return [ranks[i], gap(ranks, i)]
    features = []
    if mode in ("fusion", "bm25"):
        items = lexical(row)
        logs, norm, relative, _ = zip(*items)
        features.extend([logs[i], norm[i], relative[i], gap(norm, i), gap(logs, i)])
    if mode in ("fusion", "lm"):
        features.extend([values[i], gap(values, i)])
    if mode == "fusion":
        features.extend([gap(ranks, i), float(values[i] == max(values))])
    return features


@dataclass(frozen=True)
class Proposal:
    label: str
    score: float

    def decide(self, threshold):
        if not math.isfinite(threshold):
            raise ValueError("Invalid rejection threshold")
        return self.label if self.score > threshold else "N"


def propose(row, values, model):
    mode = model["mode"]
    scores = rank_scores(row, values, mode, model.get("ranker"))
    best = max(scores)
    if scores.count(best) > 1:
        return Proposal("N", -math.inf)
    i = scores.index(best)
    if model.get("gate"):
        features = gate_features(
            row, values, mode, scores, i, compact=model.get("compact", False)
        )
        best = linear(model["gate"], features)
    return Proposal(SLOTS[i], best)


def decide(row, values, model):
    return propose(row, values, model).decide(model["threshold"])


def controls(rows):
    """Keep relative BM25 features aligned when swapping in the sixth result."""
    for r in rows:
        if r["label"] == "N" or not r.get("extra_candidate"):
            continue
        i = SLOTS.index(r["label"])
        replacement = dict(r, label="N", removed=True, bm25_rank=None)
        for field, backup in [
            ("candidates", "extra_candidate"),
            ("candidate_ids", "extra_candidate_id"),
            ("bm25_scores", "extra_score"),
        ]:
            items = list(r[field])
            items[i] = r[backup]
            replacement[field] = items
        winner = min(
            range(5),
            key=lambda j: (
                -replacement["bm25_scores"][j],
                replacement["candidate_ids"][j],
            ),
        )
        replacement["bm25_top1"] = SLOTS[winner]
        yield replacement


def category(row):
    if row.get("removed"):
        return "removed"
    if row.get("reviewed_unique"):
        if row["label"] != "N" or row.get("gold_id") is not None:
            raise ValueError("A reviewed new issue cannot have an original")
        return "new"
    return "miss" if row["label"] == "N" else "hit"


def calibrate(rows, proposals, cap=0.125):
    """Search decision boundaries on validation. Handle each kind of negative separately."""
    if len(rows) != len(proposals) or not 0 <= cap <= 1:
        raise ValueError("Invalid calibration inputs")
    groups = {k: [] for k in ("hit", "new", "miss", "removed")}
    for r, p in zip(rows, proposals):
        groups[category(r)].append((r["label"], p))
    if not all(groups.values()):
        raise ValueError(
            "Validation needs hits, misses, reviewed new issues, and removals"
        )
    if any(
        not math.isfinite(p.score) and not (p.label == "N" and p.score == -math.inf)
        for p in proposals
    ):
        raise ValueError("Non-finite decision score")
    levels = {p.score for p in proposals if math.isfinite(p.score)}
    if not levels:
        raise ValueError("No unique winners to calibrate")
    # Strict >. The maximum admits no proposal. Also allow an all-accept cutoff.
    levels.add(math.nextafter(min(levels), -math.inf))
    best = None
    for t in sorted(levels):
        errors = {
            k: sum(p.decide(t) != label for label, p in group) / len(group)
            for k, group in groups.items()
        }
        hit = 1 - errors.pop("hit")
        if max(errors.values()) > cap:
            continue
        utility = 0.5 * hit + 0.5 * (1 - math.fsum(errors.values()) / len(errors))
        key = (round(utility, 12), -max(errors.values()), t)
        if best is None or key > best[0]:
            best = (
                key,
                {
                    "threshold": t,
                    "utility": utility,
                    "selection": hit,
                    "false_rates": errors,
                },
            )
    return best[1]
