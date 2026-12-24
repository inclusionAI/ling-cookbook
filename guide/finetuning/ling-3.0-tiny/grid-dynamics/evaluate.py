"""Score held-out transitions and five-step predictions without state correction."""

from __future__ import annotations

from collections import Counter
import json

from world import ACTIONS, Board, State, compact, generate, step


def parse(board: Board, raw: str) -> State | None:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(type(x) is not int for x in value)
    ):
        return None
    s = tuple(value)
    return s if board.valid(s) else None


def score(groups, predict):
    """predict(board, state, action) returns raw text. No gold labels or future actions."""
    hits, counts = Counter(), Counter()
    invalid = exact_groups = exact_paths = exact_final = 0
    for b, s, actions in groups:
        predictions = {}
        all_correct = True
        for a in ACTIONS:
            true, event = step(b, s, a)
            pred = parse(b, predict(b, s, a))
            predictions[a] = pred
            counts[event] += 1
            hits[event] += pred == true
            invalid += pred is None
            all_correct &= pred == true
        exact_groups += all_correct

        # Reuse the first prediction. Later steps see only predicted coordinates.
        gold = simulated = s
        path_ok = True
        for i, action in enumerate(actions):
            gold = step(b, gold, action)[0]
            if i == 0:
                simulated = predictions[action]
            elif simulated is not None:
                simulated = parse(b, predict(b, simulated, action))
            path_ok &= simulated == gold
        exact_paths += path_ok
        exact_final += simulated == gold
    total = sum(counts.values())
    return {
        "groups": len(groups),
        "transitions": total,
        "invalid": invalid,
        "step_em": sum(hits.values()) / total,
        "macro_event_em": sum(hits[k] / v for k, v in counts.items()) / len(counts),
        "all_actions_em": exact_groups / len(groups),
        "path5_em": exact_paths / len(groups),
        "final5_em": exact_final / len(groups),
        "events": {k: {"n": v, "em": hits[k] / v} for k, v in counts.items()},
    }


def copy_state(board, state, action):
    return compact(state)


def no_push(board, state, action):
    x, y, bx, by = state
    dx, dy = ACTIONS[action]
    candidate = (x + dx, y + dy, bx, by)
    return compact(candidate if board.valid(candidate) else state)


if __name__ == "__main__":
    # Plumbing checks, not results for a language model.
    for name, cases in generate().items():
        if name != "train":
            for policy in (copy_state, no_push):
                print(
                    compact(
                        {
                            "split": name,
                            "control": policy.__name__,
                            **score(cases, policy),
                        }
                    )
                )
