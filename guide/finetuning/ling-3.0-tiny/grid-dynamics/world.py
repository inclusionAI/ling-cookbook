"""Generate deterministic, map-disjoint transitions for one robot and one crate."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from random import Random

ACTIONS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
SPLITS = {"train": (5, 96), "dev": (5, 12), "test": (5, 24), "large": (7, 24)}
SEED = 20261223
Point = tuple[int, int]
State = tuple[int, int, int, int]
SYSTEM = (
    "Predict one warehouse step. Coordinates are [x,y] from 0 to n-1. "
    "U,D,L,R move the robot by one cell (U reduces y, R increases x). "
    "Walls and map edges block motion. Entering the crate pushes it one cell "
    "in the same direction. If blocked, neither moves. "
    "Return only JSON [robot_x,robot_y,crate_x,crate_y]."
)


def compact(value):
    return json.dumps(value, separators=(",", ":"))


@dataclass(frozen=True)
class Board:
    n: int
    walls: tuple[Point, ...]

    def free(self, p: Point) -> bool:
        return all(0 <= c < self.n for c in p) and p not in self.walls

    def valid(self, state: State) -> bool:
        return state[:2] != state[2:] and self.free(state[:2]) and self.free(state[2:])

    def key(self):
        """Treat rotations and reflections of the same walls as one map."""
        m = self.n - 1
        variants = []
        for flip_x, flip_y, swap in product([False, True], repeat=3):
            pts = [(y, x) if swap else (x, y) for x, y in self.walls]
            variants.append(
                tuple(
                    sorted(
                        (m - x if flip_x else x, m - y if flip_y else y) for x, y in pts
                    )
                )
            )
        return self.n, min(variants)


def step(board: Board, state: State, action: str) -> tuple[State, str]:
    if not board.valid(state) or action not in ACTIONS:
        raise ValueError("invalid state or action")
    x, y, bx, by = state
    dx, dy = ACTIONS[action]
    target = (x + dx, y + dy)
    if not board.free(target):
        return state, "wall_or_edge"
    if target != (bx, by):
        return (*target, bx, by), "walk"
    beyond = (bx + dx, by + dy)
    if not board.free(beyond):
        return state, "blocked_push"
    return (*target, *beyond), "push"


def messages(board: Board, state: State, action: str):
    obs = {"n": board.n, "walls": board.walls, "state": state, "action": action}
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": compact(obs)},
    ]


def anchors(board: Board, rng: Random) -> list[State]:
    # Each state is paired with ALL four actions. Do not expose the stratum to the model.
    choices = {"push": [], "blocked_push": []}
    for x, y in product(range(board.n), repeat=2):
        for a, (dx, dy) in ACTIONS.items():
            s = (x, y, x + dx, y + dy)
            if not board.valid(s):
                continue
            kind = step(board, s, a)[1]
            if any(step(board, s, b)[1] == "walk" for b in ACTIONS):
                choices[kind].append(s)
    if not all(choices.values()):
        return []
    # Rollouts also encounter states where the robot has left the crate.
    cells = [p for p in product(range(board.n), repeat=2) if board.free(p)]
    for _ in range(64):
        robot, box = rng.sample(cells, 2)
        if sum(abs(x - y) for x, y in zip(robot, box)) <= 1:
            continue
        far = (*robot, *box)
        if any(step(board, far, a)[1] == "walk" for a in ACTIONS):
            return [rng.choice(v) for v in choices.values()] + [far]
    return []


def generate(seed: int = SEED):
    rng = Random(seed)
    seen = set()
    splits = {}
    for name, (n, count) in SPLITS.items():
        cells = list(product(range(n), repeat=2))
        groups = []
        for _ in range(count * 100):
            board = Board(n, tuple(sorted(rng.sample(cells, n * n // 5))))
            key = board.key()
            if key in seen:
                continue
            starts = anchors(board, rng)
            if not starts:
                continue
            seen.add(key)
            for s, event in zip(starts, ("push", "blocked_push", "walk")):
                first = rng.choice(
                    [a for a in ACTIONS if step(board, s, a)[1] == event]
                )
                # Only the first action is stratified. Later actions are independent of future states.
                actions = first + "".join(rng.choices(list(ACTIONS), k=4))
                groups.append((board, s, actions))
            if len(groups) == count * 3:
                break
        else:
            raise RuntimeError(f"not enough unique maps for {name}")
        splits[name] = groups
    return splits


def examples(groups):
    for board, state, _ in groups:
        for a in ACTIONS:
            yield messages(board, state, a), compact(step(board, state, a)[0])


def export(directory: Path):
    directory.mkdir(parents=True, exist_ok=False)
    for name, groups in generate().items():
        with (directory / f"{name}.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        ) as f:
            for prompt, target in examples(groups):
                f.write(
                    compact(
                        {
                            "messages": prompt
                            + [{"role": "assistant", "content": target}]
                        }
                    )
                    + "\n"
                )
        with (directory / f"{name}_rollouts.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        ) as f:
            for b, s, actions in groups:
                f.write(
                    compact(
                        {"n": b.n, "walls": b.walls, "start": s, "actions": actions}
                    )
                    + "\n"
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
