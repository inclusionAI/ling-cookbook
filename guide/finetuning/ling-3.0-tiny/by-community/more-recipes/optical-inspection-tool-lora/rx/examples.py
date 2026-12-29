"""Replay five recorded cases with their original model outputs, offline.

These cases illustrate behavior. Run python -m rx.verify for the complete evaluation.
"""

from .tools import HOME, Session, ensure, lines


def examples():
    for row in lines(HOME / "examples.jsonl"):
        episodes = {}
        for name, outputs in row["responses"].items():
            case = Session(row["view"])
            for text, finished in outputs:
                ensure(not case.stop, "extra output after termination")
                case.accept(text, finished)
            ensure(case.stop, "unfinished example")
            episodes[name] = case
        yield row["id"], episodes


def describe(case):
    answer = case.answer or {}
    calls = " -> ".join(action["name"] for action, _ in case.actions)
    return (
        f"{calls or '(no calls)'} | {answer.get('finding', case.stop)} "
        f"{answer.get('resource', '')} refs={answer.get('evidence_refs', [])} "
        f"evidence={case.proof()}"
    )


if __name__ == "__main__":
    for sid, episodes in examples():
        print(sid, [x["drop_db"] for x in episodes["adapted"].screen["ports"]], "dB")
        for name, case in episodes.items():
            print(f"  {name:10s} {describe(case)}")
