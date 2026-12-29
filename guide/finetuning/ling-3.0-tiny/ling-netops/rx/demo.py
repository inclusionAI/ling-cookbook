"""Execute one read-only tool session with the decoder supplied by hf_inference.py."""

import json

from .tools import CAP, Session, ensure


def run(sid, arm, views, decoder):
    ensure(sid in views, "choose an ID from rx/data/views.jsonl")
    ensure(arm in ("bf16-base", "sft"), "unknown inference mode")
    session = Session(views[sid])
    for _ in range(CAP + 1):
        session.accept(*decoder(session))
        if session.stop:
            return session
    raise RuntimeError("unfinished episode")


def detail(sid, ep):
    return {
        "id": sid,
        "request": json.loads(ep.messages[1]["content"]),
        "steps": [{"index": i, "call": a, "returned": q} for i, (a, q) in enumerate(ep.actions, 1)],
        "answer": ep.answer,
        "stop": ep.stop,
        "verified": ep.proof(),
        "failed_output": ep.texts[-1][0] if ep.stop != "answered" else None,
    }
