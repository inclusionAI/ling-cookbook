"""Replay the deployed single-request interface without padding or batched kernels."""

import argparse
import json
from pathlib import Path

from observe import ARMS, P, dump, read
from policy import fingerprints
from route import Router


def run(model):
    selected = json.loads(Path("results/selection.json").read_text())
    name = f"{selected['recipe']}-{selected['seed']}"
    path = Path("bundles") / selected["recipe"] / str(selected["seed"])
    if fingerprints(path) != selected["bundles"][name]:
        raise ValueError("Deployed bundle changed after model selection")
    router = Router(path, model)
    rows = []
    for q in read("data/questions.jsonl"):
        if q["split"] != "test":
            continue
        plan = router(q["question"])
        e = plan["estimates"]
        rows.append(
            {
                "id": q["id"],
                "size": plan["router_tokens"],
                "p": [e[a]["success"] for a in ARMS],
                "tokens": [e[a]["tokens"] for a in ARMS],
                "strategy": plan["strategy"],
                "question_sha256": plan["question_sha256"],
            }
        )
        if len(rows) % 64 == 0:
            print("served", len(rows), flush=True)
    Path("predictions").mkdir(exist_ok=True)
    dump("predictions/serving.jsonl", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=P["router"])
    run(p.parse_args().model)
