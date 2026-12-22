"""Produce a solver plan from a question. Only the router is loaded here."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch

from backbone import encode, load
from observe import P, digest
from policy import MODES, calibrate, decision
from tuning import restore


class Router:
    def __init__(self, bundle, model=P["router"]):
        self.tok, net = load(model)
        self.net, self.head, self.info = restore(bundle, net)
        self.profile = json.loads((Path(bundle) / "cost_profile.json").read_text())

    @torch.inference_mode()
    def __call__(self, question, price=P["cost_per_100"], mode="native"):
        question = question.strip()
        if not question:
            raise ValueError("Empty question")
        ids = encode(self.tok, question)[None].cuda()
        h = self.net.model(input_ids=ids, use_cache=False, return_dict=True)[0]
        p, tokens = self.head.predict(h[:, -1])
        return dict(
            question_sha256=digest(question.encode()),
            router_tokens=ids.size(1),
            recipe=self.info["recipe"],
            **decision(p[0].tolist(), calibrate(tokens[0].tolist(), self.profile), price, mode),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--model", default=P["router"])
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--price", type=float, default=P["cost_per_100"])
    parser.add_argument("--mode", choices=MODES, default="native")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        path = args.bundle
        if path is None:
            selected = json.loads(Path("results/selection.json").read_text())
            path = Path("bundles") / selected["recipe"] / str(selected["seed"])
        plan = Router(path, args.model)(args.question, args.price, args.mode)
    print(json.dumps(plan, allow_nan=False))
