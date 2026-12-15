"""Score all comparison arms without inspecting held-out votes or search results."""
import argparse
from pathlib import Path

from baseline import calibrate, combine, controls
from triage import (HERE, candidates, check, lines, order, prefix, probabilities,
                    project, read, schedule, selected, states, write)


def predict(rows, views, model, previous, baseline):
    svm, blend, cut = baseline
    rates = model["rates"]
    outputs = []
    for row, pair in zip(rows, views, strict=True):
        decisions, scores = {}, {}

        def add(name, logits, flags):
            # All report models get the exact same scheduler and optional recovery factor.
            plain = probabilities(logits, row)
            adjusted = probabilities(logits, row, rates)
            for suffix, values in [("", schedule(plain)), ("+R", schedule(adjusted)),
                                   ("_raw", plain), ("+R_raw", adjusted)]:
                scores[name + suffix] = values
                decisions[name + suffix] = flags

        native = [sum(margins) / 2 for _, margins in pair]
        add("native", native, selected(native))
        fixed = controls(row["turns"], svm)
        add("rules_svm", fixed["hybrid"], selected(fixed["hybrid"]))
        tuned = combine(fixed, *blend)
        add("calibrated", tuned, selected(tuned, cut))
        for k in ("230", "451", "653"):
            logits = project(pair, previous[k])
            flags = selected(logits)
            if k == "653":
                flags = selected(project(pair, previous["strict653"]), previous["cutoff"])
            add("head" + k, logits, flags)
        new = project(pair, model["head"])
        add("new", new, selected(new, model["cutoff"]))
        # Diagnostic with no report semantics. No strict decision is defined.
        scores["R_only"] = schedule([rates[prefix(t)] for t in row["turns"]])
        outputs.append(dict(id=row["id"], scores=scores, decisions=decisions))
    return outputs


def score(data, cache, model):
    train = lines(data / "dev-inputs.jsonl")
    labels = lines(data / "development.jsonl")
    check(all(r["id"] == l["id"] for r, l in zip(train, labels, strict=True)), "Development mismatch")
    baseline = calibrate(train, labels, read(HERE / "config.json"))
    rows = lines(data / "test-inputs.jsonl")
    results = predict(rows, states(rows, cache), model, read(data / "previous.json"), baseline)
    return dict(blend=baseline[1], cutoff=baseline[2], results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "records")
    p.add_argument("--states", type=Path)
    p.add_argument("--weights", type=Path, default=HERE / "weights.json")
    p.add_argument("--output", type=Path, default=Path("predictions.json"))
    a = p.parse_args()
    write(a.output, score(a.data, a.states or a.data / "test.bin", read(a.weights)))
    print("Saved all rankings and strict decisions to", a.output)
