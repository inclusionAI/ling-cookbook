"""Score all comparison arms without inspecting held-out votes or search results."""
import argparse
from pathlib import Path

from baseline import calibrate, combine, controls
from triage import (HERE, WIDTH, check, lines, load_views, prefix, probabilities, priority,
                    project, read, schedule, selected, states, write)


def predict(rows, views, model, previous, baseline, refit):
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

        base = [(x[:WIDTH], m[:2]) for x, m in pair]
        native = [sum(m) / 2 for _, m in base]
        add("native", native, selected(native))
        # Same three A/B prompts as the classifier. Layer 17 is not an output logit.
        three = [(m[0] + m[1] + m[3]) / 3 for _, m in pair]
        add("native3", three, selected(three))
        fixed = controls(row["turns"], svm)
        add("rules_svm", fixed["hybrid"], selected(fixed["hybrid"]))
        tuned = combine(fixed, *blend)
        add("calibrated", tuned, selected(tuned, cut))
        for k in ("230", "451", "653"):
            logits = project(base, previous[k])
            flags = selected(logits)
            if k == "653":
                flags = selected(project(base, previous["strict653"]), previous["cutoff"])
            add("head" + k, logits, flags)
        old = previous["1053"]
        logits = project(base, old["head"])
        flags = selected(logits, old["cutoff"])
        add("head1053", logits, flags)
        # Apply the same paired output to the old report projection before temperature scaling.
        add("transfer", priority([s * old["selection"]["temperature"] for s in logits], model["priority"]), flags)
        scores_refit = [v/1.6 for v in project(base, refit)]
        add("refit", scores_refit, selected(scores_refit, old["cutoff"]))
        new = project(pair, model["head"])
        choices = selected(new, model["cutoff"])
        add("report", [s/1.6 for s in new], choices)
        add("new", priority(new, model["priority"]), choices)
        # Diagnostic with no report semantics. No strict decision is defined.
        scores["R_only"] = schedule([rates[prefix(t)] for t in row["turns"]])
        outputs.append(dict(id=row["id"], scores=scores, decisions=decisions))
    return outputs


def refit_original(data, train, labels):
    """Same 1,273 examples, old architecture and fixed published hyperparameters."""
    import torch
    from train_triage import fit
    torch.set_num_threads(1)
    views = [v for pair in states(train, data / "dev.bin") for v in pair]
    x = torch.tensor([v[0] for v in views], dtype=torch.float64)
    m = torch.tensor([v[1] for v in views], dtype=x.dtype)
    y = torch.tensor([int(b) for r in labels for b in r["gold"]], dtype=x.dtype)
    return fit(x, m, y, 0.05, 0., 100)


def score(data, cache, model):
    train = lines(data / "dev-inputs.jsonl")
    labels = lines(data / "development.jsonl")
    check(all(r["id"] == l["id"] for r, l in zip(train, labels, strict=True)), "Development mismatch")
    baseline = calibrate(train, labels, read(HERE / "config.json"))
    rows = lines(data / "test-inputs.jsonl")
    refit = refit_original(data, train, labels)
    results = predict(rows, load_views(rows, cache, model["views"]), model, read(data / "previous.json"),
                      baseline, refit)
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
