"""Score all comparison arms without inspecting held-out votes or search results."""
import argparse
from pathlib import Path

from baseline import calibrate, combine, controls
from triage import (HERE, WIDTH, check, lines, load_views, prefix, probabilities, priority,
                    project, read, schedule, selected, states, write, output_layer)


def predict(rows, views, model, previous, baseline, refit, joint, extended, first, roles, reduced, early, contexts, full):
    from triage import role_pair
    svm, blend, cut = baseline
    rates = model["rates"]
    from joint_model import describe,route,marginal
    outputs = []
    for row, pair, state in zip(rows, views, contexts, strict=True):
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
        # The immediately previous system, with the original projection and paired output.
        former = project(pair, joint["head"])
        old_choice = selected(former, joint["cutoff"])
        add("joint", priority(former, joint["priority"]), old_choice)
        layer = output_layer(row, model)

        scores_refit = [v/1.6 for v in project(base, refit)]
        add("refit", scores_refit, selected(scores_refit, old["cutoff"]))
        initial = output_layer(row,first)
        initial_logits = project(pair,initial["head"])
        add("first",priority(initial_logits,initial["priority"]),selected(initial_logits,initial["cutoff"]))
        marked = row["id"] in roles
        inputs = role_pair(pair,roles[row["id"]]) if marked else pair
        plain = [s[-1] for _,s in roles[row["id"]]] if marked else three
        add("native_role", plain, selected(plain))
        old = output_layer(row,early)
        before = project(inputs,old["head"])
        add("early",priority(before,old["priority"]),selected(before,old["cutoff"]))
        small=output_layer(row,reduced)
        short=describe(small,inputs,None)
        add("reduced",route(short,small['priority']),selected(marginal(short),small['cutoff']))
        untrained=marginal(state[1])
        add("native_set",untrained,selected(untrained))
        result=describe(layer,inputs,state)
        new=marginal(result)
        choices=selected(new,layer["cutoff"])
        add("report",new,choices)
        add("projection",priority(new,old["priority"]),choices)
        add("new",route(result,layer["priority"]),choices)
        add("transfer",route(result,small['priority']),choices)
        # Prior matched training control, then the full current training set.
        for name,trained in [('prior_svm',extended),('expanded',full)]:
            extra_svm, extra_blend, threshold = trained
            more = controls(row["turns"], extra_svm)
            extended_tuned = combine(more, *extra_blend)
            add(name,more["hybrid"],selected(more["hybrid"]))
            add(name+"_cal",extended_tuned,selected(extended_tuned,threshold))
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


def score(data, cache, model, inputs=None, role_cache=None, reduced=None, state_cache=None):
    train = lines(data / "dev-inputs.jsonl")
    labels = lines(data / "development.jsonl")
    check(all(r["id"] == l["id"] for r, l in zip(train, labels, strict=True)), "Development mismatch")
    baseline = calibrate(train, labels, read(HERE / "config.json"))
    from focus_pair import practice
    extra = practice(train)
    mapping = {r["id"]: r for r in labels}
    from role import read_roles
    adapt = lines(data/"adapt-inputs.jsonl")
    truth = lines(data/"adapt-gold.jsonl")
    check(all(x['id']==y['id'] for x,y in zip(adapt,truth,strict=True)), "Adaptation order")
    marked = [(r,l) for r,l in zip(adapt,truth) if "【另版】" in r['turns'][0]]
    extended = calibrate(train + extra + [r for r,l in marked],
                         labels + [mapping[r["id"]] for r in extra] + [l for r,l in marked],
                         read(HERE / "config.json"))
    from train_sets import LABELS
    from joint_state import load_pairs
    full_inputs = lines(data/'all-inputs.jsonl')
    refs = sum((lines(data/(name+'.jsonl')) for name in LABELS),[])
    check([v['id'] for v in full_inputs]==[v['id'] for v in refs],'New control training rows')
    full=calibrate(full_inputs,refs,read(HERE/'config.json'))
    rows = lines(inputs or data / "test-inputs.jsonl")
    contexts=load_pairs(rows,state_cache or data/'test-state.bin')
    early=read(data/'early.json')
    check(early['rates']==model['rates'],'Earlier table mismatch')
    refit = refit_original(data, train, labels)
    joint = read(data / "joint.json")
    first = read(data / "first.json")
    check(first['rates']==model['rates'],'First-pass table mismatch')
    roles = read_roles(rows, role_cache or data/"test-role.bin")
    if reduced is None:
        reduced = read(data/"matched.json")
    check(joint["rates"] == model["rates"] == read(data / "previous.json")["1053"]["rates"], "R mismatch")
    results = predict(rows, load_views(rows, cache, model["views"]), model, read(data / "previous.json"),
                      baseline, refit, joint, extended, first, roles, reduced, early, contexts, full)
    return dict(blend=baseline[1], cutoff=baseline[2], augmented=extended[1:], expanded=full[1:], results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "records")
    p.add_argument("--states", type=Path)
    p.add_argument("--roles", type=Path)
    p.add_argument("--joint-states",type=Path)
    p.add_argument("--weights", type=Path, default=HERE / "weights.json")
    p.add_argument("--output", type=Path, default=Path("predictions.json"))
    a = p.parse_args()
    write(a.output, score(a.data, a.states or a.data / "test.bin", read(a.weights),role_cache=a.roles,state_cache=a.joint_states))
    print("Saved all rankings and strict decisions to", a.output)
