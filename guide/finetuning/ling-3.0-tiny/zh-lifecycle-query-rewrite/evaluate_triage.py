"""Replay all integer search budgets. Python 3.10+ standard library only."""
import argparse
from pathlib import Path
import random
import re

from train_triage import repository
from triage import HERE, VERSION, candidates, check, digest, lines, order, read, write

PRIMARY = "new+R"
COMPARE = ("early+R","native_set+R","prior_svm+R","prior_svm_cal+R","native3+R", "rules_svm+R", "calibrated+R", "expanded+R", "expanded_cal+R",
           "head1053+R", "refit+R", "joint+R", "projection+R", "transfer+R",
           "first+R", "reduced+R", "native_role+R")
SHOW = (*COMPARE, "report+R", "new", PRIMARY)


def normalized(text):
    return re.sub(r"\s+", "", VERSION.sub("#", text)).casefold()


def rebuild(data, predictions):
    """Join independent scores, review votes and retained search responses by id."""
    rows = lines(data / "test-inputs.jsonl")
    from focus_pair import focal
    raw = lines(data / "raw.jsonl")
    check([focal(r) for r in raw] == rows, "Different source text or candidate order")
    labels = lines(data / "labels.jsonl")
    searches = lines(data / "search.jsonl")
    forecasts = read(predictions)["results"]
    check(len(searches) == 2 * len(rows), "Missing or duplicated search")
    used = {repository(r) for r in lines(data / "development.jsonl")}
    texts = {normalized(t) for r in lines(data / "dev-inputs.jsonl") for t in r["turns"]}
    used.update(repository(r) for r in lines(data / "adapt-gold.jsonl"))
    texts.update(normalized(t) for f in ("adapt-inputs.jsonl","adapt-raw.jsonl") for r in lines(data / f) for t in r["turns"])
    for r in lines(data / "regression-keys.jsonl"):
        used.add(r["repository"])
    for src in ('j','z'):
        used.update(repository(r) for r in lines(data/(src+'-gold.jsonl')))
        texts.update(normalized(t) for f in ('-inputs.jsonl','-raw.jsonl') for r in lines(data/(src+f)) for t in r["turns"])
    prior = {h for r in lines(data / "regression-keys.jsonl") for h in r["text_hashes"]}
    issues = []
    originals = texts.copy()
    for i, (row, ref, pred) in enumerate(zip(rows, labels, forecasts, strict=True)):
        check(row["id"] == ref["id"] == pred["id"], "Mismatched records")
        repo = repository(ref)
        check(repo not in used, "Repository repeated")
        used.add(repo)
        source = ref["urls"][0].split("#")[0]
        check(source == ref["urls"][1].split("#")[0], "Mismatched source")
        check(ref["created"][0] < ref["created"][1] and
              ref["receipts"][0]["updated"] <= ref["created"][1], "Invalid chronology")
        issue = int(source.rsplit("/", 1)[1])
        ranks = []
        versions = candidates(row)
        for k, text in enumerate(row["turns"]):
            mark = normalized(raw[i]["turns"][k])
            check(mark not in originals and digest(mark.encode()) not in prior, "Repeated original text")
            originals.add(mark)
            clean = normalized(text)
            check(clean not in texts and digest(clean.encode()) not in prior, "Repeated masked input")
            texts.add(clean)
            log = searches[2 * i + k]
            check((log["id"], log["i"], log["version"]) == (row["id"], k, versions[k]), "Wrong query")
            top = log["top"]
            check(len(top) == min(5, log["total"]) == len(set(top)), "Invalid first page")
            ranks.append(top.index(issue) + 1 if issue in top else 0)
        issues.append(dict(id=row["id"], url=source, votes=ref["votes"], ranks=ranks,
                           contrast=raw[i] != row, crowded=any(l["total"] > 5 for l in searches[2*i:2*i+2]),
                           adjacent=ref["offset"][1] - ref["offset"][0] == 1,
                           longer=all(v.count(".") >= 2 for v in versions)))
    orders = {k: order(rows, [p["scores"][k] for p in forecasts]) for k in forecasts[0]["scores"]}
    choices = {k: "".join(p["decisions"][k] for p in forecasts) for k in forecasts[0]["decisions"]}
    return dict(issues=issues, orders=orders, choices=choices)


def majority(votes):
    check(len(votes) == 3 and all(re.fullmatch("[01]{2}", s) for s in votes), "Invalid votes")
    return "".join("1" if col.count("1") >= 2 else "0" for col in zip(*votes))


def subset(snapshot, keep):
    slots = {2*j+k: 2*i+k for i, j in enumerate(keep) for k in (0, 1)}
    return dict(issues=[snapshot["issues"][j] for j in keep],
                orders={k: [slots[j] for j in seq if j in slots] for k, seq in snapshot["orders"].items()},
                choices={k: "".join(s[j] for j in slots) for k, s in snapshot["choices"].items()})


def curves(seq, targets, good):
    """Track distinct threads and exact recoveries after each requested version."""
    masks = [0] * len(targets)
    seen = set()
    complete = 0
    covered, strict = [0], [0]
    for slot in seq:
        j, k = divmod(slot, 2)
        if good[slot]:
            seen.add(j)
        complete -= masks[j] == targets[j]
        masks[j] |= 2 >> k
        complete += masks[j] == targets[j]
        covered.append(len(seen))
        strict.append(complete)
    return covered, strict


def area(seq, good, weights):
    """A resampled repository contributes both queries once for each copy."""
    count = remaining = 2 * sum(weights)
    total = 0
    seen = set()
    for slot in seq:
        j = slot // 2
        w = weights[j]
        if good[slot] and j not in seen:
            seen.add(j)
            total += w * remaining - w * (w - 1) // 2
        remaining -= w
    return total / count


def events_for(seq, good, targets):
    """Record the change in both counts at each step. Strict credit can be lost."""
    normal, exact = curves(seq, targets, good)
    return [(slot // 2, normal[i+1] - normal[i], exact[i+1] - exact[i])
            for i, slot in enumerate(seq)]


def areas(events, weights, cap=None):
    # All copies of a repository have the same two scores. At a given slot,
    # successive copies have one fewer remaining budget each.
    length = left = min(2 * sum(weights), cap) if cap is not None else 2 * sum(weights)
    ordinary = strict = 0
    for j, a, b in events:
        w = min(weights[j], left)
        if w and (a or b):
            span = w * left - w * (w - 1) // 2
            ordinary += a * span
            strict += b * span
        left -= w
        if left == 0:
            break
    return ordinary / length, strict / length


def report(snapshot, reader=None, bootstrap=False):
    items, orders = snapshot["issues"], snapshot["orders"]
    n = len(items)
    check(n and len({r["id"] for r in items}) == n, "Invalid ids")
    check(len({r["url"].lower().rsplit("/issues/", 1)[0] for r in items}) == n, "Repeated repository")
    gold = [majority(r["votes"]) if reader is None else r["votes"][reader] for r in items]
    pos = [i for i, v in enumerate(gold) if v != "00"]
    good, targets = [], []
    for r, flags in zip(items, gold):
        check(len(r["ranks"]) == 2 and all(type(v) is int and 0 <= v <= 5 for v in r["ranks"]), "Bad rank")
        bits = [z == "1" and rank > 0 for z, rank in zip(flags, r["ranks"])]
        good.extend(bits)
        targets.append(int(flags, 2) if sum(bits) == flags.count("1") > 0 else -1)
    out = dict(n=n, reported=len(pos), reachable=sum(t > 0 for t in targets),
               unanimous=sum(len(set(x["votes"])) == 1 for x in items), methods={})
    detail, events = {}, {}
    check(set(orders) == set(snapshot["choices"]) | {"R_only"}, "Missing decisions")
    for key, seq in orders.items():
        check(sorted(seq) == list(range(2*n)), "Queue must contain each position exactly once")
        counts, strict = curves(seq, targets, good)
        detail[key] = dict(covered=counts, strict=strict)
        cap = min(100, 2*n)
        metrics = dict(mean=sum(counts)/(2*n), mean_strict=sum(strict)/(2*n),
                       early=sum(counts[1:cap+1])/cap, early_strict=sum(strict[1:cap+1])/cap,
                       at={str(k): counts[k] for k in (50, 100, 200, 300, 2*n) if k <= 2*n})
        if key != "R_only":
            s = snapshot["choices"][key]
            check(len(s) == 2*n and set(s) <= {"0", "1"}, "Bad decision")
            tags = [s[j:j+2] for j in range(0, 2*n, 2)]
            events[key] = [int(a, 2) == b for a, b in zip(tags, targets)]
            metrics.update(strict=sum(events[key]), exact=sum(a == b for a, b in zip(tags, gold)),
                           requests=s.count("1"), missed=sum(v == "0" and b == "1" for v, b in zip(s, "".join(gold))),
                           extra=sum(v == "1" and b == "0" for v, b in zip(s, "".join(gold))))
        out["methods"][key] = metrics
    for k, result in out["methods"].items():
        for field, name in (("covered", "win_tie_loss"), ("strict", "strict_win_tie_loss")):
            gap = [a - b for a, b in zip(detail[PRIMARY][field][1:], detail[k][field][1:])]
            result[name] = [sum(v > 0 for v in gap), gap.count(0), sum(v < 0 for v in gap)]
    if bootstrap:
        rng = random.Random(20261216)
        dist = {k: [[], [], [], []] for k in COMPARE}
        changes = {k: events_for(orders[k], good, targets) for k in (*COMPARE, PRIMARY)}
        for _ in range(5000):
            weights = [0] * n
            for j in rng.choices(range(n), k=n):
                weights[j] += 1
            candidate = areas(changes[PRIMARY], weights) + areas(changes[PRIMARY], weights, 100)
            for key in COMPARE:
                other = areas(changes[key], weights) + areas(changes[key], weights, 100)
                for j in range(4):
                    dist[key][j].append(candidate[j] - other[j])
        out["paired"] = {}
        for k, vectors in dist.items():
            row = {}
            for j, field in enumerate(("mean", "mean_strict", "early", "early_strict")):
                values = sorted(vectors[j])
                gap = out["methods"][PRIMARY][field] - out["methods"][k][field]
                row[field] = dict(gain=gap, interval=[values[124], values[4874]])
            out["paired"][k] = row
    return out, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=HERE / "snapshot.json")
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--data", type=Path, default=HERE / "records")
    p.add_argument("--predictions", type=Path, help="Rebuild all rankings and compare with the snapshot")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    bundle = read(args.snapshot)
    if args.predictions:
        check(rebuild(args.data, args.predictions) == bundle, "Different predictions or data")
    summary, detail = report(bundle, bootstrap=args.bootstrap)
    check(1 <= args.budget <= 2 * summary["n"], "Invalid budget")
    print("Issues", summary["n"], "reported", summary["reported"], "budget", args.budget)
    print("Method            early 1..100   mean   covered  mean strict  strict@B  strict per issue   requests")
    for k in SHOW:
        m = summary["methods"][k]
        print(f"{k:16} {m['early']:10.3f} {m['mean']:7.3f} {detail[k]['covered'][args.budget]:9}"
              f" {m['mean_strict']:11.3f} {detail[k]['strict'][args.budget]:10} {m['strict']:16} {m['requests']:10}")
    for k, row in summary.get("paired", {}).items():
        for key, stats in row.items():
            print("new+R minus", k, key, round(stats["gain"], 4), [round(v, 4) for v in stats["interval"]])
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        write(args.save / "curves.json", detail)
        write(args.save / "results.json", summary)


if __name__ == "__main__":
    main()
