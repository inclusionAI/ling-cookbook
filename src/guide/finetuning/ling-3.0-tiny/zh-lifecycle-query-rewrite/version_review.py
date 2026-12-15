"""Review dotted-number candidates before GPU inference, or audit two recorded panels on CPU.

Place this file beside fit_dialogue.py in the extracted main ZIP. Run without
arguments to report both the original and the stricter post-hoc subset. Use
--inputs comments.jsonl --out new-directory to split new inputs for review.
A short identifier can be a valid version. A long one can still be unrelated.
The audit does not establish gold labels for the meaning of any number.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

from focus_data import lines, dump
from fit_dialogue import pair

HERE = Path(__file__).resolve().parent


def eligible(row):
    """Keep both positions only if each has a single, distinct 3- or 4-part candidate."""
    candidates = pair(row["turns"])
    return all(v.count(".") >= 2 for v in candidates)


def screen(inputs, out):
    items = lines(inputs)
    if not items or len(set(r["id"] for r in items)) != len(items):
        raise ValueError("Empty batch or repeated id")
    kept, review = [], []
    for row in items:
        if set(row) != {"id", "turns"}:
            raise ValueError("Only id and turns are expected")
        try:
            ready = eligible(row)
        except ValueError:
            ready = False
        (kept if ready else review).append(row)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "test-inputs.jsonl", kept)
    dump(out / "review.jsonl", review)
    print("Kept", len(kept), "manual review", len(review))


def native_ceiling(rows):
    # For illustration only. Sweep a single cutoff over exactly the given test rows.
    # Scores greater than the cutoff are predicted positive. Ties change together.
    from pair_policy import can_recover
    recoverable = [r for r in rows if can_recover(r)]
    values = [(r["scores"]["native"], r["gold"]) for r in recoverable]
    cuts = sorted({s for scores, _ in values for s in scores})
    return max(sum(all((s > cut) == (bit == "1") for s, bit in zip(scores, gold))
                   for scores, gold in values) for cut in [float("-inf"), *cuts])


def audit():
    from budget_check import datasets, summary
    panels = [("experiment", "predictions.jsonl", "report"),
              ("reserve", "reserve-report/predictions.jsonl", "reserve-report")]
    for folder, filename, archived in panels:
        data = HERE / folder
        # Decide subset membership from raw input only, before loading scores.
        keep = {r["id"] for r in lines(data / "test-inputs.jsonl") if eligible(r)}
        rows = datasets(data, HERE / filename)
        prior = json.loads((HERE / archived / "results.json").read_bytes())
        selected = [r for r in rows if r["id"] in keep]
        if len(keep) != len(selected):
            raise ValueError("Subset alignment failed")
        for name, sample in [("all", rows), ("both_3plus", selected)]:
            table, _ = summary(sample)
            if name == "all" and table["methods"] != prior["methods"]:
                raise ValueError("Published comparison changed")
            print(folder, name, len(sample), "positive", table["positive"],
                  "post-hoc best single native cutoff", native_ceiling(sample))
            print("method             strict   exact   lookups    mean covered")
            for key in ("native", "hybrid451", "hybrid", "control", "old230",
                        "old451", "old230Policy", "old451Policy", "raw", "tuned"):
                d = table["methods"][key]
                print(f"{key:18} {d['strict']:6} {d['exact']:7} {d['queries']:9} {d['avg']:13.4f}")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (args.inputs is None) != (args.out is None):
        p.error("--inputs and --out are required together")
    if args.inputs is None:
        audit()
    else:
        screen(args.inputs, args.out)


if __name__ == "__main__":
    main()
