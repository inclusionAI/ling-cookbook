"""Synthetic matched pairs for error analysis. Never load this set in training or selection."""

import argparse
import hashlib
from pathlib import Path

from corpus import COND, RESULT, VALUE, dump, questions, read, sha
from infer import parse
from metrics import dataset

SIZES = [
    ("length", "width", "18 mm", "4 mm"),
    ("height", "depth", "2 cm", "6 cm"),
    ("diameter", "thickness", "40 nm", "5 nm"),
    ("width", "height", "8 mm", "11 mm"),
    ("radius", "length", "0.5 cm", "3 cm"),
    ("thickness", "roughness", "22 nm", "3 nm"),
    ("depth", "diameter", "12 mm", "7 mm"),
    ("length", "thickness", "5 mm", "9 mm"),
]
SETTINGS = [
    ("temperature", "pressure"),
    ("voltage", "current"),
    ("pressure", "temperature"),
    ("current", "voltage"),
    ("flow rate", "pressure"),
    ("speed", "torque"),
    ("pressure", "flow rate"),
    ("torque", "speed"),
]


def suite():
    rows, gold = [], {}
    for group, items in [("reference", SIZES), ("role", SETTINGS)]:
        for n, item in enumerate(items):
            a, b = (f"[PROPERTY]{p}[/PROPERTY]" for p in item[:2])
            for swap in (0, 1):
                if group == "reference":
                    first, last = ("former", "latter")[:: (-1 if swap else 1)]
                    s = (
                        f"Of the {a} and the {b}, the {first} was [VALUE]{item[2]}[/VALUE] "
                        f"and the {last} was [VALUE]{item[3]}[/VALUE]."
                    )
                    expected = {(swap, VALUE, 2), (1 - swap, VALUE, 3)}
                else:
                    first, last = ("response", "setpoint")[:: (-1 if swap else 1)]
                    s = (
                        "In this [MEASUREMENT]measurement[/MEASUREMENT], "
                        f"the {a} was the {first} and the {b} was the {last}."
                    )
                    expected = {(0, RESULT, 1 + swap), (0, COND, 2 - swap)}
                x = parse(dict(doc=f"{group}-{n:02d}-{swap}", marked=s))
                rows.append(x)
                gold[x["uid"]] = expected
            left, right = rows[-2:]
            opts = {(i, k, j) for _, i, j, k in questions([left])}
            if (
                left["entities"] != right["entities"]
                or sorted(left["text"].rstrip(".").split())
                != sorted(right["text"].rstrip(".").split())
                or len(left["text"]) != len(right["text"])
                or gold[left["uid"]] ^ gold[right["uid"]] != opts
                or len(opts) != 4
            ):
                raise ValueError("Mismatched counterfactual pair")
    return rows, gold


def specification():
    xs, refs = suite()
    rows = [dict(**x, expected=sorted(refs[x["uid"]])) for x in xs]
    return hashlib.sha256(dump(rows).encode("utf8")).hexdigest()


def diagnose(pred):
    rows, gold = suite()
    if set(pred) != set(gold):
        raise ValueError("Missing synthetic predictions")
    report = {}
    for group in ("reference", "role"):
        cases = [x for x in rows if x["doc"].startswith(group + "-")]
        pairs = flips = both = unchanged = correct = exact = 0
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            u, v = a["uid"], b["uid"]
            options = gold[u] | gold[v]
            if not (pred[u] | pred[v]) <= options:
                raise ValueError("Unknown relation")
            pairs += 1
            flips += len(pred[u] ^ pred[v])
            unchanged += int(pred[u] == pred[v])
            both += int(pred[u] == gold[u] and pred[v] == gold[v])
            exact += int(pred[u] == gold[u]) + int(pred[v] == gold[v])
            correct += sum(
                (e in pred[u]) == (e in gold[u]) and (e in pred[v]) == (e in gold[v])
                for e in options
            )
        report[group] = dict(
            pairs=pairs,
            paired_exact=both,
            sentence_exact=exact,
            unchanged_pairs=unchanged,
            paired_decisions=4 * pairs,
            decision_flips=flips,
            correct_on_both=correct,
        )
    return report


def from_margins(margins):
    rows, _ = suite()
    if set(margins) != {x["uid"] for x in rows}:
        raise ValueError("Wrong sentence IDs")
    pred = {}
    for x in rows:
        items = margins[x["uid"]]
        if [d["edge"] for d in items] != [[i, k, j] for _, i, j, k in questions([x])]:
            raise ValueError("Unexpected ordering")
        if any(d["accepted"] != (d["a_minus_b"] > 0) for d in items):
            raise ValueError("Wrong threshold")
        pred[x["uid"]] = {tuple(d["edge"]) for d in items if d["accepted"]}
    return diagnose(pred)


def produce(data, decisions, adapter, mode):
    from baselines import logit

    rows, _ = suite()
    train, gold = dataset(data, "train")
    cpu = logit(train, gold, rows)
    book = {tag: from_margins(decisions[tag]) for tag in ("base", "tuned")}
    book["logit"] = diagnose(cpu)
    return dict(
        marker="Standalone synthetic diagnostics only; excluded from model selection and test F1",
        suite_sha256=specification(),
        prompt_mode=mode,
        adapter_sha=sha(Path(adapter) / "adapter_model.safetensors"),
        summary=book,
        decisions=decisions,
        cpu={u: sorted(v) for u, v in cpu.items()},
    )


def verify(book):
    if book["suite_sha256"] != specification():
        raise ValueError("Synthetic reference changed")
    actual = {tag: from_margins(book["decisions"][tag]) for tag in ("base", "tuned")}
    actual["logit"] = diagnose({u: {tuple(e) for e in v} for u, v in book["cpu"].items()})
    if actual != book["summary"]:
        raise ValueError("Counts changed")
    return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results", type=Path, default=Path(__file__).with_name("results") / "contrast.json"
    )
    p.add_argument("--example", type=int, choices=range(16), default=0)
    a = p.parse_args()
    book = read(a.results)
    scores = verify(book)
    rows, expected = suite()
    for x in rows[2 * a.example : 2 * a.example + 2]:
        u = x["uid"]
        print(x["text"])
        print("0-based spans", x["entities"])
        print("Expected", sorted(expected[u]))
        for tag in ["base", "tuned"]:
            print(tag, [d["edge"] for d in book["decisions"][tag][u] if d["accepted"]])
    for tag, groups in scores.items():
        for name, v in groups.items():
            print(
                tag,
                name,
                "both sentences exact",
                v["paired_exact"],
                "/",
                v["pairs"],
                "both decisions correct",
                v["correct_on_both"],
                "/",
                v["paired_decisions"],
            )
