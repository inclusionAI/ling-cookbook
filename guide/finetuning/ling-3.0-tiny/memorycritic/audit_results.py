"""Recompute and cross-check the published MemoryCritic run with Python's standard library."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
METHODS = ("cosine", "reranker", "base", "without_memory", "critic")


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score(records, method):
    correct = sum(r["decision"] == r[method] for r in records)
    per_class = []
    for label in ("ADD", "SKIP"):
        tp = sum(r["decision"] == r[method] == label for r in records)
        predicted = sum(r[method] == label for r in records)
        gold = sum(r["decision"] == label for r in records)
        per_class.append(2 * tp / (predicted + gold) if predicted + gold else 0.0)
    return correct, correct / len(records), sum(per_class) / 2


def audit_context(group):
    before = sum(r["without_memory"] == r["decision"] for r in group)
    after = sum(r["critic"] == r["decision"] for r in group)
    fixed = sum(r["without_memory"] != r["decision"] == r["critic"] for r in group)
    lost = sum(r["without_memory"] == r["decision"] != r["critic"] for r in group)
    assert after - before == fixed - lost
    return before, after, fixed, lost


def training():
    log = json.loads((ROOT / "training_log.json").read_bytes())
    val = json.loads((ROOT / "validation_metrics.json").read_bytes())
    assert [s["step"] for s in log] == list(range(1, 187))
    for epoch in sorted(val):
        part = [s for s in log if s["epoch"] == int(epoch)]
        loss = sum(s["tokens"] * s["loss"] for s in part) / sum(s["tokens"] for s in part)
        assert len(part) == 62 and sum(s["batch"] for s in part) == 982
        print(f"Epoch {epoch}   loss {loss:.5f}   validation Macro-F1 {val[epoch]['macro_f1']:.2%}")
    best = max(val, key=lambda e: (val[e]["macro_f1"], val[e]["flip"]["accuracy"],
                                   val[e]["stable"]["accuracy"]))
    print("Selected epoch:", best)


def evaluate():
    rows = read_csv("predictions.csv")
    pairs = read_csv("pairs.csv")
    ref = json.loads((ROOT / "metrics.json").read_bytes())["methods"]
    index = {int(r["line"]): r for r in rows}
    assert len(rows) == 391 and set(index) == set(range(1, 392))
    assert len(pairs) == 139
    assert all(index[int(r["masked_line"])]["critic"] == r["without_memory"] for r in rows)
    scores = {method: score(rows, method) for method in METHODS}
    print(f"{'Method':18} {'Correct':>8} {'Accuracy':>10} {'Macro-F1':>10}")
    for method, (hits, accuracy, macro) in scores.items():
        expected = ref[method]
        assert hits == expected["correct"] and len(rows) == expected["n"]
        assert abs(accuracy - expected["accuracy"]) < 1e-10
        assert abs(macro - expected["macro_f1"]) < 1e-10
        print(f"{method:18} {hits:8} {accuracy:10.2%} {macro:10.2%}")
    for baseline in ("base", "without_memory"):
        before, after = scores[baseline], scores["critic"]
        print(f"Full vs {baseline}: {after[0]-before[0]:+d} correct, "
              f"accuracy {(after[1]-before[1])*100:+.2f} pp, Macro-F1 {(after[2]-before[2])*100:+.2f} pp")
    for method in ("base", "critic"):
        matrix = Counter((r["decision"], r[method]) for r in rows)
        print(method, "wrong additions:", matrix["SKIP", "ADD"],
              "missed additions:", matrix["ADD", "SKIP"])

    changed = [r for r in rows if int(r["selected_count"]) > 0]
    assert len(changed) == 278
    for reason in ["all"] + sorted({r["reason"] for r in changed}):
        group = changed if reason == "all" else [r for r in changed if r["reason"] == reason]
        a, b, fixed, lost = audit_context(group)
        print(f"{reason:16} n={len(group):3}   corrected={fixed:2}  regressed={lost:2}  net={b-a:+3}")

    for mode in ("flip", "stable"):
        part = [p for p in pairs if p["mode"] == mode]
        for method in METHODS:
            both = sum(all(index[int(p[k])][method] == index[int(p[k])]["decision"]
                           for k in ("line_a", "line_b")) for p in part)
            saved = ref[method][mode]
            assert both == saved["both_correct"] and len(part) == saved["pairs"]
            print(f"{mode:7} {method:18} {both}/{len(part)} = {both/len(part):.2%}")


if __name__ == "__main__":
    training()
    evaluate()
