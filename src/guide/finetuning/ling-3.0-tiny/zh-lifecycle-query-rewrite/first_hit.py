"""Compare the locked queues, all prefix means, and dated evidence. Python 3.10+, offline."""
import argparse
import json
from pathlib import Path


def read(suite="440", prefix=False):
    data = json.loads(Path(__file__).with_name("queues.json").read_bytes())[suite]
    if prefix:
        for issue in data["rows"]:
            issue.update(issue["alternate"])
    return data


def score(data, method, budget):
    issues = data["rows"]
    queue = data["orders"][method]
    if sorted(queue) != list(range(len(issues) * 2)) or not 1 <= budget <= len(queue):
        raise ValueError("Check queue or budget")
    masks = [0] * len(issues)
    found, fixed, word = set(), set(), set()
    full = [0, 0]
    exact = 0
    now = None
    for step, slot in enumerate(queue, 1):
        j, i = divmod(slot, 2)
        item = issues[j]
        bit = 2 >> i
        goal = item["goal"]
        exact -= masks[j] == goal
        masks[j] |= bit
        exact += masks[j] == goal
        if item["good"] & bit:
            found.add(j)
        if item["version"] & bit:
            fixed.add(j)
        if item["symptom"] & bit:
            word.add(j)
        full[0] += len(found)
        full[1] += exact
        if step == budget:
            now = dict(covered=len(found), strict=exact, version=len(fixed), symptom=len(word))
    return dict(**now, mean=full[0] / len(queue), strict_mean=full[1] / len(queue))


def trace(data, key):
    if key not in {r["id"] for r in data["rows"]}:
        raise ValueError("Use r001..r440 in study 440 or p001..p300 in study 300")
    j = next(i for i, r in enumerate(data["rows"]) if r["id"] == key)
    item = data["rows"][j]
    print(key, item["url"], "affected", item["gold"], "source ranks", item["ranks"])
    for method in ("previous", "new"):
        q = data["orders"][method]
        print(method, [(v, q.index(2*j+i)+1) for i, v in enumerate(item["versions"])])
    if item.get("terms"):
        print("Symptom terms", item["terms"], "(empty uses the version query)")


def run(budget=100, case=None, suite="440", prefix=False):
    data = read(suite, prefix)
    if not 1 <= budget <= 2*len(data["rows"]):
        raise ValueError("Budget outside the saved queue")
    cross = suite=="440" and not prefix
    print("Study", suite, "budget", budget, "prefix" if prefix else "bare version")
    if cross:
        print("fix-v and fix-word count sources with a supported remedy in a different issue.")
    print("Queue           found  strict" + ("  fix-v  fix-word" if cross else "") + "     mean  strict-mean")
    for method in data["arms"]:
        v = score(data, method, budget)
        extra = f" {v['version']:6} {v['symptom']:9}" if cross else ""
        print(f"{method:16} {v['covered']:4} {v['strict']:7}"+extra+
              f" {v['mean']:8.3f} {v['strict_mean']:9.3f}")
    if case:
        trace(data, case)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--suite", choices=["440","300"], default="440")
    p.add_argument("--case", metavar="r001..r440 or p001..p300")
    p.add_argument("--prefix",action="store_true",help="Use attached prefixes for all queues.")
    a = p.parse_args()
    run(a.budget, a.case, a.suite, a.prefix)
