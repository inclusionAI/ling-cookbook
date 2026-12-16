"""Deterministically mark one of two distinct versions, preserving both messages."""
from triage import VERSION, candidates, check, digest, lines, HERE
import json


def focal(row, merged=False):
    """The two slots are candidates in first-mention order, not necessarily speakers."""
    a, b = row["turns"]
    names = list(dict.fromkeys(VERSION.findall(a) + VERSION.findall(b)))
    check(len(names) == 2 and "【另版】" not in a+b, "Need two distinct versions")
    if not merged and all(len(set(VERSION.findall(t))) == 1 for t in (a, b)):
        candidates(row)
        return row
    text = a + ("，" if merged else " ｜ ") + b
    def mark(name):
        return VERSION.sub(lambda m: m[0] if m[0] == name else "【另版】", text)
    result = dict(id=row["id"], turns=[mark(v) for v in names])
    check(candidates(result) == names, "Candidate alignment")
    return result


def practice(rows, n=360):
    """Training augmentation only. Select by content hash before reading any labels."""
    short = [r for r in rows if sum(map(len, r["turns"])) <= 92 and "【另版】" not in "".join(r["turns"])]
    source = sorted(short, key=lambda r: digest(("practice|" + r["id"]).encode()))[:n]
    return [focal(x, merged=True) for x in source]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs")
    parser.add_argument("--practice", action="store_true")
    args = parser.parse_args()
    values = lines(args.inputs)
    for item in (practice(values) if args.practice else map(focal, values)):
        print(json.dumps(item, ensure_ascii=False, sort_keys=True))
