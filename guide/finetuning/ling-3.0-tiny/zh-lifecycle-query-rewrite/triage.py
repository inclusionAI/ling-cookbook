"""Plan GitHub issue searches locally from cached Ling states. No network requests."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import zlib

HERE = Path(__file__).resolve().parent
INDEX = "84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9"
VERSION = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,5}){1,3}(?!\d|\.\d)")
WIDTH = 3072
ALPHA = 0.75


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    return [json.loads(s) for s in Path(path).read_bytes().splitlines() if s.strip()]


def write(path, data):
    Path(path).write_bytes((json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def input_hash(rows):
    # Formatting and key order are irrelevant. The content and row order must match.
    return digest(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def candidates(row):
    turns = row["turns"]
    check(set(row) == {"id", "turns"} and isinstance(row["id"], str) and row["id"], "Expected id and turns")
    check(isinstance(turns, list) and len(turns) == 2 and all(isinstance(t, str) for t in turns),
          "Expected two comments")
    names = [set(VERSION.findall(t)) for t in turns]
    check(all(len(v) == 1 for v in names) and names[0] != names[1], "Check version candidates")
    return [next(iter(v)) for v in names]


def prefix(text):
    """Use only the character before the first candidate, never its numeric value."""
    start = VERSION.search(text).start()
    left = text[:start][-1:]
    if left.lower() == "v":
        return "v"
    if re.fullmatch("[A-Za-z]", left):
        return "letter"
    return "other"


def metadata(rows, data):
    return dict(model=INDEX, count=len(rows), inputs=input_hash(rows), states=digest(data))


def unpack(rows, data, meta):
    check(len({r["id"] for r in rows}) == len(rows) > 0, "Duplicate ids or empty batch")
    for row in rows:
        candidates(row)
    check(metadata(rows, data) == meta, "Model, input or cache checksum mismatch")
    n = 2 * len(rows)
    offset = 4 * WIDTH * n
    check(len(data) == offset + n * 16, "Unexpected cache size")
    def item(i):
        return (struct.unpack_from("<3072f", data, i * WIDTH * 4),
                struct.unpack_from("<dd", data, offset + 16 * i))
    for j in range(0, n, 2):
        yield [item(j), item(j + 1)]


def states(rows, path):
    return unpack(rows, path.read_bytes(), read(path.with_suffix(".meta.json")))


VIEWS = {"base": "", "evidence17": "-e", "pool10_19": "-p"}


def join_views(rows, blocks):
    # Each item is (binary states, metadata). Cache type is checked before decoding.
    def decode(name, data, meta):
        clean = dict(meta)
        check(clean.pop("view", "base") == name, "Wrong feature view")
        return unpack(rows, data, clean)
    sources = [decode(k, *v) for k, v in blocks.items()]
    for group in zip(*sources, strict=True):
        yield [(sum((pair[i][0] for pair in group), ()),
                sum((pair[i][1] for k, pair in zip(blocks, group) if k != "pool10_19"), ()))
               for i in (0, 1)]


def load_views(rows, path, names):
    check(names and names[0] == "base" and len(set(names)) == len(names), "Invalid views")
    files = {name: path.with_name(path.stem + VIEWS[name] + path.suffix) for name in names}
    return join_views(rows, {name: (p.read_bytes(), read(p.with_suffix(".meta.json"))) for name, p in files.items()})


def sample(demo):
    blocks = {k: (zlib.decompress(base64.b64decode(v["blob"])), v["meta"]) for k, v in demo["views"].items()}
    return join_views(demo["rows"], blocks)


def project(pair, head):
    check(len(head["delta"]) == len(pair[0][0]) and len(head["scales"]) == len(pair[0][1]), "Invalid head")
    def score(i):
        x, margins = pair[i]
        other = pair[1 - i][0]
        correction = head.get("residual", 0)
        f = math.fsum(w * (a - correction * b) for w, a, b in zip(head["delta"], x, other))
        return f + math.fsum(w * m for w, m in zip(head["scales"], margins)) + head["bias"]
    return [score(0), score(1)]


def sigmoid(z):
    check(math.isfinite(z), "Non-finite score")
    return 1 / (1 + math.exp(-max(-60., min(60., z))))


def probabilities(scores, row, rates=None):
    return [sigmoid(z) * (rates[prefix(s)] if rates is not None else 1.0)
            for z, s in zip(scores, row["turns"], strict=True)]


def schedule(prob):
    # Unchanged scheduler for every method. One issue can earn at most one coverage point.
    p = list(prob)
    top = 0 if p[0] >= p[1] else 1
    p[1 - top] *= 1 - ALPHA * p[top]
    return p


def order(rows, scores):
    keys = [digest((r["id"] + "|" + str(i)).encode()) for r in rows for i in (0, 1)]
    flat = [z for pair in scores for z in pair]
    check(len(flat) == len(keys) and all(map(math.isfinite, flat)), "Invalid queue")
    return sorted(range(len(flat)), key=lambda i: (-flat[i], keys[i]))


def selected(scores, cutoff=0.):
    return "".join(str(int(v > cutoff)) for v in scores)


def priority(logits, weights):
    """Learned paired output, before either the historical multiplier or the shared scheduler."""
    answer = []
    for i, z in enumerate(logits):
        p, q = sigmoid(z), sigmoid(logits[1-i])
        features = (z/1.6, 1, p, q, p*q, p*p, p*p*q, q*q, p*q*q)
        answer.append(math.fsum(a*b for a, b in zip(features, weights, strict=True)))
    return answer


def output_layer(row, model):
    """Only one projection is used. The marker denotes an explicit second version."""
    return model["contrast_layer"] if "【另版】" in row["turns"][0] else model


def role_pair(pair, role):
    return [(x+r,m+s) for (x,m),(r,s) in zip(pair,role,strict=True)]


def plan(rows, pairs, model, projects, budget=None, roles=None, joint_states=None):
    check({r["id"] for r in rows} == set(projects), "Project mapping incomplete")
    check(all(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", p) and ".." not in p
              for p in projects.values()), "Expected owner/repository")
    decisions, requests, priorities = [], [], []
    for row, views in zip(rows, pairs, strict=True):
        versions = candidates(row)
        layer = output_layer(row, model)
        if layer.get("role"):
            check(roles is not None and row["id"] in roles, "Run role.py on the same inputs first")
            views = role_pair(views, roles[row["id"]])
        if "with_state" in model:
            from joint_model import describe,route,marginal
            state=joint_states.get(row["id"]) if joint_states else None
            outcome=describe(layer,views,state)
            scores=marginal(outcome)
            logits=route(outcome,layer["priority"])
        else:
            scores = project(views, layer["head"])
            logits=priority(scores, layer["priority"])
        flags = selected(scores, layer["cutoff"])
        p = probabilities(logits, row, model["rates"])
        rank = schedule(p)
        priorities.append(rank)
        code = row["id"]
        chosen = []
        for i, v in enumerate(versions):
            query = f'repo:{projects[code]} is:issue "{v}"'
            item = dict(id=code, position=i + 1, query=query, priority=rank[i],
                        review_short_number=v.count(".") < 2, strict_selected=flags[i] == "1")
            requests.append(item)
            if flags[i] == "1":
                chosen.append(query)
        decisions.append(dict(id=code, selected=flags, requests=chosen, clarify=not chosen,
                              review_short_numbers=[v for v in versions if v.count(".") < 2]))
    if budget is None:
        return decisions
    check(0 <= budget <= len(requests), "Budget outside batch")
    return [requests[j] for j in order(rows, priorities)[:budget]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--roles", type=Path, help="Attribution states for comparisons")
    parser.add_argument("--joint-states", type=Path, help="One joint four-outcome representation per issue")
    parser.add_argument("--weights", type=Path, default=HERE / "weights.json")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--repo")
    g.add_argument("--projects", type=Path)
    parser.add_argument("--budget", type=int, help="Omit for strict per-issue decisions")
    args = parser.parse_args()
    model = read(args.weights)
    from joint_state import load_pairs
    context=None
    if args.inputs is None:
        check(not any([args.states,args.projects,args.roles,args.joint_states]), "Supply --inputs for a custom batch")
        demo = read(HERE / "example.json")
        rows = demo["rows"]
        pairs = sample(demo)
        context=demo.get("context")
        projects = {r["id"]: args.repo or "owner/project" for r in rows}
    else:
        check(args.states and (args.repo or args.projects), "Supply --states and --repo or --projects")
        rows = lines(args.inputs)
        pairs = load_views(rows, args.states, model["views"])
        projects = read(args.projects) if args.projects else {r["id"]: args.repo for r in rows}
        if args.joint_states:
            context={r["id"]:v for r,v in zip(rows,load_pairs(rows,args.joint_states),strict=True)}
    from role import read_roles
    roles = read_roles(rows,args.roles) if args.roles else None
    for result in plan(rows, pairs, model, projects, args.budget, roles, context):
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
