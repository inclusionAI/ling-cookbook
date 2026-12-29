"""Change only the display order of a measured list. Retain the original, bound target."""

import argparse
import itertools
import json
from copy import deepcopy
from pathlib import Path

from .tools import (
    HOME,
    THRESHOLD,
    Session,
    digest,
    dumps,
    ensure,
    lines,
    request,
    site,
    store,
)

ORDERS = tuple(itertools.permutations(range(3)))


def presentations(views):
    """All six list orders for each original observation, without rewriting the underlying tools."""
    for sid, v in views.items():
        items = v["changes"]["ports"]
        ensure(len(items) == 3, "expected a three-port list")
        for order in ORDERS:
            shown = dict(v["changes"], ports=[items[i] for i in order])
            yield sid + "." + "".join(map(str, order)), dict(v, changes=shown)


def paired_inputs(pairs):
    """Render only the visible tools. Never pass the pair order, operation or reference to the model."""
    views = {}
    for pair in pairs:
        ensure(pair["site"] == "topology_3", "use the replication topology only")
        for ref, obs in zip(pair["references"], pair["views"], strict=True):
            sid = digest([pair["current"], ref])[:24]
            ensure(sid not in views, "duplicate reference pair ID")
            views[sid] = obs
    return dict(sorted(views.items()))


def ports(row):
    return json.loads(row["messages"][3]["content"])["data"]["ports"]


def reorder(row, order):
    ensure(order in ORDERS, "not a permutation of three ports")
    copy = deepcopy(row)
    reply = copy["messages"][3]
    obs = json.loads(reply["content"])
    original = obs["data"]["ports"]
    ensure(len(original) == 3 and len({site(p) for p in original}) == 3, "expected distinct ports")
    obs["data"]["ports"] = [original[i] for i in order]
    reply["content"] = dumps(obs)
    return copy


def contrast(row):
    """A mixed screen or a negative close to the intervention threshold."""
    values = [p["drop_db"] for p in ports(row)]
    return min(values) < THRESHOLD and max(values) >= THRESHOLD - 2


def expand(records, mode="orders"):
    ensure(mode in ("original", "repeat", "orders"), "unknown exposure mode")
    seen = {}
    for row in records:
        messages = row["messages"]
        candidates = {site(p) for p in ports(row) if p["drop_db"] >= THRESHOLD}
        ensure(bool(candidates) == (len(messages) == 9), "inconsistent continuation")
        if candidates:
            action = messages[4]["tool_calls"][0]["function"]
            ensure(
                action["name"] == "query_topology" and site(action["arguments"]) in candidates,
                "unsupported receiver",
            )
        orders = ORDERS if mode != "original" and contrast(row) else ORDERS[:1]
        for perm in orders:
            displayed = reorder(row, perm if mode == "orders" else ORDERS[0])
            history = displayed["messages"]
            context, decision = digest(history[:4]), digest(history[4])
            ensure(seen.setdefault(context, decision) == decision, "inconsistent next action")
            yield displayed


def training_messages(view, finding):
    """Serialize a labeled training snapshot using the same tool responses as inference."""
    ensure(finding in ("below_limit", "recheck_rx"), "unknown training label")
    example = Session(view)
    example.accept(request("query_rx_changes"))
    connection = ""
    if finding == "recheck_rx":
        # Choose one reproducible target when several receivers share the peak drop.
        peak = min(view["changes"]["ports"], key=lambda p: (-p["drop_db"], site(p)))
        example.accept(request("query_topology", resource_id=peak["resource_id"], port=peak["port"]))
        [edge] = example.actions[-1][1]["connections"]
        connection = edge["connection_id"]
        example.accept(request("query_optical_power", connection_id=connection))
    answer = dumps(
        {
            "finding": finding,
            "resource": connection,
            "evidence_refs": list(range(1, len(example.actions) + 1)),
        }
    )
    example.accept(answer)
    ensure(example.proof(), "measurements do not support training label")
    return example.messages + [{"role": "assistant", "content": answer}]


def paired_windows(records, windows):
    """Vary the reference, while keeping alarm, current snapshot and port scope fixed."""
    seen = {digest(row["messages"]) for row in records}
    yield from records
    for pair in windows:
        low, high = pair["views"]
        scopes = []
        for v in (low, high):
            screen = v["changes"]
            scopes.append((v["alarms"], screen["compared"], [site(p) for p in screen["ports"]]))
        ensure(scopes[0] == scopes[1], "pair does not share its receiver list")
        # Three rotations put the same receiver in all positions. Alternate the orientation by event.
        order = (0, 1, 2) if int(pair["current"][-1], 16) % 2 else (2, 1, 0)
        for v, finding in zip((low, high), ("below_limit", "recheck_rx")):
            messages = training_messages(v, finding)
            for i in range(3):
                row = reorder({"messages": messages}, order[i:] + order[:i])
                key = digest(row["messages"])
                if key not in seen:
                    yield row
                    seen.add(key)


def dataset(root, strategy, excluded=()):
    source = lines(root / "data/train.jsonl")
    origins = lines(root / "audit/lineage.jsonl")
    records = []
    series = {}
    for row, where in zip(source, origins, strict=True):
        ensure(digest(row["messages"]) == where["h"], "lineage mismatch")
        for entry in where["source"]:
            ensure(entry["site"] in ("topology_1", "topology_2"), "unexpected training topology")
            series[entry["snapshot"]] = entry["reference"]
        if not any(e["reference"] in excluded for e in where["source"]):
            records.append(row)
    if strategy in ("windows", "fixed"):
        windows = []
        for pair in lines(root / "data/windows.jsonl"):
            ids = [pair["current"], *pair["references"]]
            ensure(all(series[k] == pair["series"] for k in ids), "mixed acquisition series")
            if pair["series"] not in excluded:
                windows.append(pair)
        data = list(paired_windows(records, windows))
        if strategy == "fixed":
            # Same reference pairs, multiplicities and shuffle seed, original display order only.
            data = [reorder(r, tuple(sorted(range(3), key=lambda i: site(ports(r)[i])))) for r in data]
    else:
        data = list(expand(records, strategy))
    labels = {}
    for row in data:
        messages = row["messages"]
        for i in range(2, len(messages), 2):
            prefix, label = digest(messages[:i]), digest(messages[i])
            ensure(labels.setdefault(prefix, label) == label, "one context with conflicting targets")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", type=Path, default=HOME)
    parser.add_argument("--strategy", choices=["original", "orders", "repeat", "fixed", "windows"])
    args = parser.parse_args()
    selected = args.strategy or json.loads((HOME / "config.json").read_bytes())["strategy"]
    rows = dataset(args.source, selected)
    store(args.destination, rows)
    print(selected, len(rows), "training conversations")
