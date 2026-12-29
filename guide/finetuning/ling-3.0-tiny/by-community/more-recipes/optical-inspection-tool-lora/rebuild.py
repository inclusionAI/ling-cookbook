"""Recreate the measured tool views and supervised conversations from the BUPT v1.0.0 archives.

Source: Shengnan Li, Fubin Wang, Min Zhang, Danshi Wang, https://doi.org/10.5281/zenodo.23471382
Use the publisher's unmodified ZIPs. No GPU or network is needed.
"""

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from rx.augment import dataset, paired_inputs, training_messages
from rx.tools import (
    HOME,
    THRESHOLD,
    digest,
    drop,
    ensure,
    hashfile,
    sha,
    site,
    store,
)

PREFIX = "optical-network-fault-dataset-v1.0.0-"
HASHES = {
    "documentation-and-metadata": "10daf73ae436a026a7022a34c20513a973987d6a40ed81ef3886c9d35a9d8b96",
    "topology-1": "6b2499770b810c6ccbbfe683bc84fb3906f5b03cf0ba657d2e1791bf5ab5468e",
    "topology-2": "9e1c2936eece1a3f116a804f0fe85018ea846073903e77bc8933723226934610",
    "topology-3": "47695e7f5476eb859e408a37b29c1f503b24a419149762948f1a888c71b3aae9",
}
ALARM = re.compile(r"^\d+-(?:main )?subrack-(\d+)-([^-]+)-(?:(?:\d+)\(([^)]+)\)|OTHER)")
PORT = re.compile(r"^(.+?)-Shelf\d+\([^)]+\)-(\d+)-([^-]+)-\d+-([^-]+)-")
RX = {"Cur Laser Input Optical Power", "Cur Total Input Optical Power", "LSIOPCUR", "SUMIOPCUR"}
TX = {"Cur Laser Output Optical Power", "Cur Total Output Optical Power", "LSOOPCUR", "SUMOOPCUR"}


def archive(folder, name):
    path = folder / (PREFIX + name + ".zip")
    ensure(hashfile(path) == HASHES[name], "unexpected publisher archive " + path.name)
    return ZipFile(path)


def table(z, name):
    text = z.read("metadata/" + name + ".csv").decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def normalized(board, port):
    # The G1M520SM inventory calls its IN1 and OUT1 ports IN and OUT.
    return port[:-1] if board == "G1M520SM" and port in ("IN1", "OUT1") else port


def alarms(payload):
    active = []
    for item in payload.get("alarm", []):
        if not item["resource-alarm-parameters"]["is-cleared"]:
            a = item["alarm-parameters"]
            active.append((a["ne-name"], a["location-info"], a["native-probable-cause"]))
    for node, location, code in sorted(active):
        m = ALARM.match(location)
        ensure(m, "unrecognized alarm port")
        port = normalized(m[2], (m[3] or "").split("/")[0])
        yield {"code": code, "resource_id": node + "/" + m[1], "port": port}


def power(payload):
    for obj in payload["pm-output"]["pm-datas"]["pm-data"]:
        for d in obj["indicator-datas"]["indicator-data"]:
            metric = d["indicator-id"]
            if metric not in RX | TX:
                continue
            m = PORT.match(obj["res-name"])
            ensure(m, "unrecognized measurement port")
            unit = d["indicator-value-unit"].strip()
            scale = {"dBm": 1, "0.1dBm": 0.1}[unit]
            raw = float(d["indicator-" + d["indicator-value-type"] + "-value"])
            direction = "rx" if metric in RX else "tx"
            port = normalized(m[3], m[4].split("/")[0 if direction == "rx" else -1])
            yield (m[1], m[2], m[3], port, direction, metric), raw * scale


def capture(z, files):
    readings = defaultdict(list)
    alarm = None
    for f in files:
        if f["data_type"] == "ocm":
            continue
        raw = z.read(f["relative_path"])
        ensure(sha(raw) == f["sha256"], "manifest mismatch")
        if f["data_type"] == "alarm":
            ensure(alarm is None, "duplicate alarm file")
            alarm = f
            active = list(alarms(json.loads(raw)))
        elif f["data_type"] == "pm":
            for k, value in power(json.loads(raw)):
                readings[k].append(value)
    ensure(alarm is not None, "missing alarm file")
    sid = sha("".join(sorted(r["sha256"] for r in files)).encode())[:24]
    return {"id": sid, "alarms": active, "readings": readings, "metadata": alarm}


def inventory(rows):
    groups = defaultdict(list)
    for row in rows:
        a, z = [
            tuple(row[k + "_" + side] for k in ("endpoint", "slot", "board", "port")) for side in ("a", "z")
        ]
        groups[(z[0] + "/" + z[1], z[3])].append((row["connection_id"], a, z))
    return groups


def endpoint(snapshot, port, direction):
    candidates = [
        v for k, values in snapshot["readings"].items() if k[:-1] == (*port, direction) for v in values
    ]
    return round(candidates[0], 6) if len(candidates) == 1 else None


def view(reference, current, edges):
    x, y = reference["readings"], current["readings"]
    changes = defaultdict(list)
    for k in sorted(x.keys() & y.keys()):
        if k[-2] == "rx" and len(x[k]) == len(y[k]) == 1:
            changes[k[:4]].append((x[k][0], y[k][0]))
    ports = []
    for (ne, slot, _, port), values in changes.items():
        if len(values) == 1 and min(values[0]) > -60:
            a, b = values[0]
            ports.append({"resource_id": ne + "/" + slot, "port": port, "drop_db": round(a - b, 4)})
    best = sorted(sorted(ports, key=lambda p: (-p["drop_db"], site(p)))[:3], key=site)
    ensure(len(set(map(site, best))) == 3, "expected three distinct measured receivers")
    topology, values = {}, {}
    for p in best:
        routes = []
        for cid, a, z in sorted(edges[(p["resource_id"], p["port"])]):
            routes.append(
                {
                    "connection_id": cid,
                    "source": "/".join(filter(None, a)),
                    "receiver": "/".join(filter(None, z)),
                }
            )
            power_row = {"connection_id": cid}
            for direction, pin in (("rx", z), ("tx", a)):
                power_row[direction + "_dbm"] = {
                    "previous": endpoint(reference, pin, direction),
                    "current": endpoint(current, pin, direction),
                }
            ensure(drop(power_row) == p["drop_db"], "receiver reading differs from screen")
            values[cid] = power_row
        topology[site(p)] = routes
    return {
        "alarms": current["alarms"],
        "changes": {"compared": len(ports), "ports": best},
        "topology": topology,
        "power": values,
    }


def series(folder, sites):
    with archive(folder, "documentation-and-metadata") as meta:
        manifest = table(meta, "manifest")
        for number in sites:
            name = "topology_" + str(number)
            edges = inventory(table(meta, "connection_tables/" + name + "_connections"))
            groups = defaultdict(list)
            for row in manifest:
                if row["topology"] == name and row["fault_type"] == "fiber_degradation":
                    groups[(row["voa_index"], row["snapshot_prefix"])].append(row)
            channels = defaultdict(list)
            with archive(folder, "topology-" + str(number)) as z:
                for (channel, _), files in groups.items():
                    channels[channel].append(capture(z, files))
            for group in channels.values():
                ordered = sorted(
                    group,
                    key=lambda c: (
                        c["metadata"]["state"] == "reset",
                        float(c["metadata"]["attenuation_db"] or 0),
                    ),
                )
                ensure(
                    len(ordered) == 38 and float(ordered[0]["metadata"]["attenuation_db"]) == 0,
                    "incomplete series",
                )
                yield name, edges, ordered


def windows(folder, sites=(1, 2)):
    """Same acquisition, two earlier references. Never mix training and evaluation series."""
    for name, edges, group in series(folder, sites):
        for i, current in enumerate(group[2:-1], 2):
            options = []
            for ref in group[1:i]:  # reserve the 0 dB reference for the original task
                v = view(ref, current, edges)
                ports = v["changes"]["ports"]
                peak = max(p["drop_db"] for p in ports)
                if 8 <= peak <= 12:
                    scope = (v["changes"]["compared"], tuple(site(p) for p in ports))
                    options.append((peak, scope, ref["id"], v))
            adjacent = [
                (lo, hi)
                for lo in options
                for hi in options
                if lo[0] < 10 <= hi[0]
                and lo[1] == hi[1]
                and min(p["drop_db"] for p in hi[3]["changes"]["ports"]) < 10
            ]
            if not adjacent:
                continue
            # Nearest measured crossing, with stable tie breaking. No operational label is used.
            lo, hi = min(adjacent, key=lambda a: (a[1][0] - a[0][0], a[1][0], a[0][2], a[1][2]))
            yield {
                "site": name,
                "series": group[0]["id"],
                "current": current["id"],
                "references": [lo[2], hi[2]],
                "views": [lo[3], hi[3]],
            }


def rebuild(folder, out):
    train, test, key, traces = [], [], [], {}
    sources = defaultdict(list)
    for name, edges, group in series(folder, (1, 2, 3)):
        ref = group[0]
        for current in group[1:]:
            sid, row = current["id"], current["metadata"]
            v = view(ref, current, edges)
            if name == "topology_3":
                test.append([sid, v])
                reset = row["state"] == "reset"
                op = {
                    "reference": ref["id"],
                    "channel": row["voa_index"],
                    "kind": "reset" if reset else "attenuation",
                    "added_db": None if reset else float(row["attenuation_db"]),
                    "source": row["relative_path"],
                    "los": any(a["code"] in {"MUT_LOS", "OSC_LOS", "R_LOS"} for a in v["alarms"]),
                }
                key.append([sid, op])
                continue
            train.append([sid, v])
            peak = max(p["drop_db"] for p in v["changes"]["ports"])
            finding = "recheck_rx" if peak >= THRESHOLD else "below_limit"
            messages = training_messages(v, finding)
            h = digest(messages)
            traces[h] = {"messages": messages}
            sources[h].append({"site": name, "snapshot": sid, "reference": ref["id"], "view": digest(v)})
    ensure((len(train), len(traces), len(test)) == (407, 402, 296), "unexpected sample counts")
    store(out / "data/train_views.jsonl", sorted(train))
    store(out / "data/train.jsonl", [traces[h] for h in sorted(traces)])
    store(out / "data/views.jsonl", sorted(test))
    store(out / "audit/operations.jsonl", sorted(key))
    store(
        out / "audit/lineage.jsonl",
        [
            {"row": i, "h": h, "source": sorted(sources[h], key=lambda r: r["snapshot"])}
            for i, h in enumerate(sorted(traces), 1)
        ],
    )
    store(out / "data/windows.jsonl", sorted(windows(folder), key=lambda w: w["current"]))
    probes = sorted(windows(folder, (3,)), key=lambda w: w["current"])
    store(out / "audit/window_test.jsonl", probes)
    store(out / "data/paired_views.jsonl", paired_inputs(probes).items())
    for f in sorted(out.glob("*/*.jsonl")):
        print(hashfile(f), f.relative_to(out))


def compare(out):
    """Verify the complete derived inputs, including the choice of alternative references."""
    files = (
        "data/train_views.jsonl",
        "data/train.jsonl",
        "data/views.jsonl",
        "data/windows.jsonl",
        "data/paired_views.jsonl",
        "audit/lineage.jsonl",
        "audit/operations.jsonl",
        "audit/window_test.jsonl",
    )
    config = json.loads((HOME / "config.json").read_bytes())
    store(out / "data/sft.jsonl", dataset(out, config["strategy"]))
    for name in (*files, "data/sft.jsonl"):
        ensure(hashfile(out / name) == hashfile(HOME / name), "reconstruction differs " + name)
    ensure(hashfile(out / "data/sft.jsonl") == config["train_sha"], "SFT corpus differs")
    print("All nine reconstructed files match the installed recipe.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare with all installed recipe inputs")
    args = parser.parse_args()
    rebuild(args.archives, args.destination)
    if args.check:
        compare(args.destination)
