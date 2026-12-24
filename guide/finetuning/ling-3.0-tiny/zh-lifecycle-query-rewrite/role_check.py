"""Swap version names without moving the messages. Offline replay or local CPU inference."""

import argparse
import csv
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lesson_search import VERSION, candidates, example_rows, priorities
from order_check import ARCHIVE as ORDER_SHA
from quickfit import (
    DIM,
    ROOT,
    STATES,
    digest,
    expect,
    fp,
    lesson_member,
    reload_weights,
    scores,
)
from verify_order import unpack
from walkthrough import published

LAB = "7ff3504ceb16a0cf9d99272b64d348e7440a676e729868e902e8e29788d0653b"
SHEET = "3adbcf4e3f837ff3fcfb6346c254268179c7f624ae5f699b47eedf55aab4fe40"
RECEIPT = "9fa4b75aa860402e4c0915140992496db9360d0fbc2e875319c2e8ad89b93ef6"
REPLAYS = ("base", "lesson", "shift", "order")
READERS = ("sol", "qwen", "gemma")
CUE = (
    "任务是从两条按时间排列的发言中找出有明确故障反馈的软件版本，发言人可能不同。\n"
    "明确出现异常、仍不行、我也遇到、复现了、报错后求助，算故障。"
    "仅列配置、修复成功、提建议和询问会不会出现，不算。"
    "甲坏了换乙后正常，只有甲。甲坏了换乙还坏，两个都算。"
    "不清楚哪个版本出错时，不把另一版本也算进去。\n"
    "第一条「{}」\n第二条「{}」\n"
    "提到甲的片段「{}」\n提到乙的片段「{}」\n"
    "选择实际被报告出错的版本。A 仅甲，B 仅乙，C 两者都有，D 都无明确证据。只答一个字母。"
)


def order_parameters():
    """Read the fixed offset and weights only. No previously scored A-D rows."""
    path = ROOT / "order-lesson.zip"
    expect(digest(path.read_bytes()) == ORDER_SHA, "Changed order lesson archive")
    with ZipFile(path) as z:
        rows = unpack(
            z.read("adapter_model.safetensors"),
            json.loads(z.read("adapter_config.json")),
        )
        return rows, json.loads(z.read("offset.json"))


def weights():
    """Four base vocabulary rows, two LoRA A matrices and the nontrivial B."""
    raw = lesson_member(ROOT / "dev", "frozen.bin")
    expect(len(raw) == 10 * DIM, "Expected RMSNorm and four BF16 rows")
    base = [[fp(v << 16) for v in w] for w in struct.iter_unpack(f"<{DIM}H", raw)][1:]
    with TemporaryDirectory() as tmp:
        folder = published(Path(tmp) / "lesson")
        a, b = reload_weights(
            folder, json.loads((folder / "training.json").read_bytes()), 4
        )
    order, _ = order_parameters()
    return base + list(a) + order, b


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def project(rows, x):
    return [dot(w, x) for w in rows]


def compact(full):
    """Only the span of these twelve rows affects the three sets of logits."""
    rows, b = full
    basis = []
    for w in rows:
        v = w
        for _ in range(2):  # Reorthogonalize nearly dependent rows.
            for u in basis:
                scale = dot(v, u)
                v = [x - scale * y for x, y in zip(v, u, strict=True)]
        norm = math.sqrt(dot(v, v))
        expect(norm > 1e-12, "Dependent rows")
        basis.append([x / norm for x in v])
    return basis, ([project(basis, w) for w in rows], b)


def logits(model, x):
    rows, b = model
    base = project(rows[:4], x)
    lesson, _ = scores((rows[4:8], b), x, base)
    order = [v + dot(w, x) for v, w in zip(base, rows[8:], strict=True)]
    return dict(base=base, lesson=lesson, order=order)


def align(left, right):
    swapped = [right[j] for j in (1, 0, 2, 3)]
    return left, swapped, [(a + b) / 2 for a, b in zip(left, swapped, strict=True)]


def paired(model, first, second, offset=None):
    """Restore original version order before comparing or averaging logits."""
    left = logits(model, first)
    right = logits(model, second)
    if offset is not None:
        # Add the fixed development offset in *letter* order, before undoing the swap.
        for side in (left, right):
            side["shift"] = [v + d for v, d in zip(side["lesson"], offset, strict=True)]
    return {name: align(left[name], right[name]) for name in left}


def lab():
    path = ROOT / "version-lab.zip"
    expect(digest(path.read_bytes()) == LAB, "Changed version lab")
    return path


def sheet():
    with (
        ZipFile(lab()) as outer,
        ZipFile(BytesIO(outer.read("fresh-sample.zip"))) as inner,
    ):
        data = inner.read("fresh-sample.csv")
    expect(digest(data) == SHEET, "Changed evaluation data")
    return {r["id"]: r for r in csv.DictReader(StringIO(data.decode("ascii")))}


def coordinates(demo=False):
    """Recompute all predictions before opening the three readings or either rank."""
    data = Path(__file__).with_name("roles.csv").read_bytes().replace(b"\r\n", b"\n")
    expect(digest(data) == RECEIPT, "Changed coordinate file")
    _, model = compact(weights())
    offset = None if demo else order_parameters()[1]
    rows = {}
    for r in list(csv.reader(StringIO(data.decode("ascii"))))[1:]:
        key, url1, url2, first, second, *values = r
        if (not url1) != demo:  # Authored cases have no source URLs.
            continue
        x = list(map(float, values))
        expect(
            len(x) == 24 and key not in rows and all(map(math.isfinite, x)),
            "Invalid receipt",
        )
        rows[key] = dict(
            urls=(url1, url2),
            versions=(first, second),
            predictions=paired(model, x[:12], x[12:], offset),
        )
    return rows


def cached():
    rows = coordinates()
    labels = sheet()
    expect(rows.keys() == labels.keys() and len(rows) == 354, "Different cohorts")
    for key, row in rows.items():
        ref = labels[key]
        votes = [STATES[int(ref[name])] for name in READERS]
        majority = "".join(
            "1" if bits.count("1") >= 2 else "0" for bits in zip(*votes, strict=True)
        )
        row.update(
            gold=majority,
            votes=votes,
            ranks=[int(ref["rank" + j]) for j in "01"],
            rates=[float(ref["rate" + j]) for j in "01"],
        )
        for name in ("svm", "previous"):
            row["predictions"][name] = ([float(ref[f"{name}_{i}"]) for i in range(4)],)
    return rows


def decide(key, z, rates):
    p = priorities(z, [(None, r) for r in rates])
    choice = min((0, 1), key=lambda j: (-p[j], digest(f"{key}|{j}".encode())))
    return STATES[z.index(max(z))], choice


def evaluate(rows, name, view):
    """Keep all tickets, including both versions present and neither affected."""
    hits = set()
    source = exact = 0
    individual = [0, 0, 0]
    choices = []
    for key, row in rows.items():
        z = row["predictions"][name][view]
        state, j = decide(key, z, row["rates"])
        choices.append(j)
        found = row["ranks"][j] > 0
        if found and row["gold"][j] == "1":
            hits.add(key)
        source += found
        exact += state == row["gold"]
        for k, vote in enumerate(row["votes"]):
            individual[k] += found and vote[j] == "1"
    by_state = [sum(rows[key]["gold"] == s for key in hits) for s in STATES[:3]]
    return hits, choices, [len(hits), *by_state, source, exact, *individual]


def run(ticket=None):
    rows = cached()
    expect(ticket is None or ticket in rows, "Unknown ticket ID")
    print(
        "354 archived tickets. One forced query each. Joint = affected AND source in top five."
    )
    print(
        "Swapped is realigned. Mean uses two passes. The last three counts use individual AI votes."
    )
    print("head      view       joint early  late  both source exact   sol  qwen gemma")
    primary = {}
    for name in (*REPLAYS, "svm", "previous"):
        side = []
        for i, view in enumerate(
            ("original", "swapped", "mean") if name in REPLAYS else ("archived",)
        ):
            hits, choices, numbers = evaluate(rows, name, i)
            side.append(choices)
            if not i:
                primary[name] = hits
            print(f"{name:9} {view:9}", *(f"{x:5}" for x in numbers))
        if name in REPLAYS:
            flips = sum(a != b for a, b in zip(side[0], side[1], strict=True))
            print(f"  first query changes on {flips}/354 after renaming")
    reachable = {k for k, r in rows.items() if all(r["ranks"])}
    for ref in ("base", "lesson", "shift", "svm", "previous"):
        won = primary["order"] - primary[ref]
        lost = primary[ref] - primary["order"]
        semantic = len(won & reachable) - len(lost & reachable)
        print(
            f"order vs {ref:8}  +{len(won)} -{len(lost)}   both terms reach source {semantic:+}   one {len(won) - len(lost) - semantic:+}"
        )
    if ticket is not None:
        row = rows[ticket]
        print(
            ticket,
            "versions",
            *row["versions"],
            "ranks",
            *row["ranks"],
            "votes",
            *row["votes"],
            "majority",
            row["gold"],
        )
        print(*row["urls"], sep="\n")
        show(ticket, row["versions"], row["rates"], row["predictions"])


def review_reason(actions):
    """A separate two-pass preview. This never changes a benchmark decision."""
    state, j = actions[0]
    if actions[0] != actions[1]:
        return "renaming changed the decision"
    if state == "00":
        return "no clear fault"
    if state[j] == "0":
        return "the forced query conflicts with the predicted state"
    return ""


def show(key, versions, rates, predictions, project=None):
    print(
        "Each cell gives the affected bits and forced first term, in original mention order."
    )
    print("Original / swapped / mean. Archived controls use a single column.")
    for name, series in predictions.items():
        actions = [decide(key, z, rates) for z in series]
        print(name, *(f"{s}/{versions[j]}" for s, j in actions))
        if project and len(series) > 1:
            state, j = actions[0]
            reason = review_reason(actions)
            if reason:
                print("  review required -", reason)
            else:
                print(f'  preview only  repo:{project} is:issue "{versions[j]}"')
                if state == "11":
                    print("  The other version also needs a check.")


def prompt(row, reverse):
    names = [v for v, _ in candidates(row, False)]
    marks = dict(
        zip(names[::-1] if reverse else names, ("【甲】", "【乙】"), strict=True)
    )
    text = [VERSION.sub(lambda m: marks[m[0]], t) for t in row["turns"]]
    pieces = [p.strip() for t in text for p in re.split(r"[，。；！？,;!?\n]", t)]
    quotes = [
        "，".join(p for p in pieces if name in p)[:100] for name in marks.values()
    ]
    return CUE.format(*text, *quotes)


def inputs(path):
    expect(path.stat().st_size <= 32768, "Use a small UTF-8 JSONL file")
    rows = [
        json.loads(s)
        for s in path.read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    expect(1 <= len(rows) <= 4, "Use one to four tickets")
    for r in rows:
        expect(
            isinstance(r, dict) and set(r) == {"id", "project", "turns"},
            "Expected id, project and turns",
        )
        expect(
            isinstance(r["id"], str) and re.fullmatch(r"[\w.-]{1,80}", r["id"]),
            "Invalid ID",
        )
        repo = r["project"]
        expect(
            isinstance(repo, str)
            and re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII)
            and ".." not in repo,
            "Invalid repository",
        )
        turns = r["turns"]
        expect(
            isinstance(turns, list)
            and len(turns) == 2
            and all(
                isinstance(t, str)
                and t.strip()
                and not re.search(r"<\||</?role>|【[甲乙]】", t)
                for t in turns
            ),
            "Expected two nonempty messages without role or version markers",
        )
        candidates(r, False)
    expect(len({r["id"] for r in rows}) == len(rows), "Repeated ID")
    return rows


def prompts(tokenizer, row):
    for reverse in (False, True):
        seq = tokenizer.apply_chat_template(
            [dict(role="user", content=prompt(row, reverse))],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        expect(0 < len(seq) <= 768, "The input exceeds 768 tokens")
        yield seq, [len(seq) - 1]


def encode(decoder, tokenizer, rows, model):
    """Keep the two prompts together and stay under the CPU decoder's token limit."""
    tasks = [task for row in rows for task in prompts(tokenizer, row)]
    largest = max(len(seq) for seq, _ in tasks)
    group = min(4, 3072 // (2 * largest))
    for start in range(0, len(rows), group):
        block = rows[start : start + group]
        print("Encoding on CPU", *(r["id"] for r in block), flush=True)
        z, x = decoder.forward(
            tasks[2 * start : 2 * (start + len(block))], save_hidden=True
        )
        states = x[:, 0].tolist()
        for v, expected in zip(states, z[:, 0].tolist(), strict=True):
            real = project(model[0][:4], v)
            expect(
                max(abs(a - b) for a, b in zip(real, expected, strict=True)) < 1e-4,
                "Base row mismatch",
            )
        for i, row in enumerate(block):
            yield row["id"], paired(model, states[2 * i], states[2 * i + 1])


def live(path, rows):
    """Use the lesson's fixed CPU implementation. No downloads or checkpoint Python."""
    from importlib.util import find_spec

    if not all(find_spec(name) for name in ("numpy", "tokenizers")):
        raise SystemExit(
            "Fresh CPU inference requires two packages. Run "
            "python -m pip install numpy==2.1.3 tokenizers==0.22.1 "
            "or use --demo without installing packages."
        )
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"
    archive = lab()
    sys.path.insert(0, str(archive))
    try:
        import cpu_ling as cpu
    finally:
        sys.path.pop(0)
    expect(
        Path(cpu.__file__).resolve() == archive.resolve() / "cpu_ling.py",
        "Unexpected CPU module",
    )
    with ZipFile(archive) as files, TemporaryDirectory() as tmp:
        record = Path(tmp) / "checkpoint.json"
        record.write_bytes(files.read("checkpoint.json"))
        cpu.check_model(path, record, deep=True)
    return dict(encode(cpu.Decoder(path), cpu.SimpleTokenizer(path), rows, weights()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo", action="store_true", help="Replay the four authored examples offline"
    )
    mode.add_argument(
        "--ticket", help="Inspect one archived ID after the full offline check"
    )
    mode.add_argument(
        "--model",
        type=Path,
        help="Local Ling-3.0-tiny directory for fresh CPU inference",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="With --model, supply a UTF-8 JSONL file like example.jsonl",
    )
    args = parser.parse_args()
    if args.input and not args.model:
        parser.error("--input requires --model")
    if args.model or args.demo:
        if args.demo:
            rows = example_rows()
            demo = coordinates(True)
            expect(
                len(demo) == len(rows) == 4 and set(demo) == {r["id"] for r in rows},
                "Different examples",
            )
            result = {key: d["predictions"] for key, d in demo.items()}
            print("Authored examples only. Excluded from all retrieval counts.")
        else:
            rows = inputs(args.input or ROOT / "example.jsonl")
            result = live(args.model, rows)
        for r in rows:
            versions, rates = zip(*candidates(r, False), strict=True)
            print(r["id"])
            if args.demo:
                expect(versions == demo[r["id"]]["versions"], "Different version order")
                print(*r["turns"])
            show(r["id"], versions, rates, result[r["id"]], r["project"])
    else:
        run(args.ticket)


if __name__ == "__main__":
    main()
