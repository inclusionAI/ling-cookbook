# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Freeze source-backed lifecycle passages, conversational rewrites and BM25 qrels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = DATA / "sources"
SNAPSHOT = date(2026, 12, 3)
SEED = 3017
OFFICIAL = {
    "python-versions.html": "https://devguide.python.org/versions/",
    "nodejs-schedule.json": "https://github.com/nodejs/Release/blob/main/schedule.json",
    "postgres-versioning.html": "https://www.postgresql.org/support/versioning/",
    "dotnet-support.html": "https://dotnet.microsoft.com/en-us/platform/support/policy/dotnet-core",
}
TRAIN_PROJECTS = ("Python", "Node.js")
TEST_PROJECTS = ("PostgreSQL", ".NET")
EVENT = {
    "release": ("首次发布", "首个正式版什么时候上线", "最初的发布日期是什么", "什么时候发的首个正式版"),
    "eol": ("停止维护", "维护期什么时候结束", "官方什么时候停止支持", "什么时候到生命周期终点"),
    "lts": ("进入长期支持", "长期支持什么时候开始", "什么时候切到 LTS", "哪时成为长期支持版本"),
    "maintenance": ("进入维护期", "何时转为只做维护", "维护模式什么时候开始", "什么时候切入维护阶段"),
    "patch": ("最新补丁发布", "最新一次补丁什么时候发布", "支持表里的最新补丁日期是什么", "最近的补丁什么时候发布"),
}
KINDS = ("entity", "time", "entity_time")


class Tables(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.feed(html)
        self.finish_row()

    def finish_cell(self):
        if self.row is not None and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
        self.cell = None

    def finish_row(self):
        self.finish_cell()
        if self.row:
            self.rows.append(self.row)
        self.row = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.finish_row()
            self.row = []
        elif self.row is not None and tag in {"th", "td"}:
            self.finish_cell()
            self.cell = []

    def handle_endtag(self, tag):
        if tag in {"th", "td"}:
            self.finish_cell()
        elif tag in {"tr", "table"}:
            self.finish_row()

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)


def normalize_date(raw: str) -> str:
    raw = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}", raw):
        date.fromisoformat(f"{raw}-01")
        return raw
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return date.fromisoformat(raw).isoformat()
    return datetime.strptime(raw, "%B %d, %Y").date().isoformat()


def build_corpus():
    corpus = []

    def add(project, version, event, raw_date, source, status=None, patch=None, display=None):
        if raw_date in {"", "-", "–", "—", "TBD"}:
            return
        iso = normalize_date(raw_date)
        if event == "release" and iso > SNAPSHOT.isoformat():
            return
        if status is None:
            status = "planned" if iso > SNAPSHOT.isoformat() else "recorded"
        year, month = iso.split("-")[:2]
        label = display or f"{project} {version}"
        action = EVENT[event][0]
        sentence = f"{label} {action}，日期 {iso}（{year} 年 {int(month)} 月）。"
        if status == "planned":
            sentence = f"{label} 预计{action}，计划时间 {iso}（{year} 年 {int(month)} 月）。"
        if patch:
            sentence += f" 补丁版本 {patch}。"
        if event == "eol":
            sentence += " 官方支持结束，停止接收常规维护更新。"
        if event == "lts":
            sentence += " 长期支持（LTS）的开始时间。"
        corpus.append({
            "doc_id": f"{project.lower().replace('.', '')}-{version}-{event}",
            "project": project, "version": version, "entity": label, "event": event,
            "date": iso, "precision": "month" if len(iso) == 7 else "day",
            "status": status, "source": source, "source_url": OFFICIAL[source],
            "text": sentence,
        })

    python_source = "python-versions.html"
    for cells in Tables((SOURCES / python_source).read_text(encoding="utf-8")).rows:
        if len(cells) >= 5 and re.fullmatch(r"3\.\d+", cells[0]):
            version, _, status, released, eol = cells[:5]
            if not re.match(r"\d{4}-\d{2}", released):
                continue
            add("Python", version, "release", released, python_source)
            add("Python", version, "eol", eol, python_source,
                "recorded" if status == "end-of-life" else "planned")

    node_source = "nodejs-schedule.json"
    release = json.loads((SOURCES / node_source).read_text(encoding="utf-8"))
    for tag, key_dates in release.items():
        if not re.fullmatch(r"v\d+", tag) or key_dates["start"] > SNAPSHOT.isoformat():
            continue
        for source_key, event in (("start", "release"), ("lts", "lts"),
                                  ("maintenance", "maintenance"), ("end", "eol")):
            if source_key in key_dates:
                add("Node.js", tag[1:], event, key_dates[source_key], node_source)

    pg_source = "postgres-versioning.html"
    for cells in Tables((SOURCES / pg_source).read_text(encoding="utf-8")).rows:
        if len(cells) >= 5 and re.fullmatch(r"\d+(?:\.\d+)?", cells[0]):
            version, _, supported, released, eol = cells[:5]
            add("PostgreSQL", version, "release", released, pg_source)
            add("PostgreSQL", version, "eol", eol, pg_source,
                "planned" if supported.lower() == "yes" else "recorded")

    dot_source = "dotnet-support.html"
    for cells in Tables((SOURCES / dot_source).read_text(encoding="utf-8")).rows:
        if len(cells) >= 5 and (match := re.fullmatch(r"\.NET(?: Core)? (\d+(?:\.\d+)?)", cells[0])):
            version = match[1]
            display, released, patch, patch_date = cells[:4]
            add(".NET", version, "release", released, dot_source, display=display)
            add(".NET", version, "eol", cells[-1], dot_source, display=display)
            add(".NET", version, "patch", patch_date, dot_source, patch=patch, display=display)
    documents = sorted(corpus, key=lambda row: row["doc_id"])
    assert len(documents) == len({d["doc_id"] for d in documents}), "Duplicate official event"
    assert set(d["project"] for d in documents) == set(TRAIN_PROJECTS + TEST_PROJECTS)
    return documents


def exchange(first, reply):
    return [{"role": "user", "content": first}, {"role": "assistant", "content": reply}]


def question(row, kind, style, peers, universe, held_out):
    entity, project, event, iso = (row[k] for k in ("entity", "project", "event", "date"))
    action, *phrases = EVENT[event]
    detail = (f"预计什么时候{action}" if row["status"] == "planned" else phrases[style % len(phrases)])
    eol = f"{detail}？"
    peer = peers[style % len(peers)]
    year, month = iso.split("-")[:2]
    period = f"{year} 年" if style % 2 == 0 else f"{year} 年 {int(month)} 月"
    prefix = iso[:4] if style % 2 == 0 else iso[:7]
    context = f"预计{action}" if row["status"] == "planned" else action

    if kind == "time":
        stems = (
            (f"我在整理 {project} {period} 的版本年表。", "好的，你想查里面的哪一个生命周期节点？"),
            (f"在 {project} 的发行档案里只查 {period}。", "已限定到这段时间。"),
            (f"先把 {project} 的范围定在 {period}，我在校对时间轴。", "可以，按你选的时间窗口查。"),
        ) if held_out else (
            (f"我要查 {project} 的历史记录，时间选在 {period}。", "你想接着确认什么？"),
            (f"我的笔记只列 {project} 在 {period} 内的记录。", "知道了，继续核对节点吧。"),
            (f"帮我按 {period} 这一栏找 {project} 的资料。", "这一栏的时间范围已经明确。"),
        )
        after = [
            f"这个范围内哪些版本有{context}的记录？",
            f"那这段期间有哪个版本{context}？",
            f"当时{context}的是哪些版本？",
        ][style % 3]
        gold = f"{project} {period} {context}的版本"
        relevant = sorted(d["doc_id"] for d in universe
                          if d["project"] == project and d["event"] == event
                          and d["status"] == row["status"] and d["date"].startswith(prefix))
        assert row["doc_id"] in relevant
        history = exchange(*stems[style % len(stems)])
        constraint = {"type": "period", "value": prefix}
    elif kind == "entity_time":
        stems = (
            (f"审稿人问到 {entity} 的时间线，我手头只核对 {period}。", "好，我会按你说的版本和时段查。"),
            (f"{entity} 的档案里要看 {period} 这一段，别翻到前后两段。", "明白，先锁定这一段的记录。"),
            (f"我在看 {entity} 的变更记录，定位到 {period} 了。", "继续核对这段时间的节点吧。"),
        ) if held_out else (
            (f"我想检查 {entity}，范围定在 {period}。", "好的，查看这个时间范围内的版本资料。"),
            (f"只核对 {entity} 在 {period} 的节点。", "已记下版本和时段。"),
            (f"我正在整理 {entity} 的阶段记录，这次先看 {period}。", "可以，先看这段时间。"),
        )
        after = [f"那它当时{eol}", f"同一时段里它{eol}", f"那段时间内，它{eol}"][style % 3]
        gold = f"{entity} 在 {period} {context}的时间"
        relevant = [row["doc_id"]]
        history = exchange(*stems[style % len(stems)])
        constraint = {"type": "period", "value": prefix}
    else:
        stems = (
            (f"在 {peer} 和 {entity} 里，我先查后面那个。", "好，接下来只看后面提到的分支。"),
            (f"我正在核对 {entity} 的版本公告。旁边还有 {peer}，但它是另一张表。", "我先按第一张表的版本核对。"),
            (f"今天要写 {entity} 的兼容性说明，先看看它的发布历史。", "可以，版本范围已经确定。"),
        ) if held_out else (
            (f"先选 {entity}，稍后再看 {peer}。", "好的，我们从第一个版本开始。"),
            (f"之前整理了 {peer}，接下来切换到 {entity}。", "好，接下来核对刚切换过来的版本。"),
            (f"我现在在看 {entity} 的生命周期。", "好的，你想确认哪个节点？"),
        )
        after = [f"那它{eol}", f"这个版本{eol}", f"接着查，它{eol}"][style % 3]
        gold = f"{entity} {context}的时间"
        relevant = [row["doc_id"]]
        history = exchange(*stems[style % len(stems)])
        constraint = None

    return {
        "project": project, "version": None if kind == "time" else row["version"],
        "category": kind, "event": event, "time_constraint": constraint,
        "history": history, "follow_up": after, "rewrite": gold,
        "relevance": dict.fromkeys(relevant, 2),
    }


def make_rows(docs, universe, split, project, per_kind):
    rng = random.Random(f"{SEED}:{split}:{project}")
    examples = []
    versions = sorted({doc["entity"] for doc in docs})
    used = set()
    for kind in KINDS:
        candidates = [(doc, style) for doc in docs for style in range(12)]
        rng.shuffle(candidates)
        added = 0
        for doc, style in candidates:
            peers = [version for version in versions if version != doc["entity"]]
            row = question(doc, kind, style, peers, universe, split == "test")
            key = (tuple(m["content"] for m in row["history"]), row["follow_up"])
            if key in used:
                continue
            if split != "test" and any(d not in {item["doc_id"] for item in docs} for d in row["relevance"]):
                continue
            used.add(key)
            row["id"] = f"{split}-{project.lower().replace('.', '')}-{kind}-{added + 1:03d}"
            examples.append(row)
            added += 1
            if added == per_kind:
                break
        if added != per_kind:
            raise ValueError(f"Only {added}/{per_kind} {split} examples for {project} {kind}")
    rng.shuffle(examples)
    return examples


def jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def tokenize(text):
    text = text.lower().replace("postgres ", "postgresql ").replace("dotnet", ".net")
    spans = re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+(?:\.[a-z0-9]+)*", text)
    tokens = []
    for span in spans:
        if "\u3400" <= span[0] <= "\u9fff":
            tokens.extend(span)
            tokens.extend(span[i:i + 2] for i in range(len(span) - 1))
        else:
            tokens.append(span)
    return tokens


class BM25:
    def __init__(self, corpus, k1=1.2, b=0.75):
        self.documents = corpus
        self.counts = [Counter(tokenize(doc["text"])) for doc in corpus]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / len(corpus)
        self.frequency = Counter(token for doc in self.counts for token in doc)
        self.k1 = k1
        self.b = b

    def rank(self, query, k=10):
        query = set(tokenize(query))
        scored = []
        for doc, count, length in zip(self.documents, self.counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            terms = sorted(query & count.keys())
            score = sum(math.log1p((len(self.documents) - self.frequency[t] + 0.5)
                                   / (self.frequency[t] + 0.5))
                        * count[t] * (self.k1 + 1) / (count[t] + norm) for t in terms)
            if score > 0:
                scored.append((score, doc["doc_id"]))
        return [doc_id for _, doc_id in sorted(scored, key=lambda item: (-item[0], item[1]))[:k]]


def ndcg(ranked, relevant, k=10):
    def dcg(grades):
        return sum((2**rel - 1) / math.log2(pos + 2) for pos, rel in enumerate(grades[:k]))

    ideal = dcg(sorted(relevant.values(), reverse=True))
    return dcg([relevant.get(doc, 0) for doc in ranked]) / ideal if ideal else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-corpus", type=Path, help="Regenerate from the released normalized corpus")
    parser.add_argument("--manifest", type=Path, help="Manifest packaged with the released corpus")
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    if args.from_corpus:
        if args.manifest is None:
            parser.error("--from-corpus requires --manifest")
        frozen = json.loads(args.manifest.read_text(encoding="utf-8"))
        if hashlib.sha256(args.from_corpus.read_bytes()).hexdigest() != frozen["sha256"]["corpus.jsonl"]:
            raise ValueError("Released corpus hash mismatch")
        corpus = [json.loads(line) for line in args.from_corpus.read_text(encoding="utf-8").splitlines()]
        metadata = frozen["sources"]
    else:
        metadata = json.loads((SOURCES / "source-manifest.json").read_text(encoding="utf-8"))
        for name, url in OFFICIAL.items():
            sha = hashlib.sha256((SOURCES / name).read_bytes()).hexdigest()
            known = metadata.get(name, {}).get("sha256")
            if known is not None and sha != known:
                raise ValueError(f"Source changed after snapshot: {name}")
            metadata[name] = {**metadata.get(name, {}), "url": url, "sha256": sha}
        corpus = build_corpus()
    by_project = defaultdict(list)
    for doc in corpus:
        by_project[doc["project"]].append(doc)

    splits = {"train": [], "dev": [], "test": []}
    for project in TRAIN_PROJECTS:
        docs = by_project[project]
        versions = sorted({doc["version"] for doc in docs}, key=lambda s: tuple(map(int, s.split("."))))
        shuffled = versions[:]
        random.Random(f"{SEED}:{project}:versions").shuffle(shuffled)
        dev_versions = set(shuffled[:max(4, len(versions) // 5)])
        for split, n in (("train", 80), ("dev", 10)):
            eligible = [d for d in docs if (d["version"] in dev_versions) == (split == "dev")]
            splits[split] += make_rows(eligible, docs, split, project, n)
    for project in TEST_PROJECTS:
        docs = by_project[project]
        splits["test"] += make_rows(docs, docs, "test", project, 20)

    assert {r["project"] for r in splits["train"] + splits["dev"]} == set(TRAIN_PROJECTS)
    assert Counter(r["project"] for r in splits["test"]) == dict.fromkeys(TEST_PROJECTS, 60)
    train_docs = {d for r in splits["train"] for d in r["relevance"]}
    dev_docs = {d for r in splits["dev"] for d in r["relevance"]}
    assert not train_docs & dev_docs
    ids = [r["id"] for rows in splits.values() for r in rows]
    assert len(set(ids)) == len(ids)

    random.Random(SEED).shuffle(splits["train"])
    pilot = []
    for project in TRAIN_PROJECTS:
        for kind in KINDS:
            pilot.extend([r for r in splits["dev"] if r["project"] == project and r["category"] == kind][:5])
    assert len(pilot) == 30
    files = {"corpus": corpus, **splits, "pilot": pilot}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        jsonl(args.output / f"{name}.jsonl", rows)

    manifest = {
        "snapshot": SNAPSHOT.isoformat(), "seed": SEED, "sources": metadata,
        "counts": {k: len(v) for k, v in {**splits, "corpus": corpus, "pilot": pilot}.items()},
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output / f"{name}.jsonl" for name in files)},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    bm25 = BM25(corpus)
    scores = {field: sum(ndcg(bm25.rank(row[field]), row["relevance"]) for row in pilot) / len(pilot)
              for field in ("follow_up", "rewrite")}
    print(json.dumps({"data": manifest["counts"], "pilot_nDCG@10": scores}, ensure_ascii=False))
    assert scores["rewrite"] > scores["follow_up"], "Gold rewrite must aid retrieval on pilot"


if __name__ == "__main__":
    main()
