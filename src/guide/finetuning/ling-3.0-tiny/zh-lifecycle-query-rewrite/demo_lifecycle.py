# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Replay Chinese lifecycle retrieval and inspect the official evidence on CPU."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
from urllib.parse import urlsplit

from evaluate import digest, frozen_inputs, read_json, read_jsonl
from retrieve_version import GroundedVersionRanker, grounded_query_entity


ROOT = Path(__file__).resolve().parent
DEMO_CASES = ("source-pg-hubs10", "source-dn-lifecycle9")
EVENT_NAMES = {
    "eol": "停止支持",
    "release": "首次发布",
    "maintenance": "进入维护",
    "patch": "最新补丁",
    "lts": "进入长期支持",
}
VERSION_STATUS = {
    "matched": "已识别版本，快照内有同版本文档",
    "out_of_corpus": "已识别版本，快照内没有同版本文档",
    "unresolved": "版本待确认，建议补充具体版本号",
}
STYLES = """
:root { color-scheme: light; font: 16px/1.6 system-ui, sans-serif; color: #183147; background: #edf3f6; }
body { margin: 0; }
main { max-width: 64rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }
h1 { margin: 0; font-size: clamp(1.75rem, 4vw, 2.8rem); line-height: 1.18; }
header { margin-bottom: 1.5rem; }
header p, .meta { color: #435d71; }
.case { background: white; border: 1px solid #c0d2dd; border-radius: 0.75rem; margin: 0.65rem 0; }
.case > summary { font-weight: 700; padding: 0.85rem 1rem; }
summary { cursor: pointer; overflow-wrap: anywhere; }
summary:focus-visible, a:focus-visible { outline: 3px solid #136db0; outline-offset: 3px; }
.panel { padding: 0 1rem 1rem; }
dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(16rem, 100%), 1fr)); gap: 0.6rem; }
dl div { background: #f2f7fa; border-radius: 0.45rem; padding: 0.65rem; overflow-wrap: anywhere; }
dt { color: #435d71; font-size: 0.9rem; }
dd { margin: 0; font-weight: 650; }
ol { margin: 0; padding-left: 2rem; }
li { padding: 0.23rem 0; overflow-wrap: anywhere; }
.history { margin: 0.5rem 0 1rem; }
a { color: #125b91; }
.state { padding: 0.5rem 0.7rem; border-left: 4px solid #507388; background: #eff6f9; }
.state.unresolved, .state.out_of_corpus { border-color: #a15912; background: #fff4e1; }
h2 { margin: 0.85rem 0 0.25rem; font-size: 1.1rem; }
"""


def load_public_replays(manifest_hash):
    cases_path = ROOT / "public-scenarios.jsonl"
    protocol = read_json(ROOT / "public-scenarios-protocol.json")
    for actual, key in (
        (digest(cases_path), "cases_sha256"),
        (manifest_hash, "data_manifest_sha256"),
        (digest(ROOT / "retrieve_version.py"), "reranker_sha256"),
        (digest(ROOT / "version_order.py"), "order_sha256"),
    ):
        if protocol[key] != actual:
            raise ValueError(f"Public replay input changed: {key}")

    cases = read_jsonl(cases_path)
    predictions = read_jsonl(ROOT / "public-scenarios-predictions.jsonl")
    by_id = {row["id"]: row["queries"]["qlora"] for row in predictions}
    case_ids = {row["id"] for row in cases}
    if len(cases) != len(case_ids) or len(predictions) != len(by_id) or case_ids != by_id.keys():
        raise ValueError("Replay cases and saved predictions do not correspond one-to-one")
    by_case = {row["id"]: row for row in cases}
    ordered = list(DEMO_CASES) + [row["id"] for row in cases if row["id"] not in DEMO_CASES]
    return [(by_case[case_id], by_id[case_id], "recorded_qlora") for case_id in ordered]


def inspect(case, raw_query, origin, ranker, documents, top_k):
    query, version = grounded_query_entity(case, raw_query)
    evidence = []
    fields = ("doc_id", "entity", "event", "date", "precision", "status", "source_url")
    for rank, doc_id in enumerate(ranker.rank(case, raw_query, k=top_k), 1):
        doc = documents[doc_id]
        evidence.append({"rank": rank, **{field: doc[field] for field in fields}})
    status = "unresolved"
    if version is not None:
        status = "matched" if version in ranker.entities.values() else "out_of_corpus"
    return {
        "id": case.get("id", "custom"),
        "history": case["history"],
        "follow_up": case["follow_up"],
        "scenario_source_url": case.get("scenario_source_url"),
        "rewrite": raw_query,
        "rewrite_origin": origin,
        "retrieval_query": query,
        "grounded_version": list(version) if version else None,
        "version_status": status,
        "evidence": evidence,
    }


def source_link(url, label):
    link = urlsplit(url or "")
    if link.scheme == "https" and link.hostname:
        return f'<a href="{escape(url)}" target="_blank" rel="noreferrer">{label}</a>'
    return ""


def render_case(report, is_first):
    origin = "已保存的 LoRA 改写" if report["rewrite_origin"] == "recorded_qlora" else "传入的改写"
    queries = [("原追问", report["follow_up"]), (origin, report["rewrite"])]
    if report["retrieval_query"] != report["rewrite"]:
        queries.append(("序次纠正后的检索查询", report["retrieval_query"]))
    query_html = "".join(f"<div><dt>{label}</dt><dd>{escape(value)}</dd></div>" for label, value in queries)
    turns = {"user": "用户", "assistant": "助手"}
    history = "".join(
        f"<li>{turns.get(turn['role'], '消息')} · {escape(turn['content'])}</li>"
        for turn in report["history"]
    )
    status = report["version_status"]
    labels = {"day": "精确到日", "month": "精确到月", "recorded": "已记录", "planned": "计划"}
    records = []
    for row in report["evidence"]:
        detail = " · ".join([
            EVENT_NAMES.get(row["event"], row["event"]),
            row["date"],
            labels[row["precision"]],
            labels[row["status"]],
        ])
        source = source_link(row["source_url"], "官方来源")
        records.append(f"<li><strong>{escape(row['entity'])}</strong> · {escape(detail)} · {source}</li>")
    scenario = source_link(report["scenario_source_url"], "公开场景来源")
    opening = " open" if is_first else ""
    return (
        f'<details class="case" name="case"{opening}><summary>{escape(report["follow_up"])}</summary>'
        f'<div class="panel"><dl>{query_html}</dl><details class="history"><summary>对话历史</summary>'
        f'<ol>{history}</ol></details><p class="state {status}">{VERSION_STATUS[status]}</p>'
        f'<h2>候选证据</h2><ol>{"".join(records)}</ol><p class="meta">{scenario}</p></div></details>'
    )


def render_page(reports, snapshot):
    cases = "".join(render_case(report, index == 0) for index, report in enumerate(reports))
    return (
        '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>版本生命周期检索演示</title><style>{STYLES}</style></head><body><main>'
        '<header><h1>版本生命周期检索演示</h1>'
        f'<p>{len(reports)} 个对话 · {escape(snapshot)} 官方资料快照</p></header>'
        f'{cases}</main></body></html>\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case-id", help="Replay one public case (default: replay all 16)")
    mode.add_argument("--dialogue", type=Path, help="Inspect a dialogue and a query from live inference")
    parser.add_argument("--query", help="Uncorrected rewrite for --dialogue")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--html", type=Path, help="Write a self-contained browser replay")
    args = parser.parse_args()
    if bool(args.dialogue) != bool(args.query and args.query.strip()):
        parser.error("--dialogue and a nonempty --query must be supplied together")

    _, corpus, manifest_hash = frozen_inputs(args.data_dir, "test")
    snapshot = read_json(args.data_dir / "manifest.json")["snapshot"]
    ranker = GroundedVersionRanker(corpus)
    documents = {doc["doc_id"]: doc for doc in corpus}
    if args.dialogue:
        jobs = [(read_json(args.dialogue), args.query.strip(), "provided")]
    else:
        jobs = load_public_replays(manifest_hash)
        if args.case_id:
            jobs = [job for job in jobs if job[0]["id"] == args.case_id]
            if not jobs:
                parser.error(f"Unknown public case: {args.case_id}")
    reports = [inspect(*job, ranker, documents, args.top_k) for job in jobs]
    if args.html:
        args.html.write_text(render_page(reports, snapshot), encoding="utf-8")
    else:
        print(json.dumps({"snapshot": snapshot, "cases": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
