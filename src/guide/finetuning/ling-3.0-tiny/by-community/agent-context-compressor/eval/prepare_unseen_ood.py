"""Build an unseen-schema & unseen-stack OOD tool-response benchmark (`unseen_tool_ood.jsonl`).

Strictly disjoint from all training schemas/stacks in `data_pipeline/build_real_dataset.py`:
- `unseen_json_ecommerce`: orders -> shipments -> warehouses
- `unseen_json_iam`: principals -> role_bindings -> policy_documents
- `unseen_code_go_grpc`: Go source files + goroutine panic stacks
- `unseen_code_ts_sql`: TypeScript/Node.js source files + QueryFailedError / TypeError stacks

Balanced 3 states (`high`, `partial`, `none`) across both modalities and rotated across
[2400, 4400, 6200] approximate token lengths.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ling_compress.chunkers import Modality, chunk_document, estimate_tokens
from ling_compress.prompts import build_messages
from ling_compress.schema import CompressorOutput, Relevance, parse_compressor_output


def _bucket(tokens: int) -> str:
    if tokens <= 4200:
        return "2k-4k"
    if tokens <= 8500:
        return "8k"
    return "16k"


def _fresh(prefix: str, lo: int, hi: int, seen: set[str], rng: random.Random, sep: str = "-") -> str:
    val = f"{prefix}{sep}{rng.randint(lo, hi)}"
    while val in seen:
        val = f"{prefix}{sep}{rng.randint(lo, hi)}"
    seen.add(val)
    return val


def _join_with_spans(parts: list[str], sep: str = "\n") -> tuple[str, list[tuple[int, int]]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx > 0 and sep:
            out.append(sep)
            cursor += len(sep)
        start = cursor
        out.append(part)
        cursor += len(part)
        spans.append((start, cursor))
    return "".join(out), spans


def _finalize_record(
    sample_id: str,
    group_id: str,
    schema_family: str,
    modality: Modality,
    gold_state: Relevance,
    query: str,
    raw_text: str,
    gold_spans: list[tuple[int, int]] | None,
    gold_markers: list[str] | None,
    missing_reason: str | None,
    gold_answer: str | None,
    structured_gold: dict[str, Any] | None = None,
) -> dict[str, Any]:
    blocks = chunk_document(raw_text, modality=modality)
    assert len(blocks) >= 4, f"{sample_id} produced too few blocks ({len(blocks)})"
    for b in blocks:
        if raw_text[b.char_start : b.char_end] != b.text:
            raise AssertionError(f"Offset mismatch in {sample_id}:{b.block_id}")

    valid_ids = [b.block_id for b in blocks]
    if gold_state == "none":
        gold_blocks: list[str] = []
        final_missing = missing_reason or "未找到目标关联证据"
    else:
        if gold_spans is not None:
            gold_blocks = [
                b.block_id
                for b in blocks
                if any(b.char_start < g_end and b.char_end > g_start for g_start, g_end in gold_spans)
            ]
        else:
            markers = gold_markers or []
            gold_blocks = [b.block_id for b in blocks if any(m in b.text for m in markers)]
        assert gold_blocks, f"{sample_id} has empty gold_blocks for state={gold_state}"
        assert len(gold_blocks) < max(2, int(len(blocks) * 0.45)), f"{sample_id} gold ratio too high"
        final_missing = None if gold_state == "high" else (missing_reason or "缺失关键关联块")

    output = CompressorOutput(
        modality=modality,
        kept_blocks=gold_blocks,
        relevance=gold_state,
        key_facts=[],
        missing_info=final_missing,
    )
    messages = build_messages(query=query, blocks=blocks, modality=modality, mode="pure_pointer")
    assistant_json = json.dumps(output.model_dump(), ensure_ascii=False)
    parsed = parse_compressor_output(assistant_json, valid_block_ids=valid_ids)
    assert parsed.is_fully_compliant, f"{sample_id} invalid gold JSON: {parsed.error}"
    messages.append({"role": "assistant", "content": assistant_json})

    approx_in = sum(
        estimate_tokens(m["content"], modality=modality if i == 1 else None)
        for i, m in enumerate(messages[:-1])
    )
    rec: dict[str, Any] = {
        "id": sample_id,
        "group_id": group_id,
        "source": "unseen_tool_ood_v1",
        "schema_family": schema_family,
        "mode": "pure_pointer",
        "modality": modality,
        "gold_state": gold_state,
        "length_bucket": _bucket(approx_in),
        "approx_input_tokens": approx_in,
        "query": query,
        "raw_text": raw_text,
        "valid_block_ids": valid_ids,
        "block_token_counts": {b.block_id: b.approx_tokens for b in blocks},
        "gold_blocks": gold_blocks,
        "gold_answer": None if gold_state == "none" else gold_answer,
        "is_negative": gold_state == "none",
        "messages": messages,
    }
    if structured_gold is not None:
        rec["structured_gold"] = structured_gold
    return rec


def _build_unseen_ecommerce_json(
    idx: int,
    state: Relevance,
    target_len: int,
    rng: random.Random,
) -> dict[str, Any]:
    used_o, used_s, used_w = set(), set(), set()
    order_no = _fresh("ORD", 10000, 99999, used_o, rng)
    ship_id = _fresh("SHP", 100000, 999999, used_s, rng)
    wh_code = _fresh("WH", 100, 999, used_w, rng)
    sup_email = f"ops-{wh_code.lower()}@fulfill.example"
    sla_hrs = rng.choice([12, 24, 36, 48])

    hop1 = {"order_no": order_no, "shipment_id": ship_id, "payment_status": "held", "total_usd": round(rng.uniform(80, 980), 2)}
    hop2 = {"shipment_id": ship_id, "warehouse_code": wh_code, "carrier_status": "customs_hold", "weight_kg": round(rng.uniform(1.2, 22.0), 1)}
    hop3 = {"warehouse_code": wh_code, "supervisor_email": sup_email, "cold_chain_sla_hrs": sla_hrs, "dock_locked": True}

    env = {"system": "wms_fulfillment_v3", "export_id": f"exp-{idx:05d}"}
    orders: list[dict[str, Any]] = []
    shipments: list[dict[str, Any]] = []
    warehouses: list[dict[str, Any]] = []
    est = estimate_tokens(json.dumps({**env, "orders": [hop1], "shipments": [hop2], "warehouses": [hop3]}, indent=2), modality="json_api")
    n = 0
    while est < target_len:
        n += 1
        do = _fresh("ORD", 10000, 99999, used_o, rng)
        ds = _fresh("SHP", 100000, 999999, used_s, rng)
        dw = _fresh("WH", 100, 999, used_w, rng)
        lk = n % 3 == 0
        f1 = {"order_no": do, "shipment_id": ds, "payment_status": "held" if lk else "settled", "total_usd": 412.5 if lk else 39.0}
        f2 = {"shipment_id": ds, "warehouse_code": dw, "carrier_status": "customs_hold" if lk else "in_transit", "weight_kg": 8.4 if lk else 1.5}
        f3 = {"warehouse_code": dw, "supervisor_email": f"ops-{dw.lower()}@fulfill.example", "cold_chain_sla_hrs": 24 if lk else 72, "dock_locked": lk}
        orders.append(f1)
        shipments.append(f2)
        warehouses.append(f3)
        est += estimate_tokens(json.dumps([f1, f2, f3], indent=2), modality="json_api")

    query = (
        f"追踪滞留订单 `{order_no}` 的 3 跳履约链：先查 `shipment_id`，再定位 `warehouse_code`，"
        f"最后查出该仓库的负责人邮箱 `supervisor_email` 与冷链 SLA `cold_chain_sla_hrs`。"
    )
    if state == "high":
        orders.insert(rng.randint(0, len(orders)), hop1)
        shipments.insert(rng.randint(0, len(shipments)), hop2)
        warehouses.insert(rng.randint(0, len(warehouses)), hop3)
        markers = [f'"{order_no}"', f'"{ship_id}"', f'"{wh_code}"']
        sg: dict[str, Any] = {"known": {"shipment_id": ship_id, "warehouse_code": wh_code, "supervisor_email": sup_email, "cold_chain_sla_hrs": sla_hrs}, "unknown": []}
        miss, ans = None, f"{order_no} -> {ship_id} -> {wh_code} ({sup_email}, {sla_hrs}h)"
    elif state == "partial":
        orders.insert(rng.randint(0, len(orders)), hop1)
        shipments.insert(rng.randint(0, len(shipments)), hop2)
        markers = [f'"{order_no}"', f'"{ship_id}"']
        sg = {"known": {"shipment_id": ship_id, "warehouse_code": wh_code}, "unknown": ["supervisor_email", "cold_chain_sla_hrs"]}
        miss, ans = "缺失仓库负责人记录", None
    else:
        markers = []
        sg = {"known": {}, "unknown": ["shipment_id", "warehouse_code", "supervisor_email", "cold_chain_sla_hrs"]}
        miss, ans = "未找到目标订单与运单", None

    raw_text = json.dumps({**env, "orders": orders, "shipments": shipments, "warehouses": warehouses}, ensure_ascii=False, indent=2)
    return _finalize_record(
        sample_id=f"ood_ecom_{idx:04d}",
        group_id=f"ood:ecom:{order_no}:{ship_id}",
        schema_family="unseen_json_ecommerce",
        modality="json_api",
        gold_state=state,
        query=query,
        raw_text=raw_text,
        gold_spans=None,
        gold_markers=markers,
        missing_reason=miss,
        gold_answer=ans,
        structured_gold=sg,
    )


def _build_unseen_iam_json(
    idx: int,
    state: Relevance,
    target_len: int,
    rng: random.Random,
) -> dict[str, Any]:
    used_p, used_b, used_d = set(), set(), set()
    p_uid = _fresh("usr", 10000, 99999, used_p, rng)
    bind_id = _fresh("rb", 100000, 999999, used_b, rng)
    doc_id = _fresh("pdoc", 1000, 9999, used_d, rng)
    max_min = rng.choice([15, 30, 60])
    cidr = f"10.{rng.randint(20, 90)}.0.0/16"

    hop1 = {"principal_uid": p_uid, "binding_id": bind_id, "risk_flag": "elevated", "department": "infra-sec"}
    hop2 = {"binding_id": bind_id, "policy_doc_id": doc_id, "scope": "prod-cluster-admin", "break_glass": True}
    hop3 = {"policy_doc_id": doc_id, "max_session_min": max_min, "mfa_required": True, "allowed_cidr": cidr}

    env = {"directory": "iam_audit_export", "tenant": "corp-prod", "seq": idx}
    principals: list[dict[str, Any]] = []
    role_bindings: list[dict[str, Any]] = []
    policy_documents: list[dict[str, Any]] = []
    est = estimate_tokens(
        json.dumps({**env, "principals": [hop1], "role_bindings": [hop2], "policy_documents": [hop3]}, indent=2),
        modality="json_api",
    )
    n = 0
    while est < target_len:
        n += 1
        dp = _fresh("usr", 10000, 99999, used_p, rng)
        db = _fresh("rb", 100000, 999999, used_b, rng)
        dd = _fresh("pdoc", 1000, 9999, used_d, rng)
        lk = n % 3 == 0
        f1 = {"principal_uid": dp, "binding_id": db, "risk_flag": "elevated" if lk else "normal", "department": "platform"}
        f2 = {"binding_id": db, "policy_doc_id": dd, "scope": "prod-cluster-admin" if lk else "staging-ro", "break_glass": lk}
        f3 = {"policy_doc_id": dd, "max_session_min": 30 if lk else 480, "mfa_required": True, "allowed_cidr": f"10.{n % 200}.0.0/16"}
        principals.append(f1)
        role_bindings.append(f2)
        policy_documents.append(f3)
        est += estimate_tokens(json.dumps([f1, f2, f3], indent=2), modality="json_api")

    query = (
        f"审计高危主体 `{p_uid}` 的 3 跳授权链：先查 `binding_id`，再定位关联 `policy_doc_id`，"
        f"最后查出策略文档中的 `max_session_min` 与允许网段 `allowed_cidr`。"
    )
    if state == "high":
        principals.insert(rng.randint(0, len(principals)), hop1)
        role_bindings.insert(rng.randint(0, len(role_bindings)), hop2)
        policy_documents.insert(rng.randint(0, len(policy_documents)), hop3)
        markers = [f'"{p_uid}"', f'"{bind_id}"', f'"{doc_id}"']
        sg: dict[str, Any] = {"known": {"binding_id": bind_id, "policy_doc_id": doc_id, "max_session_min": max_min, "allowed_cidr": cidr}, "unknown": []}
        miss, ans = None, f"{p_uid} -> {bind_id} -> {doc_id} ({max_min}m, {cidr})"
    elif state == "partial":
        principals.insert(rng.randint(0, len(principals)), hop1)
        role_bindings.insert(rng.randint(0, len(role_bindings)), hop2)
        markers = [f'"{p_uid}"', f'"{bind_id}"']
        sg = {"known": {"binding_id": bind_id, "policy_doc_id": doc_id}, "unknown": ["max_session_min", "allowed_cidr"]}
        miss, ans = "缺失策略文档约束详情", None
    else:
        markers = []
        sg = {"known": {}, "unknown": ["binding_id", "policy_doc_id", "max_session_min", "allowed_cidr"]}
        miss, ans = "未找到目标主体授权链", None

    raw_text = json.dumps(
        {**env, "principals": principals, "role_bindings": role_bindings, "policy_documents": policy_documents},
        ensure_ascii=False,
        indent=2,
    )
    return _finalize_record(
        sample_id=f"ood_iam_{idx:04d}",
        group_id=f"ood:iam:{p_uid}:{bind_id}",
        schema_family="unseen_json_iam",
        modality="json_api",
        gold_state=state,
        query=query,
        raw_text=raw_text,
        gold_spans=None,
        gold_markers=markers,
        missing_reason=miss,
        gold_answer=ans,
        structured_gold=sg,
    )


_GO_DOMAINS = ["router", "ledger", "quota", "session", "dispatch", "billing", "catalog", "webhook", "shard", "vault"]


def _make_go_func(pkg: str, fname: str, callee_name: str, line_no: int) -> tuple[str, str]:
    path = f"internal/{pkg}/{fname.lower()}.go"
    code = (
        f"=== FILE: {path} ===\n"
        f"package {pkg}\n\n"
        f"func (s *Service) {fname}(ctx context.Context, req *Request) (*Response, error) {{\n"
        f"\tif req == nil || req.TenantID == \"\" {{\n"
        f"\t\treturn nil, ErrInvalidRequest\n"
        f"\t}}\n"
        f"\tmeta, err := s.{callee_name}(ctx, req.TenantID)\n"
        f"\tif err != nil {{\n"
        f"\t\treturn nil, err\n"
        f"\t}}\n"
        f"\treturn &Response{{Digest: meta.Digest, Ok: true}}, nil\n"
        f"}}\n"
    )
    return path, code


def _make_go_callee(pkg: str, fname: str) -> tuple[str, str]:
    path = f"internal/{pkg}/{fname.lower()}_store.go"
    code = (
        f"=== FILE: {path} ===\n"
        f"package {pkg}\n\n"
        f"func (s *Service) {fname}(ctx context.Context, tenant string) (*Meta, error) {{\n"
        f"\tentry := s.cache.Lookup(tenant)\n"
        f"\treturn &Meta{{Digest: entry.Checksum, TTL: entry.ExpireSec}}, nil\n"
        f"}}\n"
    )
    return path, code


def _make_go_panic(pod_idx: int, c_path: str, c_fn: str, d_path: str, d_fn: str, g_id: int) -> str:
    return (
        f"=== FILE: grpc_pod_{pod_idx}.log ===\n"
        "panic: runtime error: invalid memory address or nil pointer dereference\n"
        "[signal SIGSEGV: segmentation violation code=0x1 addr=0x18 pc=0x8f2c10]\n\n"
        f"goroutine {g_id} [running]:\n"
        f"acme/internal.(*Service).{d_fn}(0xc00018a000, {{0x1204a0, 0xc00012}} )\n"
        f"\t{d_path}:6 +0x44\n"
        f"acme/internal.(*Service).{c_fn}(0xc00018a000, {{0x1204a0, 0xc00012}} )\n"
        f"\t{c_path}:7 +0x9a\n"
    )


def _build_unseen_go_grpc(idx: int, state: Relevance, target_len: int, rng: random.Random) -> dict[str, Any]:
    used_fn: set[str] = set()
    pkg = rng.choice(_GO_DOMAINS)
    c_fn = _fresh("Handle", 100, 999, used_fn, rng, sep="")
    d_fn = _fresh("Fetch", 100, 999, used_fn, rng, sep="")
    c_path, c_code = _make_go_func(pkg, c_fn, d_fn, 14)
    d_path, d_code = _make_go_callee(pkg, d_fn)
    g_id = rng.randint(100, 999)
    panic_log = _make_go_panic(idx, c_path, c_fn, d_path, d_fn, g_id)

    query = (
        f"定位 Go gRPC 服务 `goroutine {g_id}` panic 的 3 跳调用链：找出 panic 堆栈、"
        f"入口方法 `{c_fn}` 及其调用的底层方法 `{d_fn}` 的 Go 源码。"
    )
    if state == "high":
        golds = [(c_code, c_fn), (d_code, d_fn), (panic_log, f"goroutine {g_id}")]
        miss, ans = None, f"goroutine {g_id}: {c_fn} -> {d_fn} (nil pointer)"
    elif state == "partial":
        golds = [(c_code, c_fn), (panic_log, f"goroutine {g_id}")]
        miss, ans = "缺失底层Go方法源码", None
    else:
        golds = []
        miss, ans = "未找到目标Go panic链", None

    items: list[tuple[bool, str]] = []
    est = sum(estimate_tokens(t, modality="code_log") for t, _ in golds)
    for d_i in range(rng.randint(2, 3)):
        dp = rng.choice(_GO_DOMAINS)
        df1 = _fresh("Handle", 100, 999, used_fn, rng, sep="")
        df2 = _fresh("Fetch", 100, 999, used_fn, rng, sep="")
        p1, _ = _make_go_func(dp, df1, df2, 14)
        p2, _ = _make_go_callee(dp, df2)
        dp_log = _make_go_panic(idx * 10 + d_i, p1, df1, p2, df2, rng.randint(1000, 9999))
        items.append((False, dp_log))
        est += estimate_tokens(dp_log, modality="code_log")

    n = 0
    while est < target_len and n < 200:
        n += 1
        dp = rng.choice(_GO_DOMAINS)
        df1 = _fresh("Worker", 100, 999, used_fn, rng, sep="")
        df2 = _fresh("Load", 100, 999, used_fn, rng, sep="")
        _, snippet = _make_go_func(dp, df1, df2, 12)
        items.append((False, snippet))
        est += estimate_tokens(snippet, modality="code_log")

    for gt, _ in golds:
        items.insert(rng.randint(0, len(items)), (True, gt))

    raw_text, spans = _join_with_spans([t for _, t in items], sep="\n")
    gold_spans = [sp for (is_g, _), sp in zip(items, spans) if is_g]
    return _finalize_record(
        sample_id=f"ood_go_{idx:04d}",
        group_id=f"ood:go:{c_fn}:{d_fn}",
        schema_family="unseen_code_go_grpc",
        modality="code_log",
        gold_state=state,
        query=query,
        raw_text=raw_text,
        gold_spans=gold_spans,
        gold_markers=None,
        missing_reason=miss,
        gold_answer=ans,
    )


_TS_MODULES = ["checkout", "ledger", "billing", "catalog", "notify", "report", "search", "sync"]


def _make_ts_caller(mod: str, fn_name: str, callee_name: str) -> tuple[str, str]:
    path = f"packages/{mod}/src/{fn_name}.ts"
    code = (
        f"=== FILE: {path} ===\n"
        f"export async function {fn_name}(tenantId: string, payload: Record<string, unknown>) {{\n"
        f"  if (!tenantId) throw new Error('missing tenantId');\n"
        f"  const record = await {callee_name}(tenantId, payload);\n"
        f"  return {{ ok: true, id: record.id }};\n"
        f"}}\n"
    )
    return path, code


def _make_ts_callee(mod: str, fn_name: str) -> tuple[str, str]:
    path = f"packages/{mod}/src/{fn_name}Repo.ts"
    code = (
        f"=== FILE: {path} ===\n"
        f"export async function {fn_name}(tenantId: string, payload: Record<string, unknown>) {{\n"
        f"  const rows = await db.query('SELECT id FROM items WHERE tenant_id = $1 AND key = $2', [tenantId, payload.key]);\n"
        f"  return rows[0];\n"
        f"}}\n"
    )
    return path, code


def _make_ts_stack(worker_idx: int, c_path: str, c_fn: str, d_path: str, d_fn: str, err_id: str) -> str:
    return (
        f"=== FILE: node_worker_{worker_idx}.log ===\n"
        f"QueryFailedError: deadlock detected [err_id={err_id}]\n"
        f"    at {d_fn} ({d_path}:3:18)\n"
        f"    at async {c_fn} ({c_path}:4:18)\n"
        f"    at async WorkerPool.dispatch (packages/runtime/src/pool.ts:88:11)\n"
    )


def _build_unseen_ts_sql(idx: int, state: Relevance, target_len: int, rng: random.Random) -> dict[str, Any]:
    used_fn: set[str] = set()
    mod = rng.choice(_TS_MODULES)
    c_fn = _fresh("syncOrder", 100, 999, used_fn, rng, sep="")
    d_fn = _fresh("loadItem", 100, 999, used_fn, rng, sep="")
    err_id = f"nodeerr-{rng.randint(10000, 99999)}"
    c_path, c_code = _make_ts_caller(mod, c_fn, d_fn)
    d_path, d_code = _make_ts_callee(mod, d_fn)
    ts_log = _make_ts_stack(idx, c_path, c_fn, d_path, d_fn, err_id)

    query = (
        f"排查 Node.js 报错 `[err_id={err_id}]` 的 3 跳调用链：找出 `QueryFailedError` 堆栈、"
        f"调用方函数 `{c_fn}` 以及底层数据库函数 `{d_fn}` 的 TypeScript 源码。"
    )
    if state == "high":
        golds = [(c_code, c_fn), (d_code, d_fn), (ts_log, err_id)]
        miss, ans = None, f"{err_id}: {c_fn} -> {d_fn} (QueryFailedError)"
    elif state == "partial":
        golds = [(c_code, c_fn), (ts_log, err_id)]
        miss, ans = "缺失底层TS查询函数源码", None
    else:
        golds = []
        miss, ans = "未找到目标Node报错链", None

    items: list[tuple[bool, str]] = []
    est = sum(estimate_tokens(t, modality="code_log") for t, _ in golds)
    for d_i in range(rng.randint(2, 3)):
        dm = rng.choice(_TS_MODULES)
        df1 = _fresh("syncOrder", 100, 999, used_fn, rng, sep="")
        df2 = _fresh("loadItem", 100, 999, used_fn, rng, sep="")
        p1, _ = _make_ts_caller(dm, df1, df2)
        p2, _ = _make_ts_callee(dm, df2)
        d_log = _make_ts_stack(idx * 10 + d_i, p1, df1, p2, df2, f"nodeerr-{rng.randint(10000, 99999)}")
        items.append((False, d_log))
        est += estimate_tokens(d_log, modality="code_log")

    n = 0
    while est < target_len and n < 200:
        n += 1
        dm = rng.choice(_TS_MODULES)
        df1 = _fresh("taskRun", 100, 999, used_fn, rng, sep="")
        df2 = _fresh("queryRow", 100, 999, used_fn, rng, sep="")
        _, snippet = _make_ts_caller(dm, df1, df2)
        items.append((False, snippet))
        est += estimate_tokens(snippet, modality="code_log")

    for gt, _ in golds:
        items.insert(rng.randint(0, len(items)), (True, gt))

    raw_text, spans = _join_with_spans([t for _, t in items], sep="\n")
    gold_spans = [sp for (is_g, _), sp in zip(items, spans) if is_g]
    return _finalize_record(
        sample_id=f"ood_ts_{idx:04d}",
        group_id=f"ood:ts:{c_fn}:{d_fn}",
        schema_family="unseen_code_ts_sql",
        modality="code_log",
        gold_state=state,
        query=query,
        raw_text=raw_text,
        gold_spans=gold_spans,
        gold_markers=None,
        missing_reason=miss,
        gold_answer=ans,
    )


def build_unseen_tool_ood(per_modality: int = 18, seed: int = 2026) -> list[dict[str, Any]]:
    """Build strictly balanced unseen-schema JSON & unseen-stack code/log OOD benchmark."""
    if per_modality < 6 or per_modality % 6 != 0:
        raise ValueError("per_modality must be a positive multiple of 6 (2 families x 3 states)")
    rng = random.Random(seed)
    lengths = [2200, 4000, 5600]
    states: list[Relevance] = ["high", "partial", "none"]
    per_family = per_modality // 2

    records: list[dict[str, Any]] = []
    for i in range(per_family):
        st = states[i % 3]
        tl = lengths[(i // 3) % len(lengths)]
        records.append(_build_unseen_ecommerce_json(i + 1, st, tl, rng))
    for i in range(per_family):
        st = states[i % 3]
        tl = lengths[(i // 3) % len(lengths)]
        records.append(_build_unseen_iam_json(i + 1, st, tl, rng))
    for i in range(per_family):
        st = states[i % 3]
        tl = lengths[(i // 3) % len(lengths)]
        records.append(_build_unseen_go_grpc(i + 1, st, tl, rng))
    for i in range(per_family):
        st = states[i % 3]
        tl = lengths[(i // 3) % len(lengths)]
        records.append(_build_unseen_ts_sql(i + 1, st, tl, rng))

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unseen-schema & unseen-stack OOD benchmark.")
    parser.add_argument("--per-modality", type=int, default=18)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks/unseen_tool_ood.jsonl"))
    args = parser.parse_args()

    records = build_unseen_tool_ood(per_modality=args.per_modality, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fam = dict(Counter(r["schema_family"] for r in records))
    st = dict(Counter((r["modality"], r["gold_state"]) for r in records))
    max_tok = max(r["approx_input_tokens"] for r in records)
    min_tok = min(r["approx_input_tokens"] for r in records)
    print(f"Saved {len(records)} OOD records to {args.output} | families={fam} | states={st} | tokens=[{min_tok}, {max_tok}]")


if __name__ == "__main__":
    main()
