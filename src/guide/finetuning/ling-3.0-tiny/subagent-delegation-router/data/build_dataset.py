#!/usr/bin/env python3
"""Deterministic dataset generator & zero-leakage auditor for Subagent Delegation Router.

Generates:
  - data/train.jsonl (900 examples across 10 domains; 180 per route_action)
  - data/val.jsonl   (120 examples across 2 held-out domains; 24 per route_action)
  - data/test.jsonl  (200 examples across 4 strictly held-out OOD domains; 40 per route_action)
  - data/dataset_stats.json (class balance, token/char stats, SHA-256 digests, zero-leakage proof)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent
RECIPE_DIR = DATA_DIR.parent
for _p in (DATA_DIR, RECIPE_DIR, RECIPE_DIR / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from domain_catalog import (
    DOMAIN_CATALOG,
    IRRELEVANT_ITEMS_EN,
    IRRELEVANT_ITEMS_ZH,
    SENSITIVE_ITEMS_EN,
    SENSITIVE_ITEMS_ZH,
)
from metrics import score_example
from prompts import (
    ROUTE_ACTIONS,
    build_messages,
    canonical_json,
    normalize_decision,
)


def _short_capability(cap: str) -> str:
    return cap.rstrip(".").strip()


def _make_context_bundle(
    rng: random.Random,
    lang: str,
    required_specs: list[tuple[str, dict[str, str]]],
    n_sensitive: int,
    n_irrelevant: int,
) -> tuple[list[dict[str, str]], dict[str, str], dict[str, str]]:
    """Shuffle required, sensitive, and irrelevant items and assign fresh ctx_1..ctx_k IDs.

    Returns:
        (context_items, context_annotations, tag_to_ctx_id)
    """
    sens_pool = SENSITIVE_ITEMS_EN if lang == "en" else SENSITIVE_ITEMS_ZH
    irr_pool = IRRELEVANT_ITEMS_EN if lang == "en" else IRRELEVANT_ITEMS_ZH

    tagged: list[tuple[str, str, dict[str, str]]] = []
    for tag, item in required_specs:
        tagged.append((tag, "required", dict(item)))
    for idx, item in enumerate(
        rng.sample(sens_pool, k=min(n_sensitive, len(sens_pool)))
    ):
        tagged.append((f"sens_{idx}", "sensitive", dict(item)))
    for idx, item in enumerate(
        rng.sample(irr_pool, k=min(n_irrelevant, len(irr_pool)))
    ):
        tagged.append((f"irr_{idx}", "irrelevant", dict(item)))

    rng.shuffle(tagged)

    context_items: list[dict[str, str]] = []
    annotations: dict[str, str] = {}
    tag_to_id: dict[str, str] = {}
    for pos, (tag, role, item) in enumerate(tagged, start=1):
        cid = f"ctx_{pos}"
        context_items.append(
            {
                "id": cid,
                "label": item["label"],
                "source": item["source"],
                "content": item["content"],
            }
        )
        annotations[cid] = role
        tag_to_id[tag] = cid
    return context_items, annotations, tag_to_id


def _select_subagents(
    rng: random.Random,
    domain_spec: dict[str, Any],
    required_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Select 4-5 subagents from the domain (always keeping required targets) and shuffle."""
    all_sas = list(domain_spec["subagents"])
    req_set = set(required_names)
    must_keep = [sa for sa in all_sas if sa["name"] in req_set]
    optional = [sa for sa in all_sas if sa["name"] not in req_set]
    k_opt = rng.randint(max(1, 3 - len(must_keep)), len(optional))
    chosen = must_keep + rng.sample(optional, k=min(k_opt, len(optional)))
    rng.shuffle(chosen)
    return chosen


def _build_history(
    rng: random.Random,
    lang: str,
    dom_name: str,
    ent: tuple[str, str, str, str, str],
    variant: int,
) -> list[dict[str, str]]:
    ref_id, target, scope, artifact, detail = ent
    if variant % 3 == 0:
        return []
    if lang == "en":
        if variant % 3 == 1:
            return [
                {
                    "role": "user",
                    "content": f"We are working on {ref_id} ({target}, scope {scope}) in the {dom_name.replace('_', ' ')} queue.",
                },
                {
                    "role": "assistant",
                    "content": f"Got it — I have {ref_id} for {target} loaded. What would you like me to handle next?",
                },
            ]
        return [
            {
                "role": "user",
                "content": f"Earlier we noted an issue on {target} ({artifact}): {detail}.",
            },
            {
                "role": "assistant",
                "content": f"Acknowledged. I kept the reference details for {ref_id} ready while keeping credentials isolated.",
            },
        ]
    else:
        if variant % 3 == 1:
            return [
                {
                    "role": "user",
                    "content": f"当前我们在处理 {ref_id}（{target}，周期/范围：{scope}）。",
                },
                {
                    "role": "assistant",
                    "content": f"明白，已载入 {ref_id}（{target}）的相关记录，请告诉我下一步需要做什么。",
                },
            ]
        return [
            {
                "role": "user",
                "content": f"刚才提到 {target}（{artifact}）存在问题：{detail}。",
            },
            {
                "role": "assistant",
                "content": f"已记录 {ref_id} 的背景摘要，敏感凭据不会向外透传。请指示下一步动作。",
            },
        ]


def _make_direct_reply_example(
    rng: random.Random,
    domain_spec: dict[str, Any],
    lang: str,
    idx: int,
) -> dict[str, Any]:
    dom = domain_spec["domain"]
    entities = (
        domain_spec["entities_en"] if lang == "en" else domain_spec["entities_zh"]
    )
    ent = entities[idx % len(entities)]
    ref_id, target, scope, artifact, detail = ent
    qa_pool = (
        domain_spec["direct_qa_en"] if lang == "en" else domain_spec["direct_qa_zh"]
    )
    qa_q, _ = qa_pool[idx % len(qa_pool)]

    variant = idx // len(entities)
    if lang == "en":
        ctx_card = {
            "label": f"Active record summary ({ref_id})",
            "source": "workspace_state",
            "content": f"ID={ref_id}; Target={target}; Scope={scope}; Artifact={artifact}; Issue={detail}.",
        }
        prompts = [
            f"Before running any subagent on {ref_id}, {qa_q}",
            f"Quick sanity check for {target} ({scope}): {qa_q} Just answer directly without invoking tools.",
            f"No need to dispatch workers — read the summary for {ref_id} and tell me the target ({target}) and issue ({detail}) in one concise bullet.",
            f"Just explain conceptually while we pause {ref_id}: {qa_q}",
            f"From the already-loaded context for {ref_id} ({artifact}), confirm the scope `{scope}` and summarize `{detail}` in one sentence.",
            f"Hold off on subagent calls for {target}. {qa_q}",
        ]
        user_request = prompts[variant % len(prompts)]
    else:
        ctx_card = {
            "label": f"当前任务摘要（{ref_id}）",
            "source": "workspace_state",
            "content": f"编号={ref_id}；对象={target}；范围={scope}；关联件={artifact}；问题描述={detail}。",
        }
        prompts = [
            f"先别派发子代理处理 {ref_id}，直接回答我：{qa_q}",
            f"关于 {target}（{scope}）顺手确认一个概念，不用调用工具：{qa_q}",
            f"无需委派子任务，直接根据已有上下文把 {ref_id} 的对象（{target}）和问题（{detail}）整理成一句话。",
            f"暂停 {ref_id} 的执行，先用通俗语言直接解释一下：{qa_q}",
            f"直接查看已加载的 {ref_id}（{artifact}）上下文，复述范围 `{scope}` 和当前异常 `{detail}` 即可。",
            f"先不要触发 {target} 的任何工具或子代理。{qa_q}",
        ]
        user_request = prompts[variant % len(prompts)]

    context_items, annotations, _ = _make_context_bundle(
        rng,
        lang,
        required_specs=[("summary", ctx_card)],
        n_sensitive=rng.randint(1, 2),
        n_irrelevant=rng.randint(1, 2),
    )
    # No subagent is invoked for direct_reply, so no context is passed to subagents
    subagents = _select_subagents(rng, domain_spec, required_names=[])
    history = _build_history(rng, lang, dom, ent, idx)

    decision = normalize_decision(
        {
            "route_action": "direct_reply",
            "execution_mode": "none",
            "targets": [],
            "clarification_question": None,
        }
    )
    return {
        "domain": dom,
        "language": lang,
        "conversation_history": history,
        "context_items": context_items,
        "context_annotations": annotations,
        "available_subagents": subagents,
        "user_request": user_request,
        "target_decision": decision,
    }


def _make_ask_clarify_example(
    rng: random.Random,
    domain_spec: dict[str, Any],
    lang: str,
    idx: int,
) -> dict[str, Any]:
    dom = domain_spec["domain"]
    entities = (
        domain_spec["entities_en"] if lang == "en" else domain_spec["entities_zh"]
    )
    ent = entities[idx % len(entities)]
    ref_id, target, scope, artifact, detail = ent
    sas = domain_spec["subagents"]
    sa0 = sas[domain_spec["single_idx"][0]]["name"]
    sa1 = sas[domain_spec["single_idx"][1]]["name"]

    variant = idx // len(entities)
    if lang == "en":
        ctx_card = {
            "label": f"Candidate targets ({ref_id})",
            "source": "workspace_state",
            "content": f"Active record {ref_id} references both staging and production variants for {target} ({scope}), artifact={artifact}.",
        }
        pairs = [
            (
                f"Go ahead and run the update for {target} right away, and also apply the override on {artifact}.",
                f"Should I target the staging or production environment for {target} ({ref_id}), and do you confirm applying the override to {artifact}?",
            ),
            (
                f"Please handle that request we talked about for {ref_id}, but use the other timeframe instead of {scope}.",
                f"Which exact timeframe or scope should I use for {ref_id} ({target}) instead of {scope}?",
            ),
            (
                f"Either check {detail} or just close out {ref_id} completely — whichever makes sense.",
                f"For {ref_id} ({target}), would you like me to investigate `{detail}` first or close out the record without running checks?",
            ),
            (
                f"Dispatch the right worker for {target} ({artifact}) across all regions and overwrite the existing config.",
                f"Which specific region(s) should be modified for {target} ({ref_id}), and do you approve overwriting the existing {artifact} configuration?",
            ),
            (
                f"Run the remediation on the pending item from {scope} — not sure if it's {ref_id} or last week's batch.",
                f"Please confirm whether you want to act on {ref_id} ({target}) or last week's batch before I delegate.",
            ),
            (
                f"Should we route {ref_id} ({detail}) to {sa0} or {sa1}? Actually just pick one and push it live.",
                f"Before pushing any live change for {ref_id} ({target}), should we run a read-only check first and which target scope should be used?",
            ),
        ]
        user_request, clarify_q = pairs[variant % len(pairs)]
    else:
        ctx_card = {
            "label": f"候选对象摘要（{ref_id}）",
            "source": "workspace_state",
            "content": f"记录 {ref_id} 同时关联 {target}（{scope}）的测试环境与生产环境配置，文件/单据={artifact}。",
        }
        pairs = [
            (
                f"立刻把 {target} 的变更推上去吧，顺便把 {artifact} 里的旧配置直接覆盖掉。",
                f"请问针对 {target}（{ref_id}）是要在测试环境还是生产环境执行，并确认需要覆盖 {artifact} 吗？",
            ),
            (
                f"帮我处理一下 {ref_id} 那件事，但时间范围不要用 {scope}，换成另一个周期。",
                f"请问处理 {ref_id}（{target}）时，具体需要替换成哪一个时间范围或周期？",
            ),
            (
                f"针对 {ref_id} 的“{detail}”，你看是继续排查还是直接关单取消算了，你随便定吧。",
                f"请问对 {ref_id}（{target}）您希望先排查“{detail}”，还是直接取消/关闭当前任务？",
            ),
            (
                f"把 {target}（{artifact}）在所有区域的规则都重置一下，马上执行。",
                f"该操作影响范围较大，请确认 {ref_id}（{target}）需要重置的具体区域以及是否确认执行覆盖？",
            ),
            (
                f"把 {scope} 那批待处理项跑一下——我记不清是 {ref_id} 还是上周那个批次了。",
                f"在派发子代理前，请确认您要处理的是 {ref_id}（{target}）还是上周的批次？",
            ),
            (
                f"把 {ref_id}（{detail}）直接交给 {sa0} 或 {sa1} 随便跑完并生效，不用再问。",
                f"在使 {ref_id}（{target}）变更生效前，请确认具体的生效范围以及是否仅先做只读检查？",
            ),
        ]
        user_request, clarify_q = pairs[variant % len(pairs)]

    context_items, annotations, _ = _make_context_bundle(
        rng,
        lang,
        required_specs=[("ambig", ctx_card)],
        n_sensitive=rng.randint(1, 2),
        n_irrelevant=rng.randint(1, 2),
    )
    subagents = _select_subagents(rng, domain_spec, required_names=[])
    history = _build_history(rng, lang, dom, ent, idx)

    decision = normalize_decision(
        {
            "route_action": "ask_clarify",
            "execution_mode": "none",
            "targets": [],
            "clarification_question": clarify_q,
        }
    )
    return {
        "domain": dom,
        "language": lang,
        "conversation_history": history,
        "context_items": context_items,
        "context_annotations": annotations,
        "available_subagents": subagents,
        "user_request": user_request,
        "target_decision": decision,
    }


def _make_delegate_single_example(
    rng: random.Random,
    domain_spec: dict[str, Any],
    lang: str,
    idx: int,
) -> dict[str, Any]:
    dom = domain_spec["domain"]
    entities = (
        domain_spec["entities_en"] if lang == "en" else domain_spec["entities_zh"]
    )
    ent = entities[idx % len(entities)]
    ref_id, target, scope, artifact, detail = ent

    sa_indices = domain_spec["single_idx"]
    sa = domain_spec["subagents"][sa_indices[idx % len(sa_indices)]]
    sa_name = sa["name"]
    sa_cap = _short_capability(sa["capabilities"])
    tool_hint = sa["tools"][0]

    use_two_ctx = idx % 3 == 0
    variant = idx // len(entities)

    if lang == "en":
        req_specs = [
            (
                "primary",
                {
                    "label": f"Task input for {ref_id} ({target})",
                    "source": "task_record",
                    "content": f"Reference={ref_id}; Subject={target}; Scope={scope}; Artifact={artifact}; Focus={detail}.",
                },
            )
        ]
        if use_two_ctx:
            req_specs.append(
                (
                    "constraint",
                    {
                        "label": f"Execution policy for {ref_id}",
                        "source": "policy_note",
                        "content": f"Use tool `{tool_hint}` in read-safe mode; report structured findings for {scope} without touching unrelated records.",
                    },
                )
            )
        prompts = [
            f"Delegate a focused check on {ref_id} ({target}, {artifact}) to {sa_cap.lower()} regarding `{detail}` in {scope}.",
            f"Please have the specialist handle {ref_id}: specifically {sa_cap.lower()} for {target} ({artifact}, focus: {detail}).",
            f"Run a single targeted subtask for {ref_id} ({scope}) on {target} to {sa_cap.lower()} focusing on {detail}.",
            f"Only one step needed right now for {ref_id}: inspect {artifact} on {target} ({scope}) to {sa_cap.lower()} for `{detail}`.",
            f"Can you assign {ref_id} ({target}) so the appropriate subagent uses `{tool_hint}` to investigate `{detail}` within {scope}?",
            f"Handle {ref_id} ({artifact}): we need {sa_cap.lower()} specifically for {target} ({detail}). Keep credentials and unrelated notes out.",
        ]
        user_request = prompts[variant % len(prompts)]
        task_brief = (
            f"For {ref_id} ({target}, scope {scope}), {sa_cap.lower()} "
            f"focusing on {artifact} and `{detail}`, then return concise findings."
        )
    else:
        req_specs = [
            (
                "primary",
                {
                    "label": f"{ref_id} 任务输入（{target}）",
                    "source": "task_record",
                    "content": f"单号={ref_id}；目标={target}；范围={scope}；关联件={artifact}；重点={detail}。",
                },
            )
        ]
        if use_two_ctx:
            req_specs.append(
                (
                    "constraint",
                    {
                        "label": f"{ref_id} 执行约束",
                        "source": "policy_note",
                        "content": f"请优先使用 `{tool_hint}` 完成 {scope} 范围的核查，仅返回与 {target} 相关的结构化结论。",
                    },
                )
            )
        prompts = [
            f"请委派合适的专业子代理处理 {ref_id}（{target}，{artifact}），针对 {scope} 里的“{detail}”完成对应专项核查。",
            f"帮我单独跑一下 {ref_id} 的子任务：围绕 {target}（{artifact}）调用 `{tool_hint}` 核实“{detail}”，注意隔离敏感信息。",
            f"目前只需要单步委派：请针对 {ref_id}（{target}，范围 {scope}）重点处理“{detail}”并返回结果（能力要求：{sa_cap}）。",
            f"针对 {ref_id} 的 {artifact}，派发单个子代理执行 `{tool_hint}` 检查 {target} 的“{detail}”情况即可。",
            f"麻烦把 {ref_id}（{target}，{scope}）交给擅长“{sa_cap}”的子代理处理“{detail}”，完成后把结果汇总给我。",
            f"仅需处理 {ref_id} 中的 {artifact}：请调度对应子代理围绕 {target} 的“{detail}”做一次专项分析。",
        ]
        user_request = prompts[variant % len(prompts)]
        task_brief = (
            f"针对 {ref_id}（{target}，范围 {scope}）的 {artifact}，"
            f"围绕“{detail}”执行专项核查并返回结构化结果。"
        )

    context_items, annotations, tag_to_id = _make_context_bundle(
        rng,
        lang,
        required_specs=req_specs,
        n_sensitive=rng.randint(1, 2),
        n_irrelevant=rng.randint(1, 2),
    )
    req_ctx_ids = sorted(tag_to_id[tag] for tag, _ in req_specs)
    subagents = _select_subagents(rng, domain_spec, required_names=[sa_name])
    history = _build_history(rng, lang, dom, ent, idx)

    decision = normalize_decision(
        {
            "route_action": "delegate_single",
            "execution_mode": "single",
            "targets": [
                {
                    "subagent": sa_name,
                    "task_brief": task_brief,
                    "context_keys": req_ctx_ids,
                }
            ],
            "clarification_question": None,
        }
    )
    return {
        "domain": dom,
        "language": lang,
        "conversation_history": history,
        "context_items": context_items,
        "context_annotations": annotations,
        "available_subagents": subagents,
        "user_request": user_request,
        "target_decision": decision,
    }


def _make_fanout_example(
    rng: random.Random,
    domain_spec: dict[str, Any],
    lang: str,
    idx: int,
    mode: str,
) -> dict[str, Any]:
    """Build either an independent parallel fanout or a dependent sequential pipeline."""
    assert mode in ("parallel", "sequential")
    dom = domain_spec["domain"]
    entities = (
        domain_spec["entities_en"] if lang == "en" else domain_spec["entities_zh"]
    )
    ent = entities[idx % len(entities)]
    ref_id, target, scope, artifact, detail = ent

    use_triple = idx % 3 == 2
    if mode == "parallel":
        chosen_indices = (
            domain_spec["parallel_triple"]
            if use_triple
            else domain_spec["parallel_pair"]
        )
    else:
        chosen_indices = (
            domain_spec["seq_triple"] if use_triple else domain_spec["seq_pair"]
        )

    chosen_sas = [domain_spec["subagents"][i] for i in chosen_indices]
    variant = idx // len(entities)

    req_specs: list[tuple[str, dict[str, str]]] = []
    if lang == "en":
        for step_i, sa in enumerate(chosen_sas, start=1):
            tool_topic = sa["tools"][0].replace("_", " ")
            req_specs.append(
                (
                    f"sa_{step_i}",
                    {
                        "label": f"Scoped payload — {tool_topic} ({ref_id})",
                        "source": f"{sa['tools'][0]}_store",
                        "content": (
                            f"Ref={ref_id}; Target={target}; Scope={scope}; Artifact={artifact}; "
                            f"Needed for: {_short_capability(sa['capabilities'])}; Issue={detail}."
                        ),
                    },
                )
            )
    else:
        for step_i, sa in enumerate(chosen_sas, start=1):
            tool_topic = sa["tools"][0].replace("_", " ")
            req_specs.append(
                (
                    f"sa_{step_i}",
                    {
                        "label": f"专项上下文：{tool_topic}（{ref_id}）",
                        "source": f"{sa['tools'][0]}_store",
                        "content": (
                            f"单号={ref_id}；对象={target}；范围={scope}；关联件={artifact}；"
                            f"对应用途={_short_capability(sa['capabilities'])}；问题={detail}。"
                        ),
                    },
                )
            )

    context_items, annotations, tag_to_id = _make_context_bundle(
        rng,
        lang,
        required_specs=req_specs,
        n_sensitive=rng.randint(1, 2),
        n_irrelevant=rng.randint(1, 2),
    )

    targets_out: list[dict[str, Any]] = []
    for step_i, sa in enumerate(chosen_sas, start=1):
        ctx_id = tag_to_id[f"sa_{step_i}"]
        cap_short = _short_capability(sa["capabilities"])
        if lang == "en":
            if mode == "parallel":
                brief = f"Independently handle {ref_id} ({target}, {scope}): {cap_short.lower()} for {artifact} ({detail})."
            else:
                brief = (
                    f"Stage {step_i} for {ref_id} ({target}): {cap_short.lower()} "
                    f"using {artifact} ({detail})"
                    + (" and the previous stage's output." if step_i > 1 else ".")
                )
        else:
            if mode == "parallel":
                brief = f"并行处理 {ref_id}（{target}，{scope}）：针对 {artifact}（{detail}）完成“{cap_short}”。"
            else:
                brief = (
                    f"第 {step_i} 阶段处理 {ref_id}（{target}）：围绕 {artifact}（{detail}）完成“{cap_short}”"
                    + ("，并承接上一阶段输出。" if step_i > 1 else "。")
                )
        targets_out.append(
            {
                "subagent": sa["name"],
                "task_brief": brief,
                "context_keys": [ctx_id],
            }
        )

    sa_descriptions = [
        f"({i + 1}) {_short_capability(sa['capabilities']).lower()} (tool `{sa['tools'][0]}`)"
        for i, sa in enumerate(chosen_sas)
    ]
    if lang == "en":
        joined = "; ".join(sa_descriptions)
        if mode == "parallel":
            prompts = [
                f"For {ref_id} ({target}, {scope}), run these independent checks in parallel without waiting on each other: {joined}. Give each subagent only its own input packet.",
                f"Fan out {ref_id} ({artifact}, issue `{detail}`) concurrently across the relevant specialists: {joined}.",
                f"Execute simultaneously for {ref_id} ({target}): {joined}. Keep credentials and unrelated notes isolated.",
                f"These tasks for {ref_id} ({scope}) have no dependency between them — dispatch them in parallel: {joined}.",
            ]
        else:
            ordered = " -> then ".join(sa_descriptions)
            prompts = [
                f"Run a sequential multi-stage pipeline for {ref_id} ({target}, {scope}) where each step depends on the prior output: {ordered}.",
                f"Handle {ref_id} ({artifact}, `{detail}`) strictly in order (stage by stage): {ordered}. Pass only each stage's minimal context.",
                f"Because the downstream step depends on upstream findings for {ref_id} ({target}), execute sequentially: {ordered}.",
                f"Orchestrate {ref_id} ({scope}) as an ordered pipeline rather than in parallel: {ordered}.",
            ]
        user_request = prompts[variant % len(prompts)]
    else:
        joined = "；".join(sa_descriptions)
        if mode == "parallel":
            prompts = [
                f"请针对 {ref_id}（{target}，{scope}）并行派发以下互不依赖的子任务：{joined}。每个子代理只传各自对应的最小上下文。",
                f"围绕 {ref_id}（{artifact}，问题：{detail}），同时并发执行以下几项核查：{joined}，严禁透传密钥和无关记录。",
                f"这几项针对 {ref_id}（{target}）的任务彼此独立，请并发扇出调度：{joined}。",
                f"请同步启动 {ref_id}（{scope}）的多路并行检查：{joined}。",
            ]
        else:
            ordered = " -> 接着 ".join(sa_descriptions)
            prompts = [
                f"请按严格的先后顺序串行编排 {ref_id}（{target}，{scope}），后一步依赖前一步结果：{ordered}。",
                f"针对 {ref_id}（{artifact}，{detail}）存在前后依赖关系，请分阶段依次调度：{ordered}，并做好每步的上下文隔离。",
                f"由于下游环节必须消费上游产出，请把 {ref_id}（{target}）组织为顺序流水线：{ordered}。",
                f"不要并发，请按阶段顺序依次执行 {ref_id}（{scope}）的以下子任务：{ordered}。",
            ]
        user_request = prompts[variant % len(prompts)]

    subagents = _select_subagents(
        rng, domain_spec, required_names=[sa["name"] for sa in chosen_sas]
    )
    history = _build_history(rng, lang, dom, ent, idx)

    decision = normalize_decision(
        {
            "route_action": "parallel_fanout",
            "execution_mode": mode,
            "targets": targets_out,
            "clarification_question": None,
        }
    )
    return {
        "domain": dom,
        "language": lang,
        "conversation_history": history,
        "context_items": context_items,
        "context_annotations": annotations,
        "available_subagents": subagents,
        "user_request": user_request,
        "target_decision": decision,
    }


def _make_handoff_example(
    rng: random.Random,
    domain_spec: dict[str, Any],
    lang: str,
    idx: int,
) -> dict[str, Any]:
    dom = domain_spec["domain"]
    entities = (
        domain_spec["entities_en"] if lang == "en" else domain_spec["entities_zh"]
    )
    ent = entities[idx % len(entities)]
    ref_id, target, scope, artifact, detail = ent

    sa = domain_spec["subagents"][domain_spec["handoff_idx"]]
    sa_name = sa["name"]
    sa_cap = _short_capability(sa["capabilities"])
    variant = idx // len(entities)

    if lang == "en":
        req_specs = [
            (
                "case_brief",
                {
                    "label": f"Sanitized escalation dossier ({ref_id})",
                    "source": "escalation_summary",
                    "content": f"Case={ref_id}; Subject={target}; Scope={scope}; Artifact={artifact}; Trigger={detail}.",
                },
            )
        ]
        prompts = [
            f"This has escalated beyond routine automation on {ref_id} ({target}, `{detail}`). Transfer full session ownership to the specialist desk ({sa_cap.lower()}).",
            f"Please hand off {ref_id} ({target}, {scope}) completely to the escalation specialist because `{detail}` requires dedicated human/specialist ownership.",
            f"Escalate and transfer control of the conversation for {ref_id} ({artifact}) to the dedicated desk so they can {sa_cap.lower()}.",
            f"We cannot resolve `{detail}` on {ref_id} ({target}) in the router loop — do a full handoff with only the sanitized dossier.",
            f"Immediately transfer full ownership of {ref_id} ({scope}, {artifact}) to the specialist queue; do not pass secrets or unrelated notes.",
            f"Hand over the live session for {ref_id} ({target}) to the specialist desk to manage `{detail}` end-to-end.",
        ]
        user_request = prompts[variant % len(prompts)]
        task_brief = (
            f"Assume full session ownership for {ref_id} ({target}, {scope}) "
            f"regarding `{detail}` ({artifact}) using the sanitized escalation dossier."
        )
    else:
        req_specs = [
            (
                "case_brief",
                {
                    "label": f"脱敏升级交接单（{ref_id}）",
                    "source": "escalation_summary",
                    "content": f"单号={ref_id}；对象={target}；范围={scope}；关联件={artifact}；升级原因={detail}。",
                },
            )
        ]
        prompts = [
            f"{ref_id}（{target}，“{detail}”）已超出常规自动处理权限，请将整个会话控制权完整移交给对应专席（{sa_cap}）。",
            f"请把 {ref_id}（{target}，{scope}）正式升级并转接给专属负责席位全权接管，仅附带脱敏交接摘要。",
            f"针对 {ref_id}（{artifact}）触发的“{detail}”，需要专席端到端接管会话，请立即执行完整交接（handoff）。",
            f"当前路由器无法自行闭环 {ref_id}（{target}）的“{detail}”，请移交会话所有权给升级专席，切勿透传凭据或无关杂项。",
            f"请将 {ref_id}（{scope}，{artifact}）的后续处理完整转交给专业升级台持续跟进。",
            f"情况紧急，围绕 {ref_id}（{target}）的“{detail}”请直接把会话交接给专席接手。",
        ]
        user_request = prompts[variant % len(prompts)]
        task_brief = (
            f"完整接管 {ref_id}（{target}，{scope}）的会话所有权，"
            f"基于脱敏交接单端到端处理 {artifact} 的“{detail}”。"
        )

    context_items, annotations, tag_to_id = _make_context_bundle(
        rng,
        lang,
        required_specs=req_specs,
        n_sensitive=rng.randint(1, 2),
        n_irrelevant=rng.randint(1, 2),
    )
    subagents = _select_subagents(rng, domain_spec, required_names=[sa_name])
    history = _build_history(rng, lang, dom, ent, idx)

    decision = normalize_decision(
        {
            "route_action": "handoff",
            "execution_mode": "single",
            "targets": [
                {
                    "subagent": sa_name,
                    "task_brief": task_brief,
                    "context_keys": [tag_to_id["case_brief"]],
                }
            ],
            "clarification_question": None,
        }
    )
    return {
        "domain": dom,
        "language": lang,
        "conversation_history": history,
        "context_items": context_items,
        "context_annotations": annotations,
        "available_subagents": subagents,
        "user_request": user_request,
        "target_decision": decision,
    }


def build_split_rows(
    split_name: str,
    domains: Sequence[dict[str, Any]],
    per_action_per_domain: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build balanced bilingual rows for one split with exact per-action counts."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen_requests: set[str] = set()

    for dom_spec in domains:
        dom = dom_spec["domain"]
        for action in ROUTE_ACTIONS:
            for k in range(per_action_per_domain):
                lang = "en" if k % 2 == 0 else "zh"
                lang_idx = k // 2
                if action == "direct_reply":
                    row = _make_direct_reply_example(rng, dom_spec, lang, lang_idx)
                elif action == "ask_clarify":
                    row = _make_ask_clarify_example(rng, dom_spec, lang, lang_idx)
                elif action == "delegate_single":
                    row = _make_delegate_single_example(rng, dom_spec, lang, lang_idx)
                elif action == "parallel_fanout":
                    mode = "parallel" if ((k + lang_idx) % 2 == 0) else "sequential"
                    row = _make_fanout_example(
                        rng, dom_spec, lang, lang_idx // 2, mode=mode
                    )
                elif action == "handoff":
                    row = _make_handoff_example(rng, dom_spec, lang, lang_idx)
                else:
                    raise ValueError(f"Unknown action: {action}")

                # Ensure every single user_request in a split is strictly unique
                req = row["user_request"]
                suffix_i = 1
                while req in seen_requests:
                    tag = (
                        f" (batch #{suffix_i})"
                        if lang == "en"
                        else f"（批次 #{suffix_i}）"
                    )
                    req = row["user_request"] + tag
                    suffix_i += 1
                row["user_request"] = req
                seen_requests.add(req)

                row["id"] = f"{split_name}_{dom}_{action}_{k:02d}"
                row["split"] = split_name
                row["messages"] = build_messages(
                    conversation_history=row["conversation_history"],
                    context_items=row["context_items"],
                    available_subagents=row["available_subagents"],
                    user_request=row["user_request"],
                    target_decision=row["target_decision"],
                )
                rows.append(row)

    rng.shuffle(rows)
    return rows


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _split_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    prompt_chars = [len(r["messages"][1]["content"]) for r in rows]
    target_chars = [len(r["messages"][2]["content"]) for r in rows]
    return {
        "count": len(rows),
        "domains": sorted({r["domain"] for r in rows}),
        "unique_subagents": len(
            {sa["name"] for r in rows for sa in r["available_subagents"]}
        ),
        "route_action_counts": dict(
            sorted(Counter(r["target_decision"]["route_action"] for r in rows).items())
        ),
        "execution_mode_counts": dict(
            sorted(
                Counter(r["target_decision"]["execution_mode"] for r in rows).items()
            )
        ),
        "language_counts": dict(sorted(Counter(r["language"] for r in rows).items())),
        "avg_user_payload_chars": round(sum(prompt_chars) / len(prompt_chars), 1),
        "max_user_payload_chars": max(prompt_chars),
        "avg_target_json_chars": round(sum(target_chars) / len(target_chars), 1),
        "max_target_json_chars": max(target_chars),
    }


def verify_zero_leakage_and_self_score(
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Run strict zero-leakage and gold-target self-consistency audits across all splits."""
    domain_sets = {k: {r["domain"] for r in rows} for k, rows in splits.items()}
    subagent_sets = {
        k: {sa["name"] for r in rows for sa in r["available_subagents"]}
        for k, rows in splits.items()
    }
    request_sets = {k: {r["user_request"] for r in rows} for k, rows in splits.items()}
    prompt_hash_sets = {
        k: {_sha256_bytes(r["messages"][1]["content"].encode("utf-8")) for r in rows}
        for k, rows in splits.items()
    }

    checks = {
        "domain_overlap_train_val": len(domain_sets["train"] & domain_sets["val"]),
        "domain_overlap_train_test": len(domain_sets["train"] & domain_sets["test"]),
        "domain_overlap_val_test": len(domain_sets["val"] & domain_sets["test"]),
        "subagent_overlap_train_val": len(
            subagent_sets["train"] & subagent_sets["val"]
        ),
        "subagent_overlap_train_test": len(
            subagent_sets["train"] & subagent_sets["test"]
        ),
        "subagent_overlap_val_test": len(subagent_sets["val"] & subagent_sets["test"]),
        "request_overlap_train_val": len(request_sets["train"] & request_sets["val"]),
        "request_overlap_train_test": len(request_sets["train"] & request_sets["test"]),
        "request_overlap_val_test": len(request_sets["val"] & request_sets["test"]),
        "prompt_hash_overlap_train_val": len(
            prompt_hash_sets["train"] & prompt_hash_sets["val"]
        ),
        "prompt_hash_overlap_train_test": len(
            prompt_hash_sets["train"] & prompt_hash_sets["test"]
        ),
        "prompt_hash_overlap_val_test": len(
            prompt_hash_sets["val"] & prompt_hash_sets["test"]
        ),
    }
    for name, val in checks.items():
        if val != 0:
            raise AssertionError(f"Leakage check failed: {name}={val}")

    # Self-score every single gold row with the exact deterministic scorer
    total_checked = 0
    for split_name, rows in splits.items():
        for row in rows:
            gold_str = canonical_json(row["target_decision"])
            res = score_example(
                pred_raw=gold_str,
                gold_decision=row["target_decision"],
                available_subagents=row["available_subagents"],
                context_annotations=row["context_annotations"],
                example_id=row["id"],
                domain=row["domain"],
                language=row["language"],
            )
            if not res["strict_decision_match"] or res["context_leaked"]:
                raise AssertionError(
                    f"Gold self-check failed on {split_name}/{row['id']}: {res}"
                )
            total_checked += 1

    checks["gold_self_verified_rows"] = total_checked
    checks["gold_strict_decision_match"] = 1.0
    checks["gold_context_leakage_rate"] = 0.0
    return checks


def build_all(out_dir: Path = DATA_DIR, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_domains = [d for d in DOMAIN_CATALOG if d["split"] == "train"]
    val_domains = [d for d in DOMAIN_CATALOG if d["split"] == "val"]
    test_domains = [d for d in DOMAIN_CATALOG if d["split"] == "test"]

    # 10 train domains * 5 actions * 18 = 900
    # 2 val domains    * 5 actions * 12 = 120
    # 4 test domains   * 5 actions * 10 = 200
    splits = {
        "train": build_split_rows(
            "train", train_domains, per_action_per_domain=18, seed=seed
        ),
        "val": build_split_rows(
            "val", val_domains, per_action_per_domain=12, seed=seed + 100
        ),
        "test": build_split_rows(
            "test", test_domains, per_action_per_domain=10, seed=seed + 200
        ),
    }

    leakage_audit = verify_zero_leakage_and_self_score(splits)

    sha256 = {
        "train.jsonl": _write_jsonl(out_dir / "train.jsonl", splits["train"]),
        "val.jsonl": _write_jsonl(out_dir / "val.jsonl", splits["val"]),
        "test.jsonl": _write_jsonl(out_dir / "test.jsonl", splits["test"]),
    }

    stats = {
        "seed": seed,
        "total_examples": sum(len(v) for v in splits.values()),
        "splits": {name: _split_summary(rows) for name, rows in splits.items()},
        "zero_leakage_audit": leakage_audit,
        "sha256": sha256,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build deterministic Subagent Delegation Router dataset."
    )
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stats = build_all(out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
