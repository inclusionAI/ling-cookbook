"""Validation, prompting, and a reversible example memory store."""
from copy import deepcopy
from datetime import date, datetime
import json

STATUSES = {"propose", "noop", "defer"}
KINDS = {"add", "update", "delete"}
REASONS = {
    "add": {"new_fact", "temporary_exception"},
    "update": {"correction", "state_change"},
    "delete": {"forget_request"},
}
FACT_KEYS = {"slot", "value", "scope", "valid_from", "valid_until"}
SYSTEM = """你维护个人助手的外部记忆。仅根据给定消息提出变更。用户自己的明确事实或稳定习惯可以保存；重复信息、假设、第三方事实和助手猜测不写入。证据不足、指代不清时暂缓。事实更正和实际状态变化都更新目标条目，但分别标注 correction 和 state_change。本次明确的临时例外应新增 interval 记录，保留 durable 记录。区间日期为 YYYY-MM-DD，起始含当日、结束不含当日，使用给定的消息日期与时区；每周从周一开始。明确要求遗忘时引用用户消息并删除匹配的旧记忆。
只输出一个 JSON 对象，无 Markdown。顶层仅有 status 和 operations。status 是 propose、noop 或 defer；后两者的 operations 为空。每项变更包含 kind、reason、target_id、evidence_ids、memory。kind 为 add、update 或 delete。reason 对应 new_fact、temporary_exception、correction、state_change 或 forget_request。普通 add 的 target_id 为 null；临时例外用 target_id 关联被保留的长期记忆 ID（没有时为 null），不覆盖该记忆。update/delete 使用已有 ID。evidence_ids 引用明确支持变更的用户消息 ID。delete 的 memory 为 null；其余 memory 含 slot、value、scope、valid_from、valid_until。slot 使用输入的主题名称；value 用简洁的标准值。scope 为 durable 或 interval，durable 的日期为 null。
例：新增长期记忆时输出 {"status":"propose","operations":[{"kind":"add","reason":"new_fact","target_id":null,"evidence_ids":["u01"],"memory":{"slot":"常用编辑器","value":"Vim","scope":"durable","valid_from":null,"valid_until":null}}]}。"""

def stable_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

def request_text(payload):
    return stable_json(payload)

def message_pair(payload):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": request_text(payload)}]

def _exact_keys(obj, keys, label):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"{label} keys must be {sorted(keys)}")

def _checked_fact(fact, slot):
    _exact_keys(fact, FACT_KEYS, "memory")
    if fact["slot"] != slot:
        raise ValueError("memory slot must match the input topic")
    value = fact["value"]
    if not isinstance(value, str) or not value.strip() or len(value) > 96:
        raise ValueError("memory value must be a short nonempty string")
    if fact["scope"] == "durable":
        if fact["valid_from"] is not None or fact["valid_until"] is not None:
            raise ValueError("durable facts do not have expiry dates")
    elif fact["scope"] == "interval":
        start, end = fact["valid_from"], fact["valid_until"]
        if not isinstance(start, str) or not isinstance(end, str):
            raise ValueError("interval dates are required")
        parsed_start, parsed_end = date.fromisoformat(start), date.fromisoformat(end)
        if parsed_start.isoformat() != start or parsed_end.isoformat() != end or parsed_start >= parsed_end:
            raise ValueError("invalid half-open date interval")
    else:
        raise ValueError("unknown memory scope")

def validate_input(payload):
    _exact_keys(payload, {"topic", "timezone", "messages", "memories"}, "input")
    if not isinstance(payload["topic"], str) or not payload["topic"].strip():
        raise ValueError("topic must be nonempty")
    if payload["timezone"] != "Asia/Shanghai":
        raise ValueError("this recipe expects Asia/Shanghai")
    if not isinstance(payload["messages"], list) or not payload["messages"]:
        raise ValueError("at least one message is required")
    if not isinstance(payload["memories"], list):
        raise ValueError("memories must be an array")
    message_ids, memory_ids = set(), set()
    for msg in payload["messages"]:
        _exact_keys(msg, {"id", "role", "text", "timestamp"}, "message")
        if not isinstance(msg["id"], str) or not msg["id"] or msg["id"] in message_ids:
            raise ValueError("message IDs must be nonempty and unique")
        if msg["role"] not in ("user", "assistant") or not isinstance(msg["text"], str):
            raise ValueError("invalid message role or text")
        if datetime.fromisoformat(msg["timestamp"]).utcoffset() is None:
            raise ValueError("message timestamp must include an offset")
        message_ids.add(msg["id"])
    for mem in payload["memories"]:
        _exact_keys(mem, FACT_KEYS | {"id"}, "old memory")
        if not isinstance(mem["id"], str) or not mem["id"] or mem["id"] in memory_ids:
            raise ValueError("memory IDs must be nonempty and unique")
        _checked_fact({k: mem[k] for k in FACT_KEYS}, payload["topic"])
        memory_ids.add(mem["id"])

def parse_proposal(raw):
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field {key}")
            result[key] = value
        return result
    return json.loads(raw.strip(), object_pairs_hook=no_duplicates)

def validate_proposal(payload, result):
    _exact_keys(result, {"status", "operations"}, "result")
    status, ops = result["status"], result["operations"]
    if status not in STATUSES or not isinstance(ops, list):
        raise ValueError("invalid status or operations")
    if (status == "propose") != bool(ops) or len(ops) > 4:
        raise ValueError("operation count inconsistent with status")
    old_by_id = {m["id"]: m for m in payload["memories"]}
    user_ids = {m["id"] for m in payload["messages"] if m["role"] == "user"}
    seen_targets, seen_additions = set(), set()
    for op in ops:
        _exact_keys(op, {"kind", "reason", "target_id", "evidence_ids", "memory"}, "operation")
        kind, target, evidence, fact = op["kind"], op["target_id"], op["evidence_ids"], op["memory"]
        if kind not in KINDS or op["reason"] not in REASONS[kind]:
            raise ValueError("invalid operation or reason")
        if not isinstance(evidence, list) or not evidence or any(
            not isinstance(item, str) or item not in user_ids for item in evidence
        ) or len(set(evidence)) != len(evidence):
            raise ValueError("evidence must reference distinct input user messages")
        if kind == "add":
            if op["reason"] == "temporary_exception":
                durable_ids = {mem["id"] for mem in payload["memories"] if mem["scope"] == "durable"}
                if durable_ids and (not isinstance(target, str) or target not in durable_ids):
                    raise ValueError("temporary exception must link to an existing durable memory")
                if not durable_ids and target is not None:
                    raise ValueError("there is no durable memory to link")
            elif target is not None:
                raise ValueError("ordinary add must have a null target")
        elif not isinstance(target, str) or target not in old_by_id or target in seen_targets:
            raise ValueError("unknown or conflicting target")
        else:
            seen_targets.add(target)
        if kind == "delete":
            if fact is not None:
                raise ValueError("delete must have a null memory")
            continue
        _checked_fact(fact, payload["topic"])
        if kind == "add":
            if (op["reason"] == "temporary_exception") != (fact["scope"] == "interval"):
                raise ValueError("temporary additions must be time bounded")
            fingerprint = stable_json(fact)
            if fingerprint in seen_additions:
                raise ValueError("duplicate addition")
            seen_additions.add(fingerprint)
        elif fact["scope"] != old_by_id[target]["scope"]:
            raise ValueError("update must preserve the target scope")

def apply_proposal(payload, result):
    """Apply a valid proposal to a copy. Source messages remain in the request."""
    validate_proposal(payload, result)
    by_id = {m["id"]: deepcopy(m) for m in payload["memories"]}
    used = set(by_id)
    next_id = 1
    for op in result["operations"]:
        target = op["target_id"]
        if op["kind"] == "delete":
            del by_id[target]
        elif op["kind"] == "update":
            by_id[target] = {"id": target, **deepcopy(op["memory"])}
        else:
            while f"added-{next_id}" in used:
                next_id += 1
            key = f"added-{next_id}"
            used.add(key)
            by_id[key] = {"id": key, **deepcopy(op["memory"])}
    return list(by_id.values())

def canonical_state(memories):
    return sorted(stable_json({k: mem[k] for k in FACT_KEYS}) for mem in memories)

def active_value(memories, on_date):
    eligible = [m for m in memories if m["scope"] == "interval"
                and m["valid_from"] <= on_date < m["valid_until"]]
    if eligible:
        return max(enumerate(eligible), key=lambda item: (item[1]["valid_from"], item[0]))[1]["value"]
    durable = [m for m in memories if m["scope"] == "durable"]
    return durable[-1]["value"] if durable else None
