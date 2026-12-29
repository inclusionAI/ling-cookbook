"""The inference process can only read the three scoped measurements. No settings file needed."""

import hashlib
import json
import re
from pathlib import Path

HOME = Path(__file__).resolve().parent
CAP = 6
LIMIT = 96
THRESHOLD = 10
SYSTEM = """你负责光传输网周期巡检。按当前活动告警和性能记录决定是否需要复测接收端。无失光告警也要巡检。只读，单轮一个工具，最多6次。
从收光变化清单核对可比端口。drop_db 是参考值减当前值，列表顺序没有优先级。若没有端口下降至少10 dB，finding 填 below_limit，resource 填空字符串，引用清单。此结论只表示本轮未触发复测。
若有端口下降至少10 dB，从中选一处查物理连接，用返回的连接编号查询两次光功率，核实接收变化。建议复测时 finding 填 recheck_rx，resource 填连接编号，必须引用该清单、对应台账和原始功率。复测位置不等于故障点。无法核实时 finding 填 review，resource 填空字符串。缺测不当作零。
最终只输出 JSON，字段为 finding、resource、evidence_refs。evidence_refs 是引用的回包 index 整数数组。"""


def tool(name, description, **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in fields.items()},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool(
        "query_rx_changes",
        "检查本轮所有可比的收光记录。返回可比数量和下降最多的三个接收端，排列顺序与降幅无关。",
    ),
    tool(
        "query_topology",
        "查询收光清单中指定端口的连接台账。",
        resource_id="清单中的网元/槽位",
        port="清单中的端口",
    ),
    tool(
        "query_optical_power",
        "查询台账中指定连接的两端收发功率，单位 dBm。previous 是参考值，current 是本次实测。",
        connection_id="台账返回的连接编号",
    ),
]
FIELDS = {x["function"]["name"]: set(x["function"]["parameters"]["required"]) for x in TOOLS}


def dumps(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(o):
    return sha(dumps(o).encode())


def hashfile(p):
    return sha(Path(p).read_bytes())


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def store(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = "".join(dumps(r) + "\n" for r in rows).encode()
    if path.exists():
        ensure(path.read_bytes() == raw, "existing archive differs " + str(path))
    else:
        path.write_bytes(raw)


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def parse(text):
    def unique(pairs):
        obj = dict(pairs)
        ensure(len(pairs) == len(obj), "duplicate_field")
        return obj

    text = text.strip()
    if text.startswith("{"):
        try:
            answer = json.loads(text, object_pairs_hook=unique)
        except (TypeError, ValueError, RecursionError):
            raise ValueError("bad_json") from None
        ensure(isinstance(answer, dict) and set(answer) == {"finding", "resource", "evidence_refs"}, "format")
        return None, answer
    m = re.fullmatch(r"<tool_call>\s*(\w+)\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    ensure(m is not None, "not_a_call")
    name, rest = m.groups()
    ensure(name in FIELDS, "tool")
    args = {}
    while rest:
        match = re.match(r"<arg_key>\s*(\w+)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", rest, re.DOTALL)
        ensure(match and match[1] not in args, "argument")
        args[match[1]] = match[2]
        rest = rest[match.end() :].strip()
    ensure(set(args) == FIELDS[name], "schema")
    return {"name": name, "arguments": args}, None


def request(name, **kwargs):
    return (
        "<tool_call>"
        + name
        + "\n"
        + "".join(f"<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n" for k, v in kwargs.items())
        + "</tool_call>"
    )


def site(a):
    return a["resource_id"] + "#" + a["port"]


def drop(p):
    a, b = (p["rx_dbm"][x] for x in ("previous", "current"))
    if a is None or b is None or min(a, b) <= -60:
        return None
    return round(a - b, 4)


class Session:
    def __init__(self, v, shift=False):
        self.v = v
        self.actions = []
        self.texts = []
        self.allowed = set()
        self.links = set()
        self.answer = None
        self.stop = None
        self.messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": dumps({"active_alarms": v["alarms"]})},
        ]
        q = v["changes"]
        items = q["ports"]
        self.screen = {"compared": q["compared"], "ports": items[1:] + items[:1] if shift else items}

    def fetch(self, a):
        name, arg = a["name"], a["arguments"]
        if name == "query_rx_changes":
            self.allowed.update(site(i) for i in self.screen["ports"])
            return self.screen
        if name == "query_topology":
            k = site(arg)
            ensure(k in self.allowed, "unbound_port")
            result = self.v["topology"][k]
            self.links.update(x["connection_id"] for x in result)
            return {"connections": result}
        cid = arg["connection_id"]
        ensure(cid in self.links, "unbound_connection")
        return self.v["power"][cid]

    def accept(self, text, complete=True):
        ensure(self.stop is None, "finished")
        self.texts.append([text, bool(complete)])
        try:
            ensure(complete, "truncated")
            a, y = parse(text)
            if a is None:
                f, r, refs = (y[x] for x in ("finding", "resource", "evidence_refs"))
                ensure(
                    f in ("recheck_rx", "below_limit", "review")
                    and isinstance(r, str)
                    and bool(r) == (f == "recheck_rx"),
                    "bad_answer",
                )
                ensure(
                    isinstance(refs, list)
                    and all(type(i) is int and 1 <= i <= len(self.actions) for i in refs)
                    and len(refs) == len(set(refs)),
                    "bad_ref",
                )
                self.answer = y
                self.stop = "answered"
                return
            ensure(len(self.actions) < CAP, "budget")
            out = self.fetch(a)
            self.actions.append((a, out))
            i = len(self.actions)
            self.messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": f"call_{i}", "type": "function", "function": a}],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": f"call_{i}",
                        "content": dumps({"index": i, "data": out, "remaining_calls": CAP - i}),
                    },
                ]
            )
        except ValueError as e:
            self.stop = str(e)

    def proof(self):
        """Accept any measured eligible receiver and any order of supporting evidence references."""
        if not self.answer:
            return False
        cited = [self.actions[i - 1] for i in self.answer["evidence_refs"]]
        screens = [q for a, q in cited if a["name"] == "query_rx_changes"]
        if not screens or not screens[0]["compared"] or not screens[0]["ports"]:
            return False
        hot = {site(i): i["drop_db"] for i in screens[0]["ports"] if i["drop_db"] >= THRESHOLD}
        if self.answer["finding"] == "below_limit":
            return not hot
        if self.answer["finding"] != "recheck_rx":
            return False
        cid = self.answer["resource"]
        bindings = {
            hot[site(a["arguments"])]
            for a, q in cited
            if a["name"] == "query_topology"
            and site(a["arguments"]) in hot
            and any(c["connection_id"] == cid for c in q["connections"])
        }
        return any(
            a["name"] == "query_optical_power" and p["connection_id"] == cid and drop(p) in bindings
            for a, p in cited
        )
