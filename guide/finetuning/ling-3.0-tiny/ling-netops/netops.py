"""Read-only synthetic access network, reference policy and closed-loop evaluator."""
import json
import random
from collections import Counter, defaultdict

SCENES = ("drop", "feeder", "power", "olt", "auth", "vlan", "rate", "unknown")
GROUPS = {"train": 100, "dev": 12, "test": 25}
# The two members of each pair receive the same ticket, topology and stale alarm.
TICKETS = {
    "train": [
        ("报障：光猫亮红，业务不通。", "光信号灯闪红，门店断网。", "专线中断，现场报LOS。"),
        ("设备突然连不上了。", "网管显示终端离线，请排查。", "店里所有电脑都上不了网。"),
        ("刚迁线，现在宽带不通。", "换设备后拨号上不去。", "调整接入端口后网络不可用。"),
        ("升级后测速一直慢。", "带宽似乎达不到合同约定。", "有线测速比签约值低。"),
    ],
    "dev": [
        ("光终端提示无光，业务全断。",), ("监控看不到客户设备了。",),
        ("割接后上网失败，需查接入记录。",), ("扩容完成，实际吞吐没有提升。",),
    ],
    "test": [
        ("支行反映光信号红色常亮，所有柜台断联。", "客户说尾纤可能断了，光猫光灯红闪。"),
        ("门店收银系统失联，远程也看不到猫。", "仓库突然断联，客户猜是停电。"),
        ("新线路交付后，业务始终建立不起来。", "用户怀疑密码不对，刚办过移机。"),
        ("客户投诉提速后下载仍卡在老档位。", "有线直测跑不满，怀疑做了限速。"),
    ],
}
KEYS = {"lookup": "service", "status": "onu", "optics": "onu", "peers": "pon",
        "alarms": "olt", "authlog": "service", "profile": "service"}
SYSTEM = """你负责接入网排障。每轮只输出一个JSON对象。查询格式 {"name":"lookup","arguments":{"service":"工单中的业务号"}}。工具及唯一字符串参数为 lookup(service) 查绑定，status(onu) 终端状态，optics(onu) 光信号，peers(pon) 同口及邻口，alarms(olt) 告警，authlog(service) 认证，profile(service) 业务配置。设备号必须从查询结果获得。首先查绑定和终端状态，忽略已清除告警。最多7次查询。
证据充分后输出 {"diagnosis":"类别"}。离线时查同口范围。单户无光为drop，单户掉电为power，同口多户同步失光且邻口正常为feeder，跨端口同步离线且局端有活动板卡告警为olt。在线时核对有效配置，业务标签不符为vlan，带宽模板不符为rate，配置一致且当前认证被拒为auth。在线且配置、认证、光功率均正常但问题未定位时选unknown。"""


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def cases(split):
    """Split on topology, IDs and wording before producing trajectories."""
    offset = {"train": 100, "dev": 400, "test": 700}[split]
    for group in range(GROUPS[split]):
        slots = list(range(4))
        random.Random(343 + group).shuffle(slots)
        for pair, slot in enumerate(slots):
            site = offset + group
            seed = site * 10 + slot
            rng = random.Random(seed)
            olt = f"OLT{site}"
            pon = f"{olt}/{rng.randint(1, 8)}/{slot + 1}"
            onu = f"{pon}/{rng.randint(1, 32)}"
            svc = f"S{seed}{rng.randrange(10, 99)}"
            text = rng.choice(TICKETS[split][pair])
            if rng.random() < 0.3 and pair < 3:
                text = {"train": "客户上不了网，请协查。", "dev": "网络故障，详情待核。",
                        "test": "报修时只说业务不可用，未提供其他信息。"}[split]
            ticket = f"业务号 {svc}，{text}"
            stale = rng.choice(["LOS", "BOARD_DOWN", "POWER_OFF", "AUTH_REJECT"])
            total = rng.randint(12, 48)
            vlan = rng.randint(100, 3999)
            rate = rng.choice([200, 500, 1000])
            normal_rx = round(rng.uniform(-23, -13), 1)
            for truth in SCENES[2 * pair:2 * pair + 2]:
                offline = truth in SCENES[:4]
                shared = truth in ("feeder", "olt")
                active = ["BOARD_DOWN"] if truth == "olt" else []
                state = {
                    "lookup": dict(onu=onu, pon=pon, olt=olt),
                    "status": dict(online=not offline, last_down=(
                        "DYING_GASP" if truth == "power" else "LOS" if offline else None)),
                    "peers": dict(total=total, down_same_minute=(
                        total if shared else int(offline)), adjacent_ports_down=(
                            3 if truth == "olt" else 0)),
                    "optics": dict(signal=("NO_LIGHT" if truth in ("drop", "feeder")
                                            else "UNAVAILABLE" if offline else "NORMAL"),
                                   rx_dbm=None if offline else normal_rx),
                    "alarms": dict(cleared=[stale], active=active),
                    "authlog": dict(previous="REJECT", current=(
                        "REJECT" if truth == "auth" else "NONE" if offline or truth == "vlan" else "OK")),
                    "profile": dict(order_vlan=vlan, active_vlan=vlan + int(truth == "vlan"),
                                    order_mbps=rate, active_mbps=100 if truth == "rate" else rate),
                }
                yield dict(ticket=ticket, service=svc, truth=truth, state=state, pair=str(seed))


def call(name, value):
    return {"name": name, "arguments": {KEYS[name]: value}}


def execute(case, action, seen):
    """Validate the exact tool schema and binding before exposing any record."""
    if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
        return {"error": "invalid_schema"}
    name = action["name"]
    if not isinstance(name, str) or name not in KEYS:
        return {"error": "unknown_tool"}
    key = KEYS[name]
    target = case["service"] if key == "service" else seen.get("lookup", {}).get(key)
    if target is None or action != call(name, target):
        return {"error": "invalid_binding"}
    return case["state"][name]


def sufficient(seen):
    """Independent evidence predicates. No reference to the hidden injected fault."""
    if "lookup" not in seen or "status" not in seen:
        return None
    status = seen["status"]
    if not status["online"]:
        if "peers" not in seen:
            return None
        peers = seen["peers"]
        count = peers["down_same_minute"]
        dark = seen.get("optics", {}).get("signal") == "NO_LIGHT"
        if count == 1:
            if status["last_down"] == "DYING_GASP":
                return "power"
            if dark:
                return "drop"
        if count > 1 and peers["adjacent_ports_down"] == 0 and dark:
            return "feeder"
        if count > 1 and peers["adjacent_ports_down"] > 0 and (
                "BOARD_DOWN" in seen.get("alarms", {}).get("active", [])):
            return "olt"
    elif "profile" in seen:
        p = seen["profile"]
        if p["order_vlan"] != p["active_vlan"]:
            return "vlan"
        if p["order_mbps"] != p["active_mbps"]:
            return "rate"
        auth = seen.get("authlog", {}).get("current")
        if auth == "REJECT":
            return "auth"
        if auth == "OK" and seen.get("optics", {}).get("signal") == "NORMAL":
            return "unknown"
    return None


def reference(service, seen):
    """Generate demonstrations from observations alone, never from case.truth."""
    if "lookup" not in seen:
        return call("lookup", service)
    binding = seen["lookup"]
    if "status" not in seen:
        return call("status", binding["onu"])
    answer = sufficient(seen)
    if answer:
        return {"diagnosis": answer}
    if seen["status"]["online"]:
        for tool in ("profile", "authlog"):
            if tool not in seen:
                return call(tool, service)
    elif "peers" not in seen:
        return call("peers", binding["pon"])
    elif seen["peers"]["adjacent_ports_down"] > 0:
        return call("alarms", binding["olt"])
    return call("optics", binding["onu"])


def parse(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj
    try:
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None


def episode(case, policy=None, budget=7):
    """A policy sees only public messages. A final decision is free after the last call."""
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content=case["ticket"])]
    seen, counts = {}, Counter()
    answer = None
    reason = "budget"
    for step in range(budget + 1):
        expected = reference(case["service"], seen)
        raw = compact(expected) if policy is None else policy([m.copy() for m in messages])
        messages.append(dict(role="assistant", content=raw))
        action = parse(raw)
        if isinstance(action, dict) and set(action) == {"diagnosis"}:
            answer = action["diagnosis"]
            if not isinstance(answer, str) or answer not in SCENES:
                reason = "invalid_answer"
            elif answer != case["truth"]:
                reason = "wrong_answer"
            elif sufficient(seen) != answer:
                reason = "unsupported"
            else:
                reason = "success"
            break
        if step == budget:
            break
        counts["calls"] += 1
        result = execute(case, action, seen)
        if "error" not in result:
            name = action["name"]
            counts["valid"] += 1
            counts["repeat"] += int(name in seen)
            seen[name] = result
        else:
            counts[result["error"]] += 1
        messages.append(dict(role="tool", content=compact(result)))
    return dict(pair=case["pair"], truth=case["truth"], answer=answer, outcome=reason,
                counts=dict(counts), messages=messages)


def turn_score(trajectory, policy):
    """Evaluate tool and argument fidelity on common gold prefixes."""
    counts = Counter()
    history = []
    for msg in trajectory["messages"]:
        if msg["role"] == "assistant":
            gold = parse(msg["content"])
            if "name" in gold:
                action = parse(policy([m.copy() for m in history]))
                counts["turns"] += 1
                if isinstance(action, dict) and action.get("name") == gold["name"]:
                    counts["tool_correct"] += 1
                    counts["exact"] += int(action == gold)
        history.append(msg)
    return counts


def summary(results):
    if not results:
        raise ValueError("empty evaluation")
    totals = Counter()
    pairs = defaultdict(list)
    success_calls = []
    for r in results:
        totals.update(r["counts"])
        ok = r["outcome"] == "success"
        pairs[r["pair"]].append(ok)
        if ok:
            success_calls.append(r["counts"]["calls"])
    if not all(len(p) == 2 for p in pairs.values()):
        raise ValueError("evaluate both members of every pair")
    return dict(n=len(results), success=len(success_calls) / len(results),
                pair_success=sum(all(p) for p in pairs.values()) / len(pairs),
                mean_calls_success=sum(success_calls) / len(success_calls) if success_calls else None,
                valid_rate=totals["valid"] / totals["calls"] if totals["calls"] else None,
                outcomes=dict(Counter(r["outcome"] for r in results)), counts=dict(totals))
