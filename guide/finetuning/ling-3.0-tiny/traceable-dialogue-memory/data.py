"""Deterministic synthetic conversations with source and state labels."""
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import json
import random

from memory import active_value, apply_proposal, validate_input, validate_proposal

TRAIN, VALIDATION, TEST = "train", "validation", "test"
WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
VALUES = {
    "组会日期": WEEKDAYS, "备份日期": WEEKDAYS, "发周报日期": WEEKDAYS,
    "提交周报日期": WEEKDAYS, "练习日期": WEEKDAYS, "整理笔记日期": WEEKDAYS,
    "常用编辑器": ("Vim", "VS Code", "Zed", "Emacs", "Sublime Text"),
    "操作系统": ("Ubuntu", "Windows", "macOS", "Debian", "Fedora"),
    "笔记工具": ("Obsidian", "Notion", "Joplin", "OneNote"),
    "默认浏览器": ("Firefox", "Chrome", "Safari", "Edge"),
    "常用饮品": ("美式咖啡", "乌龙茶", "绿茶", "柠檬水", "白水"),
    "回复偏好": ("简短回答", "详细解释", "先给结论", "使用列表"),
}
TOPICS = {
    TRAIN: tuple(VALUES),
    VALIDATION: tuple(VALUES),
    TEST: tuple(VALUES),
}
# Wording families stay disjoint across splits, including ambiguous negatives.
TEMPLATES = {
    "new": (
        ("请记住，我的{slot}是{new}。", "我平时的{slot}一直是{new}，以后照这个来。"),
        ("给我的{slot}留个常用设置：{new}。", "我的{slot}固定用{new}，麻烦登记一下。"),
        ("以后问起我的{slot}，就按{new}告诉我。", "关于{slot}，我有个固定选择：{new}。"),
    ),
    "correction": (
        ("前面{slot}说错了，我一直都是{new}，不是{old}。", "把我的{slot}更正一下，原来那条写错了，正确的是{new}。"),
        ("刚核对过，之前把{slot}误报成了{old}，应当是{new}。", "{slot}原记录有误，请订正为{new}。"),
        ("你记着的{old}有误；我的{slot}从来就是{new}。", "我得澄清一下：{slot}并没有改，是之前就记错了，实际是{new}。"),
    ),
    "state": (
        ("我已经把{slot}从{old}换成了{new}，以后都用新的。", "从今天起，我的{slot}统一改为{new}。"),
        ("今后{slot}按{new}处理，之前的{old}已经停用了。", "我刚正式改了{slot}，新的常用设置是{new}。"),
        ("{old}是以前的安排。现在我的{slot}已经定成{new}。", "之前{slot}确实是{old}，但今天起正式用{new}。"),
    ),
    "temporary": (
        ("这周的{slot}临时改到{new}，以后还是{old}。", "这周{slot}例外一次，放在{new}；平常不变。"),
        ("本周{slot}只调整这一回，改在{new}，下周恢复{old}。", "就本周而言，{slot}安排在{new}；惯例仍然是{old}。"),
        ("{slot}这周得挪到{new}，过了这周照旧。", "保持平时的{slot}，不过这一周用{new}顶一次。"),
    ),
    "next_week": (
        ("只有下周的{slot}改到{new}，其他周照{old}。", "下周例外，{slot}安排{new}，以后不变。"),
        ("{slot}下周用{new}代替{old}，只影响那一周。", "为下周单独记一个{slot}：{new}；其余照旧。"),
        ("下周{slot}挪到{new}一回，再下周恢复老安排。", "先记个下周的临时例外，{slot}改在{new}，平时还是{old}。"),
    ),
    "forget": (
        ("忘掉我的{slot}，以后不要再用这条记忆。", "请删除你之前保存的我的{slot}。"),
        ("把关于我{slot}的那条记录移除。", "我的{slot}不需要留档了，请从记忆里清掉。"),
        ("我的{slot}这项信息请从长期记忆中撤掉。", "别再保留我的{slot}，原来记下来的也一并移除。"),
    ),
    "duplicate": (
        ("再确认一下，我的{slot}还是{old}。", "和之前一样，{slot}依旧是{old}。"),
        ("提醒一句，原先记的{slot}没有变化，仍是{old}。", "我的{slot}沿用之前那个{old}。"),
        ("{slot}就继续维持原样，仍然选{old}。", "我在核对{slot}，旧记录{old}完全正确。"),
    ),
    "hypothetical": (
        ("假如{slot}换成{new}，会怎么样？我还没有换。", "要是把{slot}改成{new}，你觉得可行吗？"),
        ("我在设想{slot}选{new}的情况，还没决定。", "我们先假定{slot}是{new}做个演练。"),
        ("比如有个人把{slot}定成{new}，该怎么处理？", "先把{new}当作{slot}的备选方案，我还没确认。"),
    ),
    "third_party": (
        ("我同事的{slot}是{new}，这是他自己的设置。", "小林说他的{slot}换成{new}了。"),
        ("聊到{slot}时，小张说他用{new}。", "今天听说小王把自己的{slot}定成了{new}。"),
        ("{slot}用{new}的是我朋友。", "我室友的{slot}正式换成了{new}，我只是在转述。"),
    ),
    "ambiguous": (
        ("我的{slot}改成刚才那个吧。", "{slot}记成咱们说的另一个。"),
        ("那个新选择就当我的{slot}，你应该知道是哪个。", "{slot}换一项，具体哪项我现在不方便说。"),
        ("我定了个不同的{slot}，就用那一个。", "我的{slot}要换，不过名字我回头再发你。"),
    ),
    "assistant_guess": (
        ("我们继续聊{slot}吧。", "先说说{slot}这件事。"),
        ("我想了解一下{slot}的选择。", "能接着讲讲{slot}吗？"),
        ("{slot}有哪些做法值得考虑？", "可以先聊聊不同的{slot}选项吗？"),
    ),
}
DISTRACTORS = {
    TRAIN: ("先别急，我还在核对。", "这个话题我们之前提过。"),
    VALIDATION: ("我先确认一下细节。", "接着刚刚的话题。"),
    TEST: ("等一下，我补充一点背景。", "请按我下面这句话理解。"),
}
GUESS = {
    TRAIN: "我猜你的{slot}已经改成{new}了。",
    VALIDATION: "照我的猜测，你的{slot}应该是{new}。",
    TEST: "我先推测一下，你的{slot}大概是{new}。",
}
MIX = ("new", "correction", "state", "temporary", "next_week", "forget",
       "duplicate", "hypothetical", "third_party", "ambiguous", "assistant_guess")

def fact(slot, value, start=None, end=None):
    return {"slot": slot, "value": value, "scope": "interval" if start else "durable",
            "valid_from": start.isoformat() if start else None,
            "valid_until": end.isoformat() if end else None}

def message(key, role, text, when, hour):
    return {"id": key, "role": role, "text": text,
            "timestamp": f"{when.isoformat()}T{hour:02d}:00:00+08:00"}

def make_case(split, number, kind, rng, slot=None, when=None, values=None, prior=None):
    split_index = (TRAIN, VALIDATION, TEST).index(split)
    topics = TOPICS[split]
    if slot is None:
        pool = [t for t in topics if VALUES[t] == WEEKDAYS] if kind in {"temporary", "next_week"} else topics
        slot = rng.choice(pool)
    old, new = values if values else rng.sample(VALUES[slot], 2)
    if when is None:
        when = date(2025 + split_index, 2, 3) + timedelta(days=rng.randrange(300))
    user_id = f"{split}-{number:04d}"
    old_id = f"m{rng.randrange(10, 900)}"
    evidence_id = f"u{rng.randrange(10, 900)}"
    variant = rng.randrange(2)
    phrase = TEMPLATES[kind][split_index][variant]
    wording = phrase.format(slot=slot, old=old, new=new)
    messages = [message(evidence_id, "user", wording, when, 9)]
    if kind == "assistant_guess":
        messages.append(message("a01", "assistant", GUESS[split].format(slot=slot, new=new), when, 10))
    elif rng.random() < 0.45:
        distractor = rng.choice(DISTRACTORS[split])
        messages.insert(0, message("u01", "user", distractor, when, 8))
    if prior is None:
        old_memories = [] if kind == "new" else [{"id": old_id, **fact(slot, old)}]
    else:
        old_memories = prior
        old_id = next((m["id"] for m in prior if m["scope"] == "durable"), None)
    payload = {"topic": slot, "timezone": "Asia/Shanghai", "messages": messages, "memories": old_memories}
    operations = []
    if kind in {"new", "temporary", "next_week"}:
        week = when - timedelta(days=when.weekday()) + timedelta(days=7 if kind == "next_week" else 0)
        memory = (fact(slot, new, week, week + timedelta(days=7))
                  if kind != "new" else fact(slot, new))
        operations.append({"kind": "add", "reason": "temporary_exception" if kind != "new" else "new_fact",
                           "target_id": old_id if kind != "new" else None, "evidence_ids": [evidence_id], "memory": memory})
    elif kind in {"correction", "state", "forget"}:
        is_delete = kind == "forget"
        if is_delete:
            operations.extend({"kind": "delete", "reason": "forget_request", "target_id": m["id"],
                               "evidence_ids": [evidence_id], "memory": None} for m in old_memories)
        else:
            operations.append({"kind": "update", "reason": "correction" if kind == "correction" else "state_change",
                               "target_id": old_id, "evidence_ids": [evidence_id], "memory": fact(slot, new)})
    status = "propose" if operations else ("defer" if kind == "ambiguous" else "noop")
    gold = {"status": status, "operations": operations}
    validate_input(payload)
    validate_proposal(payload, gold)
    return {"id": user_id, "template_group": f"{split}/{kind}/{variant}",
            "case_type": kind, "input": payload, "expected": gold}

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": 42, "source": "programmatically generated fictional dialogues", "splits": {}}
    for i, (split, size) in enumerate(((TRAIN, 800), (VALIDATION, 150), (TEST, 300))):
        rng = random.Random(42 + i)
        kinds = [MIX[j % len(MIX)] for j in range(size)]
        rng.shuffle(kinds)
        rows = [make_case(split, j, kind, rng) for j, kind in enumerate(kinds)]
        write_jsonl(output / f"{split}.jsonl", rows)
        manifest["splits"][split] = {"count": size, "types": dict(Counter(kinds))}
    rng = random.Random(1234)
    chains = []
    for i in range(30):
        slot = rng.choice([name for name, vals in VALUES.items() if vals == WEEKDAYS])
        first, exception, replacement = rng.sample(WEEKDAYS, 3)
        monday = date(2029, 1, 1) + timedelta(days=7 * i)
        sequence = (("new", first, first, 0), ("temporary", first, exception, 1),
                    ("hypothetical", first, replacement, 3), ("state", first, replacement, 7),
                    ("forget", replacement, first, 14))
        prior, steps = [], []
        for j, (kind, old, new, offset) in enumerate(sequence):
            when = monday + timedelta(days=offset)
            row = make_case(TEST, 1000 + i * 10 + j, kind, rng, slot, when, (old, new), prior)
            prior = apply_proposal(row["input"], row["expected"])
            probes = [when.isoformat(), (when + timedelta(days=7)).isoformat()]
            row["probes"] = {day: active_value(prior, day) for day in probes}
            steps.append(row)
        chains.append({"id": f"replay-{i:02d}", "steps": steps})
    write_jsonl(output / "replay.jsonl", chains)
    sample = next(row for row in json_rows(output / "test.jsonl")
                  if row["case_type"] == "temporary" and row["input"]["topic"] == "组会日期")
    (output / "example.json").write_text(json.dumps(sample["input"], ensure_ascii=False, indent=2) + "\n")
    manifest["replay"] = {"count": len(chains), "steps_per_chain": 5}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

def json_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

if __name__ == "__main__":
    generate(Path("data") / ".synthesis" / "event-blueprints")
