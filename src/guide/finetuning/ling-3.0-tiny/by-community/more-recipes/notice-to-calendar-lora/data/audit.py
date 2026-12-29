"""第 4 步：语义一致性扫描。checks.py 只拦“多写了什么”，这里找“写歪了”的可疑样本供人工复核。

    python data/audit.py            # 输出 data/audit_flags.csv
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_slots():
    slots = {}
    for sp in ["train", "val", "test"]:
        for name in (f"skeletons_{sp}", f"paraphrased_{sp}"):
            p = HERE / "raw" / f"{name}.jsonl"
            if p.exists():
                for l in open(p, encoding="utf-8"):
                    r = json.loads(l)
                    slots[r["id"]] = r["slots"]
    return slots


NEG_WORDS = r"(无需|不用|不需要|不必|无须|免)"
CHANGE_WORDS = r"(改为|改到|改成|改至|改期为|更换为|更换到|调整至|换成|换至|延至|推至|推迟至|调至|挪至|调整为|调整到|挪到|推迟到|提前到|换到|变更为|变为|变成|改在|移到|定为|改期至|改期到|延期到|延后到|顺延到|→|->)"
CANCEL_WORDS = r"(取消|不再举行|不办|暂停|作废|停办|延期举行)"
BEFORE = r"\s*(之前|以前|前|截止|为止)"


def audit(r, s):
    t, sub, o = r["notice_text"], r["subtype"], r["output"]
    flags = []
    when = s.get("when")
    if when and when in t:
        after = t[t.index(when) + len(when):]
        if o.get("event_type") == "deadline":
            if sub == "deadline" and not re.match(BEFORE, after) and not re.search(r"截止", t):
                flags.append("deadline 时间后没有“前/截止”")
        elif sub not in ("cancel",) and re.match(BEFORE, after):
            flags.append("非截止事件写成了“X前/截止”")
    if s.get("action") and re.search(NEG_WORDS + r".{0,4}" + re.escape(s["action"][:4]), t):
        flags.append("要求被否定")
    if sub == "change_time":
        new, old = s["when"], s["old_when"]
        seg = t[max(0, t.index(new) - 8):t.index(new)] if new in t else ""
        if not re.search(CHANGE_WORDS, seg):
            flags.append("改期：新时间前没有“改为/挪到”等词，需确认新旧没写反")
        if t.index(old) > t.index(new) and not re.search(r"(原定|原来|原计划|原先|原本)", t):
            flags.append("改期：旧时间在新时间之后出现")
    if sub == "change_location":
        new = s["location"]
        seg = t[max(0, t.index(new) - 8):t.index(new)] if new in t else ""
        if not re.search(CHANGE_WORDS, seg):
            flags.append("换地点：新地点前没有“改为/换到”等词")
    if sub == "cancel" and not re.search(CANCEL_WORDS, t):
        flags.append("取消通知里没有“取消/不再举行”")
    if sub == "cancel" and re.search(r"(改为|改到|挪到|调整为|延期到)", t):
        flags.append("取消通知里出现了改期措辞")
    if sub == "past_recap" and re.search(r"(将于|即将|欢迎参加|报名)", t):
        flags.append("回顾通知像在预告新活动")
    if o.get("is_event") and re.search(r"(取消|不再举行|已结束|圆满结束)", t):
        flags.append("正样本里出现了取消/结束措辞")
    if re.search(r"(大约|左右|约)\s*$", t[:0]):  # Placeholder to preserve structure
        pass
    return flags


def main():
    slots = load_slots()
    rows, cnt = [], Counter()
    per_split = defaultdict(int)
    for sp in ["train", "val", "test"]:
        for l in open(HERE / f"{sp}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            fl = audit(r, slots.get(r["id"], {}))
            for f in fl:
                cnt[f] += 1
            if fl:
                per_split[sp] += 1
                rows.append([r["id"], r["subtype"], r["reference_time"], r["notice_text"],
                             json.dumps(r["output"], ensure_ascii=False), "；".join(fl)])
    with open(HERE / "audit_flags.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "subtype", "reference_time", "notice_text", "output", "flags"])
        w.writerows(rows)
    print("flagged per split:", dict(per_split))
    for k, c in cnt.most_common():
        print(f"  {c:3d}  {k}")
    print(f"-> {HERE / 'audit_flags.csv'}")


if __name__ == "__main__":
    sys.exit(main())
