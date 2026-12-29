#!/usr/bin/env python3
"""可选的时间校验：用规则从通知原文找出日期和钟点，核对模型输出的 start_time / end_time。

    from time_check import check_time
    fixed, notes = check_time(output, notice, "2026-12-17T10:30")

    python time_check.py                          # 自测 + 在标准答案上检查误改（无需 GPU）
    python time_check.py --results-dir results    # 再统计对 LoRA 预测的效果

原则：有把握才纠正，拿不准只提示。
- 纠正日期：原文里只有一个明确的日期，且没有“三天内”“每周”“周六、日”等会产生歧义的说法。
- 纠正钟点：只处理“晚上9点”写成 09:00 这类漏加 12 小时的情况。
- 其余对不上的情况只返回提示，不改输出。is_event、标题、地点等字段从不改动。
评测脚本不使用本模块，results/ 里的指标都是模型的原始输出。
"""
import argparse
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import build_date_table  # noqa: E402

_DIGIT = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"两": 2}
_NUM = r"(?:\d{1,2}|[二两三四五六七八九]?十[一二三四五六七八九]?|[零一二两三四五六七八九])"
_WEEK = r"(?:周|星期|礼拜)"
_PM = ("下午", "傍晚", "晚上", "晚")
_PERIOD = r"(?:凌晨|早上|早|上午|中午|下午|傍晚|晚上|晚)"

# Skip automatic date override when multiple or indirect date expressions appear.
_AMBIGUOUS = re.compile(
    rf"每(?:天|日|个|{_WEEK})"                                       # Recurring weekday expression
    rf"|(?:{_NUM}|几)\s*个?(?:天|日|{_WEEK})\s*(?:之|以)?[内后]"      # Relative day/week offset range
    r"|即日起|[今明后]天起|月底|月初|月中|下个?月|本月"
    rf"|第?{_NUM}\s*{_WEEK}(?={_WEEK}|[（(])|第{_NUM}\s*周"            # Academic week number reference
    rf"|下下个?{_WEEK}|上个?{_WEEK}"
    rf"|{_WEEK}[一二三四五六日天]\s*[、和及]\s*{_WEEK}?[一二三四五六日天]"  # Conjoined weekend days
    r"|\d\s*[、和及]\s*\d{1,2}\s*[日号]")                             # Conjoined calendar dates


def _num(s):
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, b = s.split("十")
        return (_DIGIT[a] if a else 1) * 10 + (_DIGIT[b] if b else 0)
    return _DIGIT[s]


def find_dates(notice: str, reference_time: str):
    """返回 ({ISO 日期: 原文说法}, 是否有歧义)。规则与 SYS_PROMPT 第 4 条一致。"""
    ref = date.fromisoformat(reference_time[:10])
    table = {name: day for line in build_date_table(reference_time).split("\n")
             for names, day in [line.split("=")] for name in names.split("/")}
    found, ambiguous = {}, bool(_AMBIGUOUS.search(notice))

    def absolute(m):
        nonlocal ambiguous
        year, month, day = m["y1"] or m["y2"], int(m["m1"] or m["m2"]), m["d1"] or m["d2"]
        if m["m2"] and re.search(rf"{_PERIOD}\s*$", notice[:m.start()]):
            return m[0]                                    # Dot-separated clock time (e.g., 8.30 pm)
        days = [day]
        if m["glued"]:                                     # Ambiguous boundary between date and time digits
            s = day + m["glued"]
            days = [s[:i] for i in range(1, len(s)) if i <= 2 and len(s) - i <= 2 and int(s[i:]) < 24]
        for x in days:
            try:
                d = date(int(year or ref.year), month, int(x))
                if not year and d < ref:
                    d = d.replace(year=ref.year + 1)
                found.setdefault(d.isoformat(), m[0].strip())
            except ValueError:
                pass
        return "#"

    # Strip redundant weekday appositive immediately following an explicit month-day.
    text = re.sub(
        rf"(?<![\d.:：A-Za-z])(?:(?:(?P<y1>20\d\d)年)?(?P<m1>1[0-2]|0?[1-9])月(?P<d1>3[01]|[12]\d|0?[1-9])[日号]?"
        rf"|(?:(?P<y2>20\d\d)[.\-/])?(?P<m2>1[0-2]|0?[1-9])\.(?P<d2>3[01]|[12]\d|0?[1-9])"
        rf"(?:(?P<glued>\d{{1,2}})(?=[:：]))?(?![\d.]|\s*(?:元|米|%|倍|小时|分钟|版)))"
        rf"(?:\s*[（(]?\s*{_WEEK}[一二三四五六日天]\s*[)）]?)?", absolute, notice)

    for word, name in (("大后天", "大后天"), ("后天", "后天"), ("明天|明日|明晚|明早", "明天"), ("今天|今日|今晚", "今天")):
        for m in re.finditer(word, text):
            found.setdefault(table[name], m[0])
        text = re.sub(word, "#", text)

    for m in re.finditer(rf"(下|本|这)?个?{_WEEK}([一二三四五六日天])", text):
        prefix = {"下": "下周", "本": "本周", "这": "本周", None: "周"}[m[1]]
        day = table[prefix + m[2].replace("天", "日")]
        ambiguous |= day < ref.isoformat()                 # Weekday already passed relative to anchor date (possible typo in notice).
        found.setdefault(day, m[0])

    # Day-of-month parenthetical disagrees with resolved weekday; treat as ambiguous.
    for m in re.finditer(r"(?<![\d月.\-/])(\d{1,2})[号日](?![楼院线馆])", text):
        ambiguous |= int(m[1]) not in {int(d[8:]) for d in found}
    return found, ambiguous


def find_clocks(notice: str):
    """返回原文出现过的钟点集合（24 小时制 HH:MM）；“晚上八点到十点”的时段会顺延到后一个钟点。"""
    out, period, last = set(), None, 0
    pat = rf"({_PERIOD})?\s*({_NUM})\s*(?:[:：]([0-5]\d)|点钟?(半|一刻|[0-5]?\d分?|{_NUM}分?)?)"
    for m in re.finditer(pat, notice):
        if m[1]:
            period = m[1]
        elif m.start() - last > 4:
            period = None
        last = m.end()
        hour, x = _num(m[2]), m[3] or (m[4] or "0").rstrip("分")
        minute = {"半": 30, "一刻": 15}.get(x)
        minute = _num(x) if minute is None else minute
        if (period in _PM and hour < 12) or (period == "中午" and hour < 4):
            hour += 12
        if hour <= 24 and minute < 60:
            out.add(f"{hour % 24:02d}:{minute:02d}")
    return out


def check_time(output: dict, notice: str, reference_time: str):
    """返回 (校验后的输出, 说明列表)。没有问题时输出原样返回、列表为空。"""
    fixed, notes = dict(output), []
    if output.get("is_event") is not True:
        return fixed, notes
    dates, ambiguous = find_dates(notice, reference_time)
    clocks = find_clocks(notice)
    old = {k: output.get(k) for k in ("start_time", "end_time")}

    for k, v in old.items():
        if not isinstance(v, str):
            continue
        new = re.sub(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})$", r"\1T\2", v)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(T\d{2}:\d{2})?", new):
            continue
        if new != v:
            notes.append(f"已纠正 {k} 的格式：{v} → {new}")
        day, clock = new[:10], new[11:]
        start = old["start_time"]
        overnight = (k == "end_time" and clock and isinstance(start, str) and len(start) == 16
                     and clock < start[11:] and day > start[:10])   # Cross-midnight time span
        if dates and day not in dates and not overnight:
            if len(dates) == 1 and not ambiguous:
                (right, word), = dates.items()
                notes.append(f"已纠正 {k} 的日期：{day} → {right}（原文“{word}”）")
                day = right
            else:
                notes.append(f"请确认 {k} 的日期 {day}：原文提到 " + "、".join(f"“{w}”={d}" for d, w in dates.items()))
        if clock and clock not in clocks and int(clock[:2]) < 12:
            pm = f"{int(clock[:2]) + 12}{clock[2:]}"
            if pm in clocks:
                notes.append(f"已纠正 {k} 的钟点：{clock} → {pm}")
                clock = pm
        fixed[k] = f"{day}T{clock}" if clock else day
    return fixed, notes


def selftest():
    ref = "2026-12-17T10:30"  # Single weekday mention

    def run(notice, start=None, end=None):
        o, n = check_time({"is_event": True, "start_time": start, "end_time": end}, notice, ref)
        return o["start_time"], o["end_time"], [x[:3] for x in n]

    for notice, start, end, want in [
        ("大后天晚上9点开会", "2026-12-19T09:00", None, ("2026-12-20T21:00", None, ["已纠正", "已纠正"])),
        ("作业本周五中午12点前交", None, "2026-12-25T12:00", (None, "2026-12-18T12:00", ["已纠正"])),
        ("1.8 下午2点考试", "2026-12-17T14:00", None, ("2027-01-08T14:00", None, ["已纠正"])),
        ("1月19日礼拜二 14:00 比赛", "2027-01-19T14:00", None, ("2027-01-19T14:00", None, [])),
        ("明天晚上11点到凌晨1点跨年", "2026-12-18T23:00", "2026-12-19T01:00", ("2026-12-18T23:00", "2026-12-19T01:00", [])),
        ("晚上8.30开会，明天", "2026-12-18T20:30", None, ("2026-12-18T20:30", None, [])),
        ("下周六、日（26、27日）考试", "2026-12-26", "2026-12-27", ("2026-12-26", "2026-12-27", ["请确认"])),   # Advisory warning only
        ("原定周五的会改到下周一", "2026-12-22", None, ("2026-12-22", None, ["请确认"])),                       # Multiple dates detected; emit warning only
        ("请今天起三天内提交", None, "2026-12-20", (None, "2026-12-20", ["请确认"])),
        ("下个月5号周二开会", "2027-01-05", None, ("2027-01-05", None, ["请确认"])),
        ("本周二开会", "2026-12-22", None, ("2026-12-22", None, ["请确认"])),                                  # Resolved date precedes anchor date
        ("后天 14:00 开会", "2026-12-19 14:00", None, ("2026-12-19T14:00", None, ["已纠正"])),
        ("请大家尽快完成", "2026-12-18", None, ("2026-12-18", None, [])),
    ]:
        got = run(notice, start, end)
        assert got == want, (notice, got, want)
    o = {"is_event": False, "start_time": None, "end_time": None}
    assert check_time(o, "明天放假", ref) == (o, [])
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description="时间校验：自测与效果统计")
    ap.add_argument("--results-dir", default=None, help="含 predictions_lora_*.jsonl 的目录")
    args = ap.parse_args()
    selftest()

    def load(p):
        return [json.loads(line) for line in open(p, encoding="utf-8")]

    print("\n在标准答案上运行（“误改”应为 0）")
    gold = {p.stem: load(p) for p in sorted((ROOT / "data").glob("*.jsonl"))}
    for name, recs in gold.items():
        res = [(r, *check_time(r["output"], r["notice_text"], r["reference_time"])) for r in recs]
        bad = [r["id"] for r, o, _ in res if o != r["output"]]
        print(f"  {name:12s} {len(recs):4d} 条  误改 {len(bad)}  仅提示 {sum(bool(n) for _, _, n in res) - len(bad)}  {bad[:5] or ''}")
    if not args.results_dir:
        return
    print("\n对 LoRA 预测的效果（真值为日程的样本，开始+结束时间都对的条数）")
    for p in sorted(Path(args.results_dir).glob("predictions_lora_*.jsonl")):
        name = p.stem.removeprefix("predictions_lora_")
        pred = {r["id"]: r["raw_output"] for r in load(p)}
        n = before = after = broke = left = warned = 0
        for r in gold[name]:
            g = r["output"]
            if not g["is_event"]:
                continue
            o = json.loads(pred[r["id"]])
            x, notes = check_time(o, r["notice_text"], r["reference_time"])
            a, b = (all(z.get(k) == g[k] for k in ("start_time", "end_time")) for z in (o, x))
            n, before, after, broke = n + 1, before + a, after + b, broke + (a and not b)
            left, warned = left + (not b), warned + (not b and any(s.startswith("请确认") for s in notes))
        print(f"  {name:12s} {before}/{n} → {after}/{n}  改坏 {broke}  仍错 {left}（其中有提示 {warned}）")


if __name__ == "__main__":
    main()
