"""相对时间表达的生成与求解。

生成器负责“写出一个中文时间表达 + 它对应的绝对日期/时刻”；
resolve_* 是按消歧约定独立实现的求解器，生成器每次都用它们交叉校验，
保证真值 100% 符合约定。约定见 recipe 文档「消歧约定」一节，也写在 common.SYS_PROMPT 里。
"""
import random
from datetime import date, datetime, time, timedelta

WD_CHARS = "一二三四五六日"
HOUR_CN = {1: "一", 2: "两", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八",
           9: "九", 10: "十", 11: "十一", 12: "十二"}


def weekday_cn(d) -> str:
    return "周" + WD_CHARS[d.weekday()]


def fmt_reference(dt: datetime) -> str:
    return f"{dt:%Y-%m-%dT%H:%M} {weekday_cn(dt)}"


def fmt_dt(d: date, t: time = None) -> str:
    return f"{d:%Y-%m-%d}" if t is None else f"{d:%Y-%m-%d}T{t:%H:%M}"


# ---------------- Deterministic date/time disambiguation solver ----------------

def week_monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def resolve_this_week(ref: date, wd: int) -> date:
    """本周X / 这周X：基准日所在自然周（周一至周日）的周X。"""
    return week_monday(ref) + timedelta(days=wd)


def resolve_bare_weekday(ref: date, wd: int) -> date:
    """单说周X：当天或之后最近的周X。"""
    return ref + timedelta(days=(wd - ref.weekday()) % 7)


def resolve_next_week(ref: date, wd: int) -> date:
    """下周X：下一个自然周的周X。"""
    return week_monday(ref) + timedelta(days=7 + wd)


def resolve_month_day(ref: date, m: int, d: int) -> date:
    """没写年份的 M月D日：基准日当天或之后最近的该日期。"""
    y = ref.year
    while True:
        try:
            c = date(y, m, d)
        except ValueError:
            y += 1
            continue
        if c >= ref:
            return c
        y += 1


# ---------------- Date expressions ----------------

DATE_KINDS = ["today", "tomorrow", "day_after", "3days", "this_week", "bare_weekday",
              "next_week", "abs", "abs_weekday"]


def _wd_word(wd: int, rng: random.Random) -> str:
    prefix = rng.choice(["周", "周", "星期", "礼拜"])
    ch = WD_CHARS[wd]
    if wd == 6:
        ch = rng.choice(["日", "天"]) if prefix != "周" else rng.choice(["日", "日", "天"])
    return prefix + ch


def gen_date(ref: date, rng: random.Random, kind: str):
    """返回 (表达, 绝对日期)。"""
    if kind == "today":
        return "今天", ref
    if kind == "tomorrow":
        return "明天", ref + timedelta(days=1)
    if kind == "day_after":
        return "后天", ref + timedelta(days=2)
    if kind == "3days":
        return "大后天", ref + timedelta(days=3)
    if kind == "this_week":
        wd = rng.randint(ref.weekday(), 6)
        prefix = rng.choice(["本周", "这周", "本星期"])
        ch = rng.choice(["日", "天"]) if (wd == 6 and prefix == "本星期") else WD_CHARS[wd]
        d = resolve_this_week(ref, wd)
        assert d == resolve_bare_weekday(ref, wd)  # Only generate upcoming weekdays within the current week so conventions agree.
        return prefix + ch, d
    if kind == "bare_weekday":
        wd = rng.choice([w for w in range(7) if w != ref.weekday()])  # Avoid ambiguous same-day phrasing.
        return _wd_word(wd, rng), resolve_bare_weekday(ref, wd)
    if kind == "next_week":
        wd = rng.randint(0, 6)
        prefix = rng.choice(["下周", "下周", "下星期", "下个星期", "下礼拜"])
        ch = WD_CHARS[wd]
        if wd == 6:
            ch = rng.choice(["日", "天"]) if prefix != "下周" else rng.choice(["日", "日", "天"])
        return prefix + ch, resolve_next_week(ref, wd)
    if kind in ("abs", "abs_weekday"):
        target = ref + timedelta(days=rng.randint(1, 40))
        m, d = target.month, target.day
        fmts = ["{m}月{d}日", "{m}月{d}号"] + (["{m}.{d}"] if kind == "abs" else [])
        expr = rng.choice(fmts).format(m=m, d=d)
        if kind == "abs_weekday":
            expr += rng.choice(["（{w}）", "({w})", "{w}", " {w}"]).format(w=_wd_word(target.weekday(), rng))
        assert resolve_month_day(ref, m, d) == target
        return expr, target
    raise ValueError(kind)


# ---------------- Clock-time expressions ----------------

PERIOD_HOURS = {"morning": (8, 11), "noon": (12, 12), "afternoon": (13, 17), "evening": (18, 21)}
FUZZY_WORDS = {"morning": ["上午"], "noon": ["中午"], "afternoon": ["下午"], "evening": ["晚上"]}


def _period_of(h: int) -> str:
    if h < 12:
        return "morning"
    if h == 12:
        return "noon"
    return "afternoon" if h < 18 else "evening"


def _period_word(period: str, h: int, rng) -> str:
    if period == "morning":
        return rng.choice(["上午", "上午", "早上"]) if h <= 9 else "上午"
    if period == "noon":
        return "中午"
    if period == "afternoon":
        return "下午"
    return rng.choice(["晚上", "晚上", "晚"])


def _hour12(h: int) -> int:
    return h if h <= 12 else h - 12


def _cn_clock(t: time, rng, with_period=True, cn_num=None) -> str:
    h12 = _hour12(t.hour)
    use_cn = rng.random() < 0.35 if cn_num is None else cn_num
    s = (_period_word(_period_of(t.hour), t.hour, rng) if with_period else "")
    s += (HOUR_CN[h12] if use_cn else str(h12)) + "点"
    if t.minute == 30:
        s += rng.choice(["半", "半", "30", "30分"])
    elif t.minute:
        s += f"{t.minute}分"
    return s


def _24h_clock(t: time, rng) -> str:
    return rng.choice(["{H}:{M:02d}", "{H:02d}:{M:02d}", "{H}:{M:02d}"]).format(H=t.hour, M=t.minute)


def gen_time(rng: random.Random, period: str = None):
    """精确时刻。返回 (表达, time, 风格)。风格 cn 如“下午3点半”，24h 如“15:30”。"""
    period = period or rng.choices(list(PERIOD_HOURS), weights=[3, 1, 4, 3])[0]
    lo, hi = PERIOD_HOURS[period]
    h = rng.randint(lo, hi)
    minute = rng.choices([0, 30, 15, 45], weights=[6, 3, 0.5, 0.5])[0]
    t = time(h, minute)
    if minute in (15, 45) or rng.random() < 0.3:
        return _24h_clock(t, rng), t, "24h"
    return _cn_clock(t, rng), t, "cn"


def gen_fuzzy_time(rng: random.Random):
    """只有时段、没有钟点：真值只输出日期。"""
    period = rng.choice(list(FUZZY_WORDS))
    return rng.choice(FUZZY_WORDS[period]), None


def gen_range(start_expr: str, start_t: time, style: str, rng: random.Random):
    """在开始时刻后接结束时刻，如“下午3点到5点”“15:00-17:00”。返回 (表达, 结束 time)。"""
    for _ in range(10):
        minutes = rng.choice([60, 90, 120, 60, 120])
        end_dt = datetime.combine(date(2000, 1, 1), start_t) + timedelta(minutes=minutes)
        if end_dt.day == 1 and end_dt.hour <= 22:
            break
    else:
        return None, None
    end_t = end_dt.time()
    if style == "24h":
        sep = rng.choice(["-", "-", "~", "至", "到"])
        return f"{start_expr}{sep}{_24h_clock(end_t, rng)}", end_t
    same_period = _period_of(end_t.hour) == _period_of(start_t.hour)
    sep = rng.choice(["到", "到", "至", "-"])
    return f"{start_expr}{sep}{_cn_clock(end_t, rng, with_period=not same_period)}", end_t


DURATIONS = {30: ["半小时", "半个小时", "30分钟"], 45: ["45分钟"], 60: ["一个小时", "1小时", "一小时"],
             90: ["一个半小时", "90分钟", "1个半小时"], 120: ["两个小时", "2小时", "两小时"]}


def gen_duration(rng: random.Random):
    minutes = rng.choices(list(DURATIONS), weights=[2, 1, 4, 2, 3])[0]
    return rng.choice(DURATIONS[minutes]), minutes


def join_when(date_expr: str, time_expr: str, rng) -> str:
    if not time_expr:
        return date_expr
    return date_expr + rng.choice(["", "", "", " "]) + time_expr
