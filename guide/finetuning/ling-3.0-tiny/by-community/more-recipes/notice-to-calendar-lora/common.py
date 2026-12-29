"""data / train / eval 共用的 schema、prompt 与输出校验。

修改 SYS_PROMPT 或 KEYS 后，必须重新生成数据并重新评测 Base，保证三处一致。
"""
import json
import re
from datetime import datetime

KEYS = ["is_event", "title", "event_type", "start_time", "end_time", "location", "action_required"]
EVENT_TYPES = ["meeting", "deadline", "lecture", "exam", "activity", "other"]
DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2})?$")

SYS_PROMPT = """你是日程信息抽取助手。根据基准时间和通知文本，只输出一个 JSON 对象，不要任何解释或代码块。
键固定为：is_event, title, event_type, start_time, end_time, location, action_required。
规则：
1. 闲聊、转发新闻、放假通知、没有任何具体日期的事务通知、已取消或已结束的活动：is_event 为 false，其余字段全部为 null。
2. event_type 取值：meeting（班会/组会/例会等会议）、deadline（截止提交类）、lecture（讲座/报告/分享会）、exam（考试/测验/答辩）、activity（文体/社团/志愿/比赛）、other（其他日程）。
3. 时间格式 YYYY-MM-DDTHH:MM；只有日期或只说上午/下午/晚上时用 YYYY-MM-DD；未提及为 null。截止类把截止时间写入 end_time，start_time 为 null。给出时长时 end_time = start_time + 时长。
4. 一周为周一至周日。“本周X”指本自然周的周X；“下周X”指下一个自然周的周X；单说“周X”指当天或之后最近的周X；没写年份的日期取基准时间之后最近的那天。
5. 时间或地点有变更时，只输出变更后的值。
6. title 用通知中的事件名称；location（含线上会议号）和 action_required 原文未提及必须为 null，不得编造。"""


# Starting in run3, attach a deterministic 2-week date lookup table to turn weekday arithmetic into table lookup.
# Run2 error analysis showed remaining LoRA errors were +/-1 or +/-7 day relative weekday offsets.
# The lookup table is deterministically derived from reference_time without introducing external knowledge.
# CALENDAR_STYLE controls the date table format and must match the trained adapter:
# none  = no calendar attached (run2)
# grid  = compact two-week row format (run3, v1.0 adapter)
# table = one explicit alias-to-ISO-date mapping per line (run4, v1.1 adapter, default)
CALENDAR_STYLES = ("none", "grid", "table")
CALENDAR_STYLE = "table"
_WD = "一二三四五六日"


def build_calendar(reference_time: str) -> str:
    """例：本周 一09-01 二09-02(今天) … 日09-07；下周 一09-08 … 日09-14。年份与基准日不同的日期写完整年份。"""
    from datetime import date, timedelta
    ref = date.fromisoformat(reference_time[:10])
    monday = ref - timedelta(days=ref.weekday())

    def fmt(d):
        s = d.strftime("%m-%d") if d.year == ref.year else d.isoformat()
        return f"{_WD[d.weekday()]}{s}" + ("(今天)" if d == ref else "")

    weeks = [" ".join(fmt(monday + timedelta(days=w * 7 + i)) for i in range(7)) for w in (0, 1)]
    return f"本周 {weeks[0]}；下周 {weeks[1]}"


def build_date_table(reference_time: str) -> str:
    """本周 + 下周共 14 行，每行“说法/说法=YYYY-MM-DD”，规则与 SYS_PROMPT 第 4 条一致。

    run3 的验证集错误多是取到相邻一格，或把“大后天”“这周六”对错行。这里让说法直接对应日期：
    单说“周X”只挂在当天或之后最近的那一行；日期写完整年份，模型照抄即可。
    """
    from datetime import date, timedelta
    ref = date.fromisoformat(reference_time[:10])
    monday = ref - timedelta(days=ref.weekday())
    near = {0: "今天", 1: "明天", 2: "后天", 3: "大后天"}
    lines = []
    for i in range(14):
        d = monday + timedelta(days=i)
        delta = (d - ref).days
        names = [("本周" if i < 7 else "下周") + _WD[i % 7]]
        if 0 <= delta < 7:
            names.append("周" + _WD[i % 7])
        if delta in near:
            names.append(near[delta])
        lines.append("/".join(names) + "=" + d.isoformat())
    return "\n".join(lines)


def build_user_text(reference_time: str, notice_text: str, calendar=None) -> str:
    """calendar 取 CALENDAR_STYLES 之一；None 表示用模块默认值 CALENDAR_STYLE。"""
    style = CALENDAR_STYLE if calendar is None else calendar
    if style not in CALENDAR_STYLES:
        raise ValueError(f"unknown calendar style: {style!r}")
    cal = {"none": lambda: "", "grid": lambda: f"calendar: {build_calendar(reference_time)}\n",
           "table": lambda: f"calendar:\n{build_date_table(reference_time)}\n"}[style]()
    return f"reference_time: {reference_time}\n{cal}notice_text: {notice_text}"


def to_target(output: dict) -> str:
    """训练目标字符串：固定键顺序、不转义中文。"""
    return json.dumps({k: output[k] for k in KEYS}, ensure_ascii=False)


def _parse_dt(v: str):
    return datetime.strptime(v, "%Y-%m-%dT%H:%M") if "T" in v else datetime.strptime(v, "%Y-%m-%d")


def validate_output(obj) -> list:
    """返回错误列表；空列表表示符合 schema 与标注约定。真值和模型输出都可以用它检查。"""
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    errs = []
    if set(obj) != set(KEYS):
        errs.append(f"keys mismatch: {sorted(set(obj) ^ set(KEYS))}")
    is_event = obj.get("is_event")
    if not isinstance(is_event, bool):
        errs.append("is_event must be bool")
        return errs
    if is_event is False:
        errs += [f"{k} must be null when is_event=false" for k in KEYS[1:] if obj.get(k) is not None]
        return errs

    if obj.get("event_type") not in EVENT_TYPES:
        errs.append(f"bad event_type: {obj.get('event_type')!r}")
    for k in ("title", "location", "action_required"):
        v = obj.get(k)
        if v is not None and (not isinstance(v, str) or not v.strip()):
            errs.append(f"{k} must be null or non-empty string")
    if obj.get("title") is None:
        errs.append("title must not be null when is_event=true")

    parsed = {}
    for k in ("start_time", "end_time"):
        v = obj.get(k)
        if v is None:
            continue
        if not isinstance(v, str) or not DT_RE.match(v):
            errs.append(f"{k} bad format: {v!r}")
            continue
        try:
            parsed[k] = _parse_dt(v)
        except ValueError:
            errs.append(f"{k} invalid date: {v!r}")
    if "start_time" in parsed and "end_time" in parsed and parsed["end_time"] < parsed["start_time"]:
        errs.append("end_time earlier than start_time")
    if obj.get("event_type") == "deadline" and obj.get("start_time") is not None:
        errs.append("deadline must have start_time=null")
    if obj.get("start_time") is None and obj.get("end_time") is None:
        errs.append("event without any time")
    return errs
