"""一致性校验：生成、LLM 改写、最终切分三个环节共用。"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import validate_output  # noqa: E402

TIME_PAT = re.compile(
    r"(\d{1,2}[:：]\d{2}|\d{1,2}点|[一两二三四五六七八九十]{1,3}点|今天|明天|后天|今晚|明早|昨天|前天"
    r"|[周星期礼拜]{1,2}[一二三四五六日天]|\d{1,2}月\d{1,2}[日号]|\d{1,2}\.\d{1,2}|下周|本周|这周|上午|下午|晚上|中午|早上)"
)
LOC_PAT = re.compile(r"(楼|教室|会议室|报告厅|礼堂|体育馆|操场|食堂|机房|腾讯会议|飞书|钉钉|[Zz]oom|线上|线下|办公室|系统)")
ACTION_PAT = re.compile(r"(提前|准时|按时|记得|核对|检查|确认|带上|带好|携带|报名|准备|签到|填写|自备|穿好|穿上|到场|参加)")

# Cancellation and recap notices naturally contain dates/venues, so skip extra-entity leakage checks.
SKIP_LEAK = {"cancel", "past_recap", "holiday"}
NO_TIME_ALLOWED = {"chitchat", "news", "no_date"}   # no_date administrative notices must not contain concrete dates or clock times.


def _strip_facts(text: str, facts) -> str:
    for f in sorted(facts, key=len, reverse=True):
        text = text.replace(f, "■")
    return text


def check_record(rec: dict) -> list:
    """返回问题列表；空列表表示通过。rec 需含 notice_text / output / facts / subtype。"""
    errs = [f"schema: {e}" for e in validate_output(rec["output"])]
    text = rec.get("notice_text") or ""
    if not text.strip():
        return errs + ["empty notice_text"]
    for f in rec.get("facts", []):
        if f not in text:
            errs.append(f"fact missing: {f!r}")
    sub = rec["subtype"]
    if sub in ("deadline", "deadline_date_only") and not re.search(r"(截止|之前|前|为止|提交|上交|交到|交至|收齐|上传)", text):
        errs.append("deadline text has no deadline cue (截止/前/提交...)")
    if sub == "deadline_date_only":
        when = rec["slots"]["when"]
        if re.search(re.escape(when) + r"\s*(之)?前", text):
            errs.append("date-only deadline written as 'X前' (ambiguous); must use 'X截止'")
    if sub in NO_TIME_ALLOWED:
        m = TIME_PAT.search(text)
        if m:
            errs.append(f"negative contains time word: {m.group(0)!r}")
    elif sub not in SKIP_LEAK:
        rest = _strip_facts(text, rec.get("facts", []))
        m = TIME_PAT.search(rest)
        if m:
            errs.append(f"extra time expression outside facts: {m.group(0)!r}")
        m = LOC_PAT.search(rest)  # All ground-truth venues were masked out, so any remaining venue token indicates hallucination.
        if m:
            errs.append(f"extra location word outside facts: {m.group(0)!r}")
        m = ACTION_PAT.search(rest)  # Likewise, any remaining action-requirement keywords after masking ground-truth facts were added during paraphrasing.
        if m:
            errs.append(f"extra action word outside facts: {m.group(0)!r}")
    return errs
