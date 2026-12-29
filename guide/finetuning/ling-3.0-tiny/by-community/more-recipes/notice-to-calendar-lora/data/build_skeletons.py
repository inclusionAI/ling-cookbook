"""第 1 步：程序生成“基准时间 + 真值 JSON + 必须原样出现的片段(facts)”，并用规则模板渲染一版通知文本。

    python data/build_skeletons.py            # 输出 data/raw/skeletons_{train,val,test}.jsonl

模板文本是兜底版本：LLM 改写（paraphrase_llm.py）失败的样本会保留它；
不接 LLM 时也能直接用于跑通训练/评测流程（冒烟测试）。
"""
import argparse
import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import slots as S
import time_rules as T

CATEGORY_TARGETS = {
    "train": {"standard": 360, "deadline": 160, "edge": 160, "negative": 120},
    "val": {"standard": 45, "deadline": 20, "edge": 20, "negative": 15},
    # Up-weight boundary cases in the test split since the base model already handles simple notices well.
    "test": {"standard": 45, "deadline": 30, "edge": 52, "negative": 23},
}
SPLITS = {
    # Anchor date ranges are disjoint between train/val and test; cross-year cases use late 2025 vs late 2026.
    "train": dict(seed=1101, group="A", start=date(2025, 8, 25), end=date(2026, 7, 15)),
    "val": dict(seed=2202, group="A", start=date(2025, 8, 25), end=date(2026, 7, 15)),
    "test": dict(seed=3303, group="B", start=date(2026, 8, 25), end=date(2027, 7, 15)),
}
EDGE_SUBTYPES = ["cross_week", "cross_year", "change_time", "change_location", "online",
                 "fuzzy_period", "duration", "abs_weekday"]
NEG_SUBTYPES = (["chitchat", "cancel", "news", "past_recap"], [35, 30, 15, 20])
STD_KINDS = (["today", "tomorrow", "day_after", "3days", "this_week", "bare_weekday", "next_week", "abs"],
             [5, 15, 7, 3, 20, 15, 20, 15])
STD_TYPES = (["meeting", "lecture", "exam", "activity", "other"], [3, 3, 2, 3, 1.5])
NULL_OUTPUT = {"is_event": False, "title": None, "event_type": None, "start_time": None,
               "end_time": None, "location": None, "action_required": None}


class Retry(Exception):
    pass


# ---------------- Time rules ----------------

def random_ref(rng, cfg) -> datetime:
    days = (cfg["end"] - cfg["start"]).days
    d = cfg["start"] + timedelta(days=rng.randint(0, days))
    return datetime(d.year, d.month, d.day, rng.randint(7, 22), rng.randint(0, 59))


def make_when(rng, ref: datetime, kinds=STD_KINDS, time_mode="precise", end_mode="none", accept=None):
    """生成一个未来的时间表达。返回 dict(when, start, end, dur, date, kind)。"""
    for _ in range(200):
        kind = rng.choices(*kinds)[0] if isinstance(kinds, tuple) else rng.choice(kinds)
        dexpr, d = T.gen_date(ref.date(), rng, kind)
        if time_mode == "fuzzy":
            texpr, t = T.gen_fuzzy_time(rng)
            style = None
        elif time_mode == "none":
            texpr, t, style = "", None, None
        else:
            texpr, t, style = T.gen_time(rng)
        if d < ref.date() or (d == ref.date() and (t is None or datetime.combine(d, t) <= ref + timedelta(hours=1))):
            continue
        end_t, dur = None, None
        if t is not None and end_mode == "range":
            texpr, end_t = T.gen_range(texpr, t, style, rng)
            if texpr is None:
                continue
        elif t is not None and end_mode == "duration":
            dur, minutes = T.gen_duration(rng)
            end_dt = datetime.combine(d, t) + timedelta(minutes=minutes)
            if end_dt.date() != d:
                continue
            end_t = end_dt.time()
        if accept and not accept(d, kind):
            continue
        return dict(when=T.join_when(dexpr, texpr, rng), date=d, kind=kind,
                    start=T.fmt_dt(d, t) if t else T.fmt_dt(d),
                    end=T.fmt_dt(d, end_t) if end_t else None, dur=dur)
    raise Retry("no valid time expression")


# ---------------- Rendering ----------------

def _join(rng, parts):
    out = parts[0]
    for p in parts[1:]:
        out += rng.choice(["，", "，", "，", "。"]) + p
    return out


def render(rng, group, parts):
    tpl = S.TEMPLATES[group]
    body = _join(rng, [p for p in parts if p])
    tail = rng.choice(tpl["tail"])
    return rng.choice(tpl["greet"]) + body + "。" + (tail if tail else "")


def event_parts(rng, group, title, when, loc, action, dur, core_key="core"):
    tpl = S.TEMPLATES[group]
    parts = [rng.choice(tpl[core_key]).format(title=title, when=when)]
    if dur:
        parts.append(rng.choice(tpl["duration"]).format(dur=dur))
    if loc:
        parts.append(rng.choice(tpl["deadline_loc" if core_key.startswith("deadline") else "loc"]).format(loc=loc))
    if action:
        parts.append(rng.choice(tpl["action"]).format(action=action))
    return parts


def pick_action(rng, et, p=0.6):
    if rng.random() >= p:
        return None
    return rng.choice(S.ACTIONS["exam" if et == "exam" else "deadline" if et == "deadline" else "default"])


def record(category, subtype, ref, text, output, facts, slots):
    facts = [f for f in facts if f]
    return dict(category=category, subtype=subtype, reference_time=T.fmt_reference(ref),
                notice_text=text, output=output, facts=facts, slots=slots, source="template")


def event_output(title, et, start, end, loc, action):
    return {"is_event": True, "title": title, "event_type": et, "start_time": start,
            "end_time": end, "location": loc, "action_required": action}


# ---------------- Categories ----------------

def build_event(rng, cfg, subtype, ref=None, kinds=STD_KINDS, time_mode="precise", end_mode=None,
                accept=None, loc=None, et=None, category="standard"):
    ref = ref or random_ref(rng, cfg)
    et = et or rng.choices(*STD_TYPES)[0]
    title = rng.choice(S.TITLES[et])
    end_mode = end_mode or rng.choices(["range", "duration", "none"], [35, 10, 55])[0]
    w = make_when(rng, ref, kinds, time_mode, end_mode, accept)
    if loc is None and rng.random() < 0.85:
        loc = rng.choice(S.LOCATIONS)
    action = pick_action(rng, et)
    text = render(rng, cfg["group"], event_parts(rng, cfg["group"], title, w["when"], loc, action, w["dur"]))
    out = event_output(title, et, w["start"], w["end"], loc, action)
    return record(category, subtype, ref, text, out, [title, w["when"], loc, action, w["dur"]],
                  dict(title=title, when=w["when"], location=loc, action=action, duration=w["dur"]))


def build_deadline(rng, cfg):
    ref = random_ref(rng, cfg)
    title = rng.choice(S.TITLES["deadline"])
    precise = rng.random() < 0.75
    w = make_when(rng, ref, STD_KINDS, "precise" if precise else "none")
    loc = rng.choice(S.DEADLINE_LOCATIONS) if rng.random() < 0.4 else None
    action = pick_action(rng, "deadline", 0.5)
    parts = event_parts(rng, cfg["group"], title, w["when"], loc, action, None,
                        core_key="deadline" if precise else "deadline_date")
    out = event_output(title, "deadline", None, w["start"], loc, action)
    return record("deadline", "deadline" if precise else "deadline_date_only", ref,
                  render(rng, cfg["group"], parts), out, [title, w["when"], loc, action],
                  dict(title=title, when=w["when"], location=loc, action=action, deadline=True))


def build_edge(rng, cfg, subtype):
    g = cfg["group"]
    if subtype == "cross_week":
        ref = random_ref(rng, cfg)
        ref = ref + timedelta(days=(rng.choice([4, 5, 6]) - ref.weekday()) % 7)
        if ref.date() > cfg["end"]:
            ref -= timedelta(days=7)
        return build_event(rng, cfg, subtype, ref, (["next_week", "bare_weekday"], [6, 4]),
                           accept=lambda d, k: T.week_monday(d) != T.week_monday(ref.date()), category="edge")
    if subtype == "cross_year":
        y = cfg["start"].year if date(cfg["start"].year, 12, 20) >= cfg["start"] else cfg["start"].year + 1
        ref = datetime(y, 12, rng.randint(20, 31), rng.randint(7, 22), rng.randint(0, 59))
        assert cfg["start"] <= ref.date() <= cfg["end"]
        kinds = (["next_week", "abs", "abs_weekday", "bare_weekday", "tomorrow", "day_after", "3days"],
                 [4, 3, 2, 2, 1, 1, 1])
        return build_event(rng, cfg, subtype, ref, kinds, accept=lambda d, k: d.year == ref.year + 1,
                           category="edge")
    if subtype == "online":
        return build_event(rng, cfg, subtype, loc=S.online_location(rng),
                           et=rng.choice(["meeting", "lecture", "meeting"]), category="edge")
    if subtype == "fuzzy_period":
        return build_event(rng, cfg, subtype, time_mode="fuzzy", end_mode="none", category="edge")
    if subtype == "duration":
        return build_event(rng, cfg, subtype, end_mode="duration", category="edge")
    if subtype == "abs_weekday":
        return build_event(rng, cfg, subtype, kinds=["abs_weekday"], category="edge")
    if subtype == "change_time":
        ref = random_ref(rng, cfg)
        et = rng.choices(*STD_TYPES)[0]
        title = rng.choice(S.TITLES[et])
        old = make_when(rng, ref)
        new = make_when(rng, ref, end_mode=rng.choice(["none", "none", "range"]))
        if old["start"] == new["start"] or old["when"] in new["when"] or new["when"] in old["when"]:
            raise Retry("ambiguous change")
        loc = rng.choice(S.LOCATIONS) if rng.random() < 0.7 else None
        action = pick_action(rng, et, 0.4)
        parts = [rng.choice(S.TEMPLATES[g]["change_time"]).format(title=title, old=old["when"], new=new["when"])]
        if loc:
            parts.append(rng.choice(S.TEMPLATES[g]["loc"]).format(loc=loc))
        if action:
            parts.append(rng.choice(S.TEMPLATES[g]["action"]).format(action=action))
        out = event_output(title, et, new["start"], new["end"], loc, action)
        return record("edge", subtype, ref, render(rng, g, parts), out,
                      [title, old["when"], new["when"], loc, action],
                      dict(title=title, old_when=old["when"], when=new["when"], location=loc, action=action))
    if subtype == "change_location":
        ref = random_ref(rng, cfg)
        et = rng.choices(*STD_TYPES)[0]
        title = rng.choice(S.TITLES[et])
        w = make_when(rng, ref)
        old_loc, loc = rng.sample(S.LOCATIONS, 2)
        if old_loc in loc or loc in old_loc:
            raise Retry("ambiguous location")
        parts = [rng.choice(S.TEMPLATES[g]["core"]).format(title=title, when=w["when"]),
                 rng.choice(S.TEMPLATES[g]["change_loc"]).format(title=title, old_loc=old_loc, loc=loc)]
        out = event_output(title, et, w["start"], None, loc, None)
        return record("edge", subtype, ref, render(rng, g, parts), out, [title, w["when"], old_loc, loc],
                      dict(title=title, when=w["when"], old_location=old_loc, location=loc))
    raise ValueError(subtype)


def build_negative(rng, cfg, subtype):
    g = cfg["group"]
    ref = random_ref(rng, cfg)
    if subtype == "chitchat":
        text = "，".join(rng.sample(S.CHITCHAT[g], rng.choice([1, 1, 2])))
        return record("negative", subtype, ref, text, dict(NULL_OUTPUT), [], dict(topic=text))
    if subtype == "news":
        text = rng.choice(S.NEWS[g]) + rng.choice(["", "，大家可以看看", "，供参考"])
        return record("negative", subtype, ref, text, dict(NULL_OUTPUT), [], dict(topic=text))
    et = rng.choices(*STD_TYPES)[0]
    title = rng.choice(S.TITLES[et])
    if subtype == "cancel":
        w = make_when(rng, ref)
        text = render(rng, g, [rng.choice(S.TEMPLATES[g]["cancel"]).format(title=title, when=w["when"])])
        return record("negative", subtype, ref, text, dict(NULL_OUTPUT), [title, w["when"]],
                      dict(title=title, when=w["when"], cancelled=True))
    if subtype == "past_recap":
        past = rng.choice(S.PAST_WORDS)
        text = render(rng, g, [rng.choice(S.TEMPLATES[g]["past"]).format(title=title, past=past)])
        return record("negative", subtype, ref, text, dict(NULL_OUTPUT), [title, past],
                      dict(title=title, past=past))
    raise ValueError(subtype)


def build_split(name, oversample):
    cfg = SPLITS[name]
    rng = random.Random(cfg["seed"])
    recs = []
    for cat, target in CATEGORY_TARGETS[name].items():
        n = math.ceil(target * oversample)
        i = 0
        while sum(r["category"] == cat for r in recs) < n:
            try:
                if cat == "standard":
                    r = build_event(rng, cfg, "standard")
                elif cat == "deadline":
                    r = build_deadline(rng, cfg)
                elif cat == "edge":
                    r = build_edge(rng, cfg, EDGE_SUBTYPES[i % len(EDGE_SUBTYPES)])
                else:
                    r = build_negative(rng, cfg, rng.choices(*NEG_SUBTYPES)[0])
            except Retry:
                continue
            i += 1
            r["id"] = f"{name}-{len(recs):05d}"
            r["split"] = name
            recs.append(r)
    recs += build_extra_negatives(name)
    return recs


# Extra negative subtypes added with an isolated RNG seed and 'x' ID prefix to keep existing samples deterministic.
EXTRA_NEG_COUNTS = {"train": 20, "val": 3, "test": 4}   # Generation count per subtype (with margin); see minimum quotas in validate_and_split.py.
EXTRA_NEG_SUBTYPES = ["no_date", "holiday"]


def build_no_date(rng, cfg):
    p = S.NO_DATE[cfg["group"]]
    text = rng.choice(p["templates"]).format(item=rng.choice(p["items"]), task=rng.choice(p["tasks"]),
                                             loc=rng.choice(p["locs"]), who=rng.choice(p.get("who", ["同学"])))
    text = render(rng, cfg["group"], [text])
    return record("negative", "no_date", random_ref(rng, cfg), text, dict(NULL_OUTPUT), [], dict(topic=text))


def build_holiday(rng, cfg):
    fest, m1, d1, m2, d2 = rng.choice(S.HOLIDAYS)
    when = f"{m1}月{d1}日至{d2}日" if m1 == m2 else f"{m1}月{d1}日至{m2}月{d2}日"
    n = (date(2001, m2, d2) - date(2001, m1, d1)).days + 1
    text = rng.choice(S.HOLIDAY_TEMPLATES[cfg["group"]]).format(fest=fest, when=when, n=n)
    text = render(rng, cfg["group"], [text])
    return record("negative", "holiday", random_ref(rng, cfg), text, dict(NULL_OUTPUT), [fest, when],
                  dict(fest=fest, when=when, days=n))


def build_extra_negatives(name):
    cfg = SPLITS[name]
    rng = random.Random(cfg["seed"] * 7 + 1)
    out = []
    for sub in EXTRA_NEG_SUBTYPES:
        for _ in range(EXTRA_NEG_COUNTS[name]):
            r = build_no_date(rng, cfg) if sub == "no_date" else build_holiday(rng, cfg)
            r["id"] = f"{name}-x{len(out):04d}"
            r["split"] = name
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "raw"))
    ap.add_argument("--oversample", type=float, default=1.15, help="多生成一些，留给校验/去重淘汰")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        recs = build_split(name, args.oversample)
        with open(out / f"skeletons_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(recs)} skeletons -> {out / f'skeletons_{name}.jsonl'}")


if __name__ == "__main__":
    main()
