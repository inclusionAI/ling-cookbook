"""run4：追加训练样本，以及两个只考日期推算的评测集。不改动已有的 train / val / test。

    python data/build_run4.py      # 输出 data/train_extra.jsonl、val_dates.jsonl、test_dates.jsonl

- train_extra（240 条）：run3 的验证集错误集中在“大后天”“这周X”“下周X”等说法，而训练集里“大后天”只有 26 条。
  这里按说法 × 星期几做均衡，另加“具体流程另行通知”（仍是日程）与“时间另行通知”（非日程）的对照样本。
- val_dates（140 条）：每种说法 20 条，用来判定是否采用 run4（原 val 里带时间的只有 85 条，偏少）。
- test_dates（140 条）：同样的构成，但用 test 的 B 组模板和日期区间，只在判定采用之后跑一次。
三个文件都由规则模板渲染，不经过 LLM；真值由 time_rules 的求解器给出。
"""
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import build_skeletons as B  # noqa: E402
import slots as S  # noqa: E402
from checks import check_record  # noqa: E402
from validate_and_split import FIELDS, jaccard, ngrams  # noqa: E402

KINDS = ["tomorrow", "day_after", "3days", "this_week", "bare_weekday", "next_week", "abs"]
TRAIN_KINDS = {"tomorrow": 10, "day_after": 25, "3days": 35, "this_week": 35, "bare_weekday": 35, "next_week": 35, "abs": 5}
NEAR_DUP = 0.8

# Fixed date with pending details remains a schedule; pending date is non-schedule. Avoid wording from infer.py demos.
DETAIL_TBD = ["具体流程另行通知", "座位安排另行通知", "分组名单稍后公布", "详细安排另行通知", "其他细节等通知"]
DATE_TBD = ["{title}的时间和地点另行通知，请留意群消息", "{title}什么时候开还没定，定了再告诉大家",
            "{title}的具体日期待定，等后续通知", "{title}延期，新的时间另行通知", "{title}暂缓，何时恢复等学院通知"]


def ref_on_weekday(rng, cfg, wd):
    """随机基准时间，但星期几固定，保证周一到周日均匀。"""
    ref = B.random_ref(rng, cfg)
    ref += timedelta(days=(wd - ref.weekday()) % 7)
    return ref - timedelta(days=7) if ref.date() > cfg["end"] else ref


def date_event(rng, cfg, kind, wd):
    ref = ref_on_weekday(rng, cfg, wd)
    r = B.build_event(rng, cfg, "date_focus", ref, kinds=[kind], category="edge")
    r["kind"] = kind
    return r


def fuzzy_event(rng, cfg, wd):
    """只说时段、不说钟点（含“中午”）→ 只输出日期。"""
    r = B.build_event(rng, cfg, "fuzzy_period", ref_on_weekday(rng, cfg, wd), time_mode="fuzzy", end_mode="none",
                      category="edge")
    r["kind"] = "fuzzy"
    return r


def detail_tbd(rng, cfg, wd):
    r = B.build_event(rng, cfg, "detail_tbd", ref_on_weekday(rng, cfg, wd), end_mode="none", category="edge",
                      time_mode=rng.choice(["precise", "fuzzy"]))
    tail = rng.choice(DETAIL_TBD)
    r["notice_text"] = r["notice_text"].rstrip("。") + "，" + tail + "。"
    r["kind"] = "detail_tbd"
    return r


def date_tbd(rng, cfg, wd):
    title = rng.choice(S.TITLES[rng.choices(*B.STD_TYPES)[0]])
    text = B.render(rng, cfg["group"], [rng.choice(DATE_TBD).format(title=title)])
    r = B.record("negative", "no_date", ref_on_weekday(rng, cfg, wd), text, dict(B.NULL_OUTPUT), [title], dict(title=title))
    r["kind"] = "date_tbd"
    return r


def collect(rng, jobs, prefix, avoid):
    """jobs: [(builder, n)]。校验不过、或与 avoid / 本文件已有文本近重复的重新生成。"""
    out, grams = [], list(avoid)
    for make, n in jobs:
        got = tries = 0
        while got < n:
            tries += 1
            assert tries < 400 * n, f"{prefix}: 生成不出足够的样本"
            try:
                r = make(got % 7)
            except B.Retry:
                continue
            g = ngrams(r["notice_text"])
            if check_record(r) or any(jaccard(g, h) >= NEAR_DUP for h in grams):
                continue
            r["id"] = f"{prefix}-{len(out):04d}"
            grams.append(g)
            out.append(r)
            got += 1
    return out, grams


def load_grams(*names):
    return [ngrams(json.loads(l)["notice_text"]) for n in names for l in open(HERE / n, encoding="utf-8")]


def dates_jobs(rng, cfg):
    return [((lambda wd, k=k: date_event(rng, cfg, k, wd)), 20) for k in KINDS]


def main():
    evals = load_grams("val.jsonl", "test.jsonl", "test_real.jsonl")
    train = load_grams("train.jsonl")

    rng, cfg = random.Random(6606), B.SPLITS["test"]
    test_dates, g_test = collect(rng, dates_jobs(rng, cfg), "test-d", evals + train)

    rng, cfg = random.Random(5505), B.SPLITS["val"]
    val_dates, g_val = collect(rng, dates_jobs(rng, cfg), "val-d", evals + train)

    rng, cfg = random.Random(4404), B.SPLITS["train"]
    jobs = [((lambda wd, k=k: date_event(rng, cfg, k, wd)), n) for k, n in TRAIN_KINDS.items()]
    jobs += [((lambda wd: fuzzy_event(rng, cfg, wd)), 20), ((lambda wd: detail_tbd(rng, cfg, wd)), 20),
             ((lambda wd: date_tbd(rng, cfg, wd)), 20)]
    extra, _ = collect(rng, jobs, "train-r4", g_test + g_val)   # Deduplicate against both evaluation splits

    for name, recs in [("train_extra", extra), ("val_dates", val_dates), ("test_dates", test_dates)]:
        with open(HERE / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in recs:
                f.write(json.dumps({**{k: r[k] for k in FIELDS}, "kind": r["kind"]}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(recs)}")


if __name__ == "__main__":
    main()
