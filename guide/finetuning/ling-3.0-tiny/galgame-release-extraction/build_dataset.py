"""Build the public corpus using original fictional announcements and fixed groups."""
import argparse
from datetime import date, timedelta
from pathlib import Path
import random

from score import compact, validate

COUNTS = {"train": 500, "dev": 60, "test-id": 60, "test-hard": 60}
PUBLISHED = "2026-11-10"
KINDS = ("announced", "delayed", "unchanged", "tbd", "multi", "negative", "review",
         "month", "season", "delay-tbd")
PLATFORMS = ("Steam", "Switch", "PS5", "DLsite", "Windows")
CN_NAMES = "潮汐 冰灯 远岬 白塔 流萤 星盐 枫夜 云钟 暖雨 风琴 银芒 小屿 雨庭 青岸 纸月 折光 雾岛 暮色 旅鸦 花砂 森窗 织夜 夕港 冬灯".split()
CN_TAIL = "旧信 未名曲 留声机 莉拉笔记 第四扇门 雨夜书 雪线日记 倒影手稿 海风来信 流光地图 归途车票 蓝莓诗 早班列车 岛屿时钟 鸟群纪事 拾荒录 长街约定 海盐旧梦 时光胶卷 空白篇".split()
JP_NAMES = "翠灯 星砂 夕窓 雨庭 銀岸 雪凪 白礁 風鈴 月鴎 夜渡 霧鐘 藤窓 遠港 氷岬 夜桜 星屑 夏磯 花影 紙月 晴浜 冬灯 青庭 夕凪 木陰".split()
JP_TAIL = "手帳 便り 星図 切符 日録 音叉 絵葉書 誓い 光景 一頁 回想 旋律 置き手紙 航路 面影 時刻表 休日 手紙 夜想曲 薄明".split()
SEASON = {"cn": ("春季", "夏季", "秋季", "冬季"),
          "jp": ("春", "夏", "秋", "冬")}
DATE_LABELS = {
    "train": {
        "cn": (
            "宣布：{scope}正式发售日定为{new}。",
            "原定{old}发售的{scope}延期至{new}。",
            "{scope}仍按计划在{new}发售。",
            "{scope}正式发售日期尚未公布。",
            "{scope}计划在{month}发售，具体日期另行公布。",
            "{scope}预计于{season}发售。",
            "{scope}原定{old}发售，现确认延期，新的日期待定。",
        ),
        "jp": (
            "{scope}の発売日は{new}に決定しました。",
            "{scope}の発売日を{old}から{new}に延期いたします。",
            "{scope}は予定通り{new}に発売いたします。",
            "{scope}の発売日は未定です。",
            "{scope}は{month}発売予定。日付は後日発表します。",
            "{scope}は{season}に発売予定です。",
            "{scope}の{old}発売は延期となり、新しい発売日は未定です。",
        ),
    },
    "dev": {
        "cn": (
            "我们确认{scope}将在{new}推出正式版。",
            "{scope}希望从{old}改期到{new}，本次确定延期。",
            "{scope}在{new}的发售安排维持不变。",
            "{scope}当前无确定的发售日期。",
            "目前{scope}的正式上市窗口为{month}。",
            "公布{scope}的上市窗口为{season}。",
            "{scope}不能在{old}上市，具体发售日待公布。",
        ),
        "jp": (
            "{scope}の正式リリースを{new}に行います。",
            "{scope}は当初の{old}に間に合わず、{new}に発売します。",
            "{scope}の発売日は{new}から変更ありません。",
            "{scope}について、発売する日程はまだ決まっていません。",
            "{scope}の発売月は{month}です。",
            "{scope}の発売時期は{season}を予定しています。",
            "{scope}は{old}から延期します。新しい日取りは調整中です。",
        ),
    },
    "test-id": {
        "cn": (
            "现公布{scope}的发售日是{new}。",
            "关于{scope}，{old}的发售时间改到{new}。",
            "{scope}的{new}发售计划继续执行。",
            "{scope}的发售日期还未确定。",
            "{scope}确定在{month}正式发售。",
            "{scope}的发售窗口定在{season}。",
            "{scope}从{old}推迟，改期后的日期暂未确定。",
        ),
        "jp": (
            "{scope}は{new}にリリースされます。",
            "{scope}の旧発売日は{old}でしたが、{new}へ変更します。",
            "{scope}は{new}の予定に沿って発売します。",
            "{scope}の発売スケジュールは現在未定となっています。",
            "{scope}のリリースは{month}を見込んでいます。",
            "{scope}は{season}のリリースを見込んでいます。",
            "{scope}は{old}の発売を見送ります。次の発売日は調整中です。",
        ),
    },
    "test-hard": {
        "cn": (
            "预约已经开启，实际到手要等{new}，这里说的是{scope}正式发售。",
            "{scope}原先写的{old}已撤下，新的正式发售日为{new}。",
            "延期安排没有涉及{scope}，它依旧在{new}发售。",
            "即使看到了其他语言版的日期，{scope}开卖时间仍待定。",
            "此处月份{month}说的是{scope}发售窗口，日号还要等通知。",
            "日程目前只确定{scope}将在{season}发售。",
            "{scope}原定{old}已无法按期发售，工作室未给新日期。",
        ),
        "jp": (
            "予約開始日とお間違いなく。{scope}の正式発売は{new}です。",
            "{old}と掲載していた{scope}ですが、発売日を{new}に改めます。",
            "今回の変更は{scope}に適用されず、従来通り{new}に発売となります。",
            "他言語の発売日とは別に、{scope}の日取りは公表していません。",
            "{scope}は{month}の発売で、具体的な日付は続報でお伝えします。",
            "正式な日付はこれからですが、{scope}は{season}の発売を想定しています。",
            "告知にあった{old}での{scope}発売はできなくなり、変更先は未発表です。",
        ),
    },
}
ORDER = ("announced", "delayed", "unchanged", "tbd", "month", "season", "delay-tbd")
INTRO = {
    "train": ("发行消息", "発売のお知らせ"),
    "dev": ("发行部门通知", "制作チームより"),
    "test-id": ("本周发行更新", "今週の発売情報"),
    "test-hard": ("咨询较多的发行事项", "お問い合わせの多い件について"),
}
NEGATIVE = {
    "train": ("新 PV {date} 上线并抽送签名卡，游戏发售信息等后续通知。",
              "新PVを{date}に公開し、サイン色紙を抽選で贈呈します。"),
    "dev": ("试玩版 {date} 开放下载，另有预约特典介绍。",
            "体験版は{date}からダウンロードできます。予約特典も紹介します。"),
    "test-id": ("{date} 举办宣传直播，直播当日预约开始。", "{date}に配信番組を行い、当日から予約を開始します。"),
    "test-hard": ("限定版周边在{date}发货，原画册预计当周寄出。本条只谈周边。",
                  "グッズの発送は{date}予定です。ゲームの発売日をお知らせする投稿ではありません。"),
}
REVIEW = {
    "train": ("各平台发售时间详见附图，请查看图片。", "各機種の発売日程は添付画像をご覧ください。"),
    "dev": ("各语言版本的正式上市日写在海报里。", "言語版別の発売日はポスターに記載されています。"),
    "test-id": ("正式发售安排见第二张图，正文仅转发该海报。", "正式発売の予定は二枚目の画像を参照してください。"),
    "test-hard": ("{date} 是宣传直播时间。各版本发售日已写在附图里。",
                  "{date}は宣伝配信の日です。各バージョンの発売日は添付画像にまとめました。"),
}


def human_date(value):
    return f"{value.year}年{value.month}月{value.day}日"


def make_event(rng, split, lang, name, kind, scope_kind):
    old = date(2026, 11, 20) + timedelta(days=rng.randrange(230))
    new = old + timedelta(days=rng.randrange(8, 150))
    season_num = rng.randrange(4)
    season = ("spring", "summer", "autumn", "winter")[season_num]
    cn = lang == "cn"
    fields = dict(platform=None, region=None, language=None, edition=None)
    if scope_kind == "platform":
        fields["platform"] = rng.choice(PLATFORMS)
        scope = fields["platform"] + (" 版" if cn else "版")
    elif scope_kind == "region":
        fields.update(region="JP", edition="physical")
        scope = "日本地区实体版" if cn else "日本国内パッケージ版"
    else:
        language, i = scope_kind
        fields["language"] = language
        scope = (("简体中文版", "繁体中文版", "英文版", "日语版") if cn else
                 ("簡体字中国語版", "繁体字中国語版", "英語版", "日本語版"))[i]
    values = {
        "scope": scope, "old": human_date(old), "new": human_date(new),
        "month": f"{new.year}年{new.month}月", "season": f"{new.year}年{SEASON[lang][season_num]}",
    }
    template = DATE_LABELS[split][lang][ORDER.index(kind)]
    clause = template.format(**values)
    retained = new.isoformat()
    precision = "day"
    if kind in ("tbd", "delay-tbd"):
        retained, precision = None, "unknown"
    elif kind == "month":
        retained, precision = new.isoformat()[:7], "month"
    elif kind == "season":
        retained, precision = f"{new.year}-{season}", "season"
    state = {"month": "announced", "season": "announced", "delay-tbd": "delayed"}.get(kind, kind)
    event = dict(game=name, **fields, state=state,
                 old_date=old.isoformat() if kind in ("delayed", "delay-tbd") else None,
                 date=retained, precision=precision, evidence=clause)
    return clause, event


def build(seed=42):
    rng = random.Random(seed)
    pools = {
        "cn": [a+b for a in CN_NAMES for b in CN_TAIL],
        "jp": [a+"の"+b for a in JP_NAMES for b in JP_TAIL],
    }
    for pool in pools.values():
        rng.shuffle(pool)
    splits = {}
    for split, count in COUNTS.items():
        rows = []
        for n in range(count):
            kind = KINDS[n % len(KINDS)]
            lang = "cn" if (n // len(KINDS) + n) % 2 == 0 else "jp"
            loc = int(lang == "jp")
            name = pools[lang].pop()
            title = f"《{name}》" if loc == 0 else f"『{name}』"
            date_hint = human_date(date(2026, 11, 15) + timedelta(days=rng.randrange(240)))
            header = title + INTRO[split][loc] + "\n"
            if kind in ("negative", "review"):
                form = NEGATIVE if kind == "negative" else REVIEW
                text = header + form[split][loc].format(date=date_hint)
                answer = {"status": "no_release_event" if kind == "negative" else "needs_review", "events": []}
            else:
                languages = ("zh-Hans", "zh-Hant", "en", "ja")
                lang_index = rng.randrange(len(languages))
                lang_scope = (languages[lang_index], lang_index)
                if kind == "multi":
                    layout = rng.choice((("delayed", "tbd"), ("announced", "unchanged"),
                                         ("delay-tbd", "announced"), ("unchanged", "month")))
                    scopes = ("platform", rng.choice(("region", lang_scope)))
                    parts = [make_event(rng, split, lang, name, k, s) for k, s in zip(layout, scopes)]
                    if n % 3 == 0:
                        parts.reverse()
                else:
                    parts = [make_event(rng, split, lang, name, kind,
                                        rng.choice(("platform", "region", lang_scope)))]
                clauses, events = zip(*parts)
                distraction = ""
                if split == "test-hard" or n % 4 == 0:
                    distraction = (f"另有体验版在{date_hint}公开。\n" if loc == 0 else
                                   f"体験版の公開日は{date_hint}です。\n")
                text = header + distraction + "\n".join(clauses)
                answer = {"status": "extracted", "events": list(events)}
            rows.append({"id": f"{split}-{n+1:04d}", "published_at": PUBLISHED, "text": text,
                         "expected": answer, "group": f"{split}:{lang}:{kind}",
                         "language": lang, "case": kind})
        validate(rows)
        splits[split] = rows
    return splits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in build(args.seed).items():
        (args.output / f"{name}.jsonl").write_text(
            "".join(compact(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
        print(name, len(rows))
