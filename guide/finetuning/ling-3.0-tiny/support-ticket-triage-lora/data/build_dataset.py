#!/usr/bin/env python3
"""Build the deterministic synthetic support-ticket triage dataset.

The dataset is intentionally built from split-specific wording templates and
split-specific product vocabularies so that validation/test measure
generalisation instead of memorising sentences. It only uses the Python
standard library and is fully reproducible from ``--seed``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SPLITS = {"train": 1200, "validation": 150, "test": 150}

SYSTEM_PROMPT = """你是电商售后工单分派助手。请阅读用户留言，只输出一个 JSON 对象，不要输出 Markdown 代码块或任何额外解释。
JSON 必须且只能包含以下 6 个字段：
- intent: "退款" | "退货" | "换货" | "物流查询" | "发票" | "账户" | "投诉" | "咨询"
- urgency: "低" | "中" | "高"
- order_id: 本次诉求对应的订单号，规范化为 "ORD-YYYY-NNNNNN"；没有或找不到时为 null
- category: "服饰" | "数码" | "家电" | "美妆" | "食品" | "家居" | "其他"
- route: 投诉 -> "投诉升级组"；退款/退货/换货 -> "售后组"；物流查询 -> "物流组"；发票 -> "财务组"；账户 -> "账户组"；咨询 -> "售前组"
- need_human: 布尔值；urgency 为 "高"、intent 为 "投诉"，或用户明确要求人工时为 true，否则为 false"""

INTENTS = ("退款", "退货", "换货", "物流查询", "发票", "账户", "投诉", "咨询")
URGENCIES = ("低", "中", "高")
CATEGORIES = ("服饰", "数码", "家电", "美妆", "食品", "家居", "其他")
ROUTES = {
    "退款": "售后组", "退货": "售后组", "换货": "售后组",
    "物流查询": "物流组", "发票": "财务组", "账户": "账户组",
    "投诉": "投诉升级组", "咨询": "售前组",
}

# Product vocabularies are disjoint across splits. A model must infer the
# category from the product meaning instead of memorising category keywords.
PRODUCTS = {
    "train": {
        "服饰": ("纯棉连帽卫衣", "亚麻衬衫", "牛仔外套"),
        "数码": ("蓝牙降噪耳机", "机械键盘", "Type-C 扩展坞"),
        "家电": ("空气炸锅", "扫地机器人", "电热水壶"),
        "美妆": ("氨基酸洗面奶", "玻尿酸面膜", "防晒霜"),
        "食品": ("每日坚果礼盒", "冷萃咖啡液", "全麦面包"),
        "家居": ("记忆棉枕头", "香薰蜡烛", "收纳箱"),
        "其他": ("猫粮", "绿植", "图书套装"),
    },
    "validation": {
        "服饰": ("羊毛围巾", "西装裤", "帆布鞋"),
        "数码": ("智能手表", "移动电源", "摄像头"),
        "家电": ("加湿器", "电风扇", "电磁炉"),
        "美妆": ("口红", "卸妆油", "身体乳"),
        "食品": ("燕麦片", "冻干水果", "蜂蜜"),
        "家居": ("遮光窗帘", "落地灯", "衣架"),
        "其他": ("猫砂", "拼图", "钓鱼竿"),
    },
    "test": {
        "服饰": ("冲锋衣", "针织开衫", "运动短裤"),
        "数码": ("平板电脑", "蓝牙音箱", "固态硬盘"),
        "家电": ("微波炉", "咖啡机", "吹风机"),
        "美妆": ("香水", "精华液", "眼影盘"),
        "食品": ("黑巧克力", "挂耳咖啡", "牛肉干"),
        "家居": ("四件套", "地毯", "置物架"),
        "其他": ("狗粮", "油画颜料", "登山杖"),
    },
}

# Core request phrasings are disjoint across splits for every intent.
CORE = {
    "train": {
        "退款": (
            "商品还没发货，我想直接申请退款，不退货。",
            "下单后重复支付了一次，请把多扣的钱退给我。",
            "我不想要了，麻烦取消订单并把款退回来。",
        ),
        "退货": (
            "收到后发现有色差，想退货退款。",
            "尺码和页面描述不一致，我要求退货。",
            "东西有瑕疵，我想把货退回去并退款。",
        ),
        "换货": (
            "尺码偏小，想换成大一号的。",
            "颜色拍错了，能换一个别的颜色吗？",
            "收到的款式不对，麻烦换货处理。",
        ),
        "物流查询": (
            "快递单号一直查不到信息，想问问包裹到哪了。",
            "下单好几天了还没揽收，物流是什么情况？",
            "显示派送中，但今天还没收到，帮我查下物流。",
        ),
        "发票": (
            "确认收货了，想申请开一张电子发票。",
            "发票抬头写错了，需要重开。",
            "我需要增值税普通发票，麻烦处理一下。",
        ),
        "账户": (
            "账号突然登录不上，提示密码错误。",
            "会员积分没到账，想核实一下账户。",
            "想修改绑定的手机号，怎么操作？",
        ),
        "投诉": (
            "我要投诉客服态度恶劣，一直敷衍我。",
            "你们这服务太差了，我要求投诉处理。",
            "申请投诉，工单拖了很久都没人回复。",
        ),
        "咨询": (
            "请问这款有现货吗？大概什么时候发货？",
            "这个商品的材质和尺寸能介绍一下吗？",
            "想问下这个产品怎么使用，有说明书吗？",
        ),
    },
    "validation": {
        "退款": (
            "订单还没出库，请帮我办理仅退款，不用退货。",
            "付款时被扣了两笔，麻烦退回多收的那一笔。",
            "临时改主意了，想取消这笔订单并原路退款。",
        ),
        "退货": (
            "实物和详情页差太多，申请退货退款。",
            "发来的尺码不对，我准备把商品寄回退货。",
            "包装破损了，我要求退货并按流程退款。",
        ),
        "换货": (
            "衣服穿着紧，我想换大一码。",
            "我选错颜色了，希望换货。",
            "发来的型号和订单不一致，申请换货。",
        ),
        "物流查询": (
            "物流停在转运中心两天了，什么时候能送到？",
            "包裹一直没有更新轨迹，麻烦查一下。",
            "快递员没联系我就显示已签收，想核实物流。",
        ),
        "发票": (
            "订单完成了，帮我补开一张发票。",
            "之前开的发票公司名称有误，能红冲重开吗？",
            "请问怎么开企业抬头的发票？",
        ),
        "账户": (
            "登录时一直收不到验证码，账户进不去。",
            "我的优惠券在账户里显示不见了。",
            "怎么更换账号绑定的邮箱？",
        ),
        "投诉": (
            "我投诉你们售后推诿责任，没人解决。",
            "对客服的处理很不满意，我要正式投诉。",
            "投诉这个订单的处理流程，太耽误事了。",
        ),
        "咨询": (
            "这款什么时候补货？现在还能预定吗？",
            "请问这个型号支持退换吗？有什么赠品？",
            "想了解商品的具体参数，哪里能看？",
        ),
    },
    "test": {
        "退款": (
            "货还没发出来，我申请只退款不退货。",
            "账单里同一订单扣了两次款，请把重复扣的款退回来。",
            "这个订单我决定不要了，麻烦取消并退款。",
        ),
        "退货": (
            "收到的东西和展示图不一样，我要退货退款。",
            "尺码发错了，麻烦安排退货。",
            "商品表面有划痕，申请把货退回并退款。",
        ),
        "换货": (
            "这个尺码不合适，能不能换个尺码？",
            "颜色和我想的不一样，麻烦给我换一个。",
            "收到的款式不是我下单的那个，要求换货。",
        ),
        "物流查询": (
            "物流信息一直没动，我的包裹现在在哪？",
            "发货后一直没有揽收记录，麻烦看看进度。",
            "状态显示已签收但我没收到，帮忙查下配送。",
        ),
        "发票": (
            "这笔订单需要开发票，抬头我填好了。",
            "发票上的税号写错了，麻烦重开。",
            "想申请补开发票，可以发到邮箱吗？",
        ),
        "账户": (
            "账号被强制退出后登不上了，怎么回事？",
            "账户里的积分和等级都对不上，帮我查一下。",
            "手机号换了，账户怎么重新绑定？",
        ),
        "投诉": (
            "我要投诉，之前反馈的问题一直被无视。",
            "客服反复踢皮球，我正式提出投诉。",
            "对这次服务非常不满，要求投诉并给说法。",
        ),
        "咨询": (
            "这款现在有库存吗？下单后多久发货？",
            "能介绍一下这个商品的用法和注意事项吗？",
            "请问这个产品有什么规格可选，配件有哪些？",
        ),
    },
}

PRODUCT_PHRASES = {
    "train": ("我买的{product}。", "我在你们店买的{product}。", "关于我买的{product}，"),
    "validation": ("我下单的{product}出了点问题。", "想反馈一下买的{product}。", "我购买的{product}，"),
    "test": ("我之前买的{product}，", "我下单的{product}需要处理。", "关于买的{product}，"),
}

OPENERS = {
    "train": ("", "你好，", "客服你好，", "您好，"),
    "validation": ("", "你好客服，", "麻烦看一下，"),
    "test": ("", "客服您好，", "你好，有个问题："),
}

ORDER_REGULAR = {
    "train": ("订单号 {oid}。", "订单 {oid}。", "单号是 {oid}。", "我下的单为 {oid}。"),
    "validation": ("这笔订单 {oid}。", "订单编号为 {oid}。", "单号 {oid}。", "本次下单号是 {oid}。"),
    "test": ("订单号为 {oid}。", "本次订单 {oid}。", "请查订单 {oid}。", "我的单号是 {oid}。"),
}

ORDER_TRAP = {
    "train": (
        "之前那单 {wrong} 已经处理完了，这次要管的是 {right}。",
        "先说明，{wrong} 不用管，我说的是 {right}。",
        "别看成 {wrong}，我要处理的是 {right}。",
    ),
    "validation": (
        "先排除旧订单 {wrong}，本次要处理的是 {right}。",
        "{wrong} 那单已经结束，当前订单是 {right}。",
        "不是 {wrong}，我说的是 {right} 这单。",
    ),
    "test": (
        "不要看旧订单 {wrong}，我要处理的是 {right}。",
        "{wrong} 那笔早就处理完了，这次是 {right}。",
        "请核对当前订单 {right}，不是之前的 {wrong}。",
    ),
}

ORDER_MISSING = {
    "train": ("订单号我一时找不到。", "不记得订单号了。", "订单号暂时想不起来。"),
    "validation": ("订单号暂时不在手边。", "我翻不到订单号。", "订单号没有记下来。"),
    "test": ("订单号没记下来。", "手头没有订单号。", "一时找不到订单号。"),
}

URGENCY_CLAUSES = {
    "train": {
        "高": ("比较着急，今天必须处理好。", "急用，麻烦马上安排。", "明天之前要用，请优先处理。"),
        "中": ("麻烦尽快处理一下。", "这周内解决就行，有点着急。", "方便的话快一点，我等着用。"),
        "低": ("不着急，有空处理就行。", "时间不急，按正常流程来。", "方便时回复即可。"),
    },
    "validation": {
        "高": ("我这边很着急，今天必须给结果。", "急着用，请立刻帮忙处理。", "最晚明天之前要弄好，麻烦优先。"),
        "中": ("希望能尽快安排，稍微有点急。", "这周内能处理完吗？麻烦快一点。", "可以尽快回复吗？我在等消息。"),
        "低": ("不着急的，闲了再看就行。", "慢慢处理就好，没有时限。", "有空再回复，按顺序来。"),
    },
    "test": {
        "高": ("非常急，今天必须解决。", "等着用，请马上处理。", "明天之前一定要弄好，优先处理！"),
        "中": ("麻烦尽量快一些，有点着急。", "这周内处理就可以，谢谢。", "方便的话尽快帮我看看。"),
        "低": ("不用着急，方便时再说。", "时间上不急，正常排队处理。", "有空再处理即可，谢谢。"),
    },
}

HUMAN_CLAUSES = {
    "train": ("请帮我转人工客服。", "麻烦转人工处理。", "我要找人工客服。"),
    "validation": ("请转接人工客服。", "帮我叫一下人工。", "我要求人工处理。"),
    "test": ("麻烦帮我转接人工客服。", "请让人工客服来处理。", "我要人工处理这个问题。"),
}

MAX_ORDER_ID = 10**6


def order_id(rng: random.Random, year: int | None = None) -> str:
    year = rng.choice((2025, 2026)) if year is None else year
    return f"ORD-{year}-{rng.randrange(MAX_ORDER_ID):06d}"


def make_row(split: str, index: int, rng: random.Random, intent: str, urgency: str, category: str) -> dict:
    product = rng.choice(PRODUCTS[split][category])
    opener = rng.choice(OPENERS[split])
    product_phrase = rng.choice(PRODUCT_PHRASES[split]).format(product=product)
    core = rng.choice(CORE[split][intent])

    order_roll = rng.random()
    expected_order = None
    if order_roll < 0.15:
        order_part = rng.choice(ORDER_MISSING[split])
    else:
        right = order_id(rng)
        expected_order = right
        if order_roll < 0.36:
            wrong_year = 2024 if right.startswith("ORD-2026") else rng.choice((2024, 2025))
            wrong = order_id(rng, year=wrong_year)
            while wrong == right:
                wrong = order_id(rng, year=wrong_year)
            order_part = rng.choice(ORDER_TRAP[split]).format(wrong=wrong, right=right)
        else:
            order_part = rng.choice(ORDER_REGULAR[split]).format(oid=right)

    urgency_part = rng.choice(URGENCY_CLAUSES[split][urgency])
    human_request = rng.random() < 0.20
    human_part = rng.choice(HUMAN_CLAUSES[split]) if human_request else ""
    text = f"{opener}{product_phrase}{order_part}{core}{urgency_part}{human_part}".strip()

    expected = {
        "intent": intent,
        "urgency": urgency,
        "order_id": expected_order,
        "category": category,
        "route": ROUTES[intent],
        "need_human": urgency == "高" or intent == "投诉" or human_request,
    }
    return {
        "id": f"{split}-{index:04d}",
        "split": split,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "expected": expected,
    }


def build_split(split: str, size: int, rng: random.Random) -> list[dict]:
    # Round-robin the primary labels so every split stays balanced, then
    # deterministically shuffle row order.
    combos = []
    for i in range(size):
        intent = INTENTS[i % len(INTENTS)]
        urgency = URGENCIES[(i // len(INTENTS)) % len(URGENCIES)]
        category = CATEGORIES[(i // (len(INTENTS) * len(URGENCIES))) % len(CATEGORIES)]
        combos.append((intent, urgency, category))
    rows = [make_row(split, i, rng, *combo) for i, combo in enumerate(combos)]
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"{split}-{i:04d}"
    return rows


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def build(seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    return {split: build_split(split, size, rng) for split, size in SPLITS.items()}


def summarize(split: str, rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "intent": dict(Counter(r["expected"]["intent"] for r in rows)),
        "urgency": dict(Counter(r["expected"]["urgency"] for r in rows)),
        "category": dict(Counter(r["expected"]["category"] for r in rows)),
        "need_human": dict(Counter(str(r["expected"]["need_human"]) for r in rows)),
        "order_present": dict(Counter(str(r["expected"]["order_id"] is not None) for r in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    datasets = build(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    files = {}
    for split, rows in datasets.items():
        path = out / f"{split}.jsonl"
        write_jsonl(path, rows)
        files[path.name] = sha256_bytes(path.read_bytes())

    manifest = {
        "seed": args.seed,
        "splits": {split: summarize(split, rows) for split, rows in datasets.items()},
        "files_sha256": files,
        "design": {
            "wording_templates_disjoint_across_splits": True,
            "product_vocabularies_disjoint_across_splits": True,
            "synthetic": True,
        },
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out), "files_sha256": files}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
