#!/usr/bin/env python3
"""Synthetic dataset builder for Chinese product-title attribute extraction."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

CATEGORIES = [
    "手机",
    "笔记本电脑",
    "耳机",
    "运动鞋",
    "羽绒服",
    "口红",
    "面霜",
    "牛奶",
    "坚果",
    "空调",
]

SPEC_KEYS = {
    "手机": ["存储容量", "运行内存", "网络", "屏幕尺寸"],
    "笔记本电脑": ["处理器", "内存", "存储", "屏幕尺寸", "显卡"],
    "耳机": ["佩戴方式", "蓝牙版本", "续航", "降噪", "防水等级"],
    "运动鞋": ["鞋码", "鞋面材质", "中底科技", "适用场景"],
    "羽绒服": ["尺码", "填充物", "含绒量", "充绒量", "适用季节"],
    "口红": ["色号", "质地", "净含量", "妆效"],
    "面霜": ["净含量", "适用肤质", "功效", "质地", "核心成分"],
    "牛奶": ["规格", "类型", "保质期", "产地"],
    "坚果": ["规格", "类型", "口味", "保质期"],
    "空调": ["匹数", "能效等级", "类型", "适用面积"],
}

CATEGORY_NOUNS = {
    "手机": "手机",
    "笔记本电脑": "笔记本电脑",
    "耳机": "耳机",
    "运动鞋": "运动鞋",
    "羽绒服": "羽绒服",
    "口红": "口红",
    "面霜": "面霜",
    "牛奶": "牛奶",
    "坚果": "坚果",
    "空调": "空调",
}

SYSTEM_PROMPT = """你是一个严谨的中文电商商品标题属性抽取助手。用户会给出一条中文商品标题，你需要将其中的商品属性抽取为严格 JSON。

顶层固定 5 个字段：
- category: 必填，商品品类，只能是以下 10 个值之一：手机、笔记本电脑、耳机、运动鞋、羽绒服、口红、面霜、牛奶、坚果、空调
- brand: 品牌，标题未提及则为 null
- model: 型号，标题未提及则为 null
- color: 规范颜色名，标题未提及或该品类不适用则为 null
- specs: 品类专属属性对象，键集合必须与 category 对应的固定集合完全一致，未提及的属性值为 null

各品类 specs 固定键集合：
- 手机: 存储容量, 运行内存, 网络, 屏幕尺寸
- 笔记本电脑: 处理器, 内存, 存储, 屏幕尺寸, 显卡
- 耳机: 佩戴方式, 蓝牙版本, 续航, 降噪, 防水等级
- 运动鞋: 鞋码, 鞋面材质, 中底科技, 适用场景
- 羽绒服: 尺码, 填充物, 含绒量, 充绒量, 适用季节
- 口红: 色号, 质地, 净含量, 妆效
- 面霜: 净含量, 适用肤质, 功效, 质地, 核心成分
- 牛奶: 规格, 类型, 保质期, 产地
- 坚果: 规格, 类型, 口味, 保质期
- 空调: 匹数, 能效等级, 类型, 适用面积

规范化规则：
1. 只输出标题中明确出现的信息，不猜测、不编造；未出现字段一律输出 null。
2. 存储容量/运行内存/内存统一为 GB，如 16+512G 输出 运行内存 16GB、存储容量 512GB；1T 输出 1TB。
3. 屏幕尺寸统一为“英寸”，如 6.67寸 输出 6.67英寸；鞋码统一为纯数字字符串，如 42码 输出 "42"；尺码统一为大写字母。
4. 颜色统一为规范色名，如 白 输出 白色、米白 输出 米色。
5. 型号统一空格与大小写，如 rtx4060 输出 RTX 4060；品牌与型号只保留标题中真实出现的部分。
6. 牛奶/坚果规格统一为“净含量*数量单位”或重量规范形式，如 250mlx12盒 输出 250ml*12盒、500克 输出 500g、1千克 输出 1kg。
7. 空调匹数用“匹”，如 1.5P 输出 1.5匹；能效保留“新一级”等原等级。
8. 耳机续航统一为“小时”，如 30h 输出 30小时；蓝牙版本统一为“蓝牙x.x”；防水等级统一为大写。
9. 只返回一个合法 JSON 对象，键顺序为 category, brand, model, color, specs，不要输出 Markdown 代码块、解释或多余文字。"""

COLOR_RAW = {
    "白色": ["白色", "白", "象牙白"],
    "黑色": ["黑色", "黑"],
    "蓝色": ["蓝色", "蓝"],
    "银色": ["银色", "银"],
    "灰色": ["灰色", "灰"],
    "绿色": ["绿色", "绿"],
    "金色": ["金色", "金"],
    "紫色": ["紫色", "紫"],
    "红色": ["红色", "红"],
    "粉色": ["粉色", "粉"],
    "米色": ["米色", "米白"],
    "卡其色": ["卡其色", "卡其"],
    "藏青色": ["藏青色", "藏青"],
    "棕色": ["棕色", "棕"],
    "橘色": ["橘色", "橘红"],
}

COMMON_NOISE = [
    "官方正品", "旗舰店", "包邮", "新款", "热卖", "爆款", "限时特惠", "全国联保",
    "假一赔十", "直营", "现货速发", "品质保证", "官方授权", "专柜同款", "人气推荐",
    "超值", "优选", "新品上市", "正品保证", "官方旗舰店",
]

CATEGORY_NOISE = {
    "手机": ["智能手机", "长续航", "游戏手机", "拍照手机"],
    "笔记本电脑": ["轻薄本", "游戏本", "办公本", "学生本"],
    "耳机": ["无线耳机", "运动耳机", "重低音", "高音质"],
    "运动鞋": ["透气舒适", "轻便", "百搭", "减震"],
    "羽绒服": ["加厚保暖", "时尚百搭", "防风", "通勤"],
    "口红": ["化妆品", "送礼", "生日礼物", "美妆"],
    "面霜": ["护肤品", "日常护肤", "男女通用", "秋冬护肤"],
    "牛奶": ["整箱装", "早餐奶", "日期新鲜", "家庭装"],
    "坚果": ["休闲零食", "办公室零食", "独立小包", "年货礼盒"],
    "空调": ["家用", "静音", "快速制冷", "客厅", "卧室"],
}

SEPARATORS = [" ", " ", " ", "/", "|"]

PHONE_MODELS = [
    ("小米", "Redmi K80"), ("小米", "Redmi Note 14"), ("小米", "Redmi Turbo 4"),
    ("华为", "Mate 70"), ("华为", "Pura 70"), ("华为", "nova 13"),
    ("苹果", "iPhone 16"), ("苹果", "iPhone 16 Pro"),
    ("OPPO", "Find X8"), ("OPPO", "Reno 13"),
    ("vivo", "X200"), ("vivo", "S20"),
    ("荣耀", "Magic 7"), ("荣耀", "X60"),
    ("一加", "Ace 5"), ("真我", "GT7 Pro"),
]

LAPTOP_MODELS = [
    ("联想", "小新 Pro 14"), ("联想", "拯救者 Y9000P"), ("联想", "ThinkBook 14"),
    ("华为", "MateBook 14"), ("华为", "MateBook X Pro"),
    ("戴尔", "XPS 13"), ("戴尔", "灵越 15"),
    ("华硕", "天选 5"), ("华硕", "ROG 枪神 8"),
    ("惠普", "战 66"), ("惠普", "暗影精灵 10"),
    ("苹果", "MacBook Air"), ("苹果", "MacBook Pro 14"),
    ("荣耀", "MagicBook 14"), ("机械革命", "极光 X"),
]

EARPHONE_MODELS = [
    ("索尼", "WH-1000XM5"), ("索尼", "WF-1000XM5"), ("索尼", "CH720N"),
    ("苹果", "AirPods 4"), ("苹果", "AirPods Pro 2"),
    ("华为", "FreeBuds Pro 3"), ("华为", "FreeBuds SE 3"),
    ("小米", "Buds 5"), ("小米", "Buds 4 Pro"),
    ("漫步者", "W820NB"), ("漫步者", "Lolli Pro 3"),
    ("森海塞尔", "Momentum 4"), ("森海塞尔", "CX Plus"),
    ("Bose", "QC Ultra"), ("Bose", "QC45"),
    ("JBL", "Tune 770NC"), ("JBL", "Live Pro 2"),
]

SNEAKER_MODELS = [
    ("耐克", "Air Force 1"), ("耐克", "Air Max 270"), ("耐克", "Dunk Low"),
    ("阿迪达斯", "Ultraboost"), ("阿迪达斯", "Samba"), ("阿迪达斯", "Superstar"),
    ("李宁", "飞电"), ("李宁", "赤兔"), ("李宁", "超轻"),
    ("安踏", "C202 GT"), ("安踏", "马赫"), ("安踏", "氢跑"),
    ("特步", "160X"), ("特步", "两千公里"),
    ("匹克", "态极"), ("匹克", "闪现"),
    ("New Balance", "574"), ("New Balance", "1906R"),
    ("斯凯奇", "Go Walk"), ("斯凯奇", "D'Lites"),
    ("361度", "飞燃"), ("361度", "爆沫"),
]

DOWN_BRANDS = ["波司登", "蕉下", "优衣库", "北面", "鸭鸭", "雅鹿", "太平鸟", "森马", "雪中飞", "骆驼"]
LIPSTICK_BRANDS = ["迪奥", "圣罗兰", "魅可", "阿玛尼", "纪梵希", "完美日记", "花西子", "橘朵", "卡姿兰", "毛戈平"]
CREAM_BRANDS = ["兰蔻", "雅诗兰黛", "珂润", "薇诺娜", "珀莱雅", "欧莱雅", "资生堂", "玉泽", "百雀羚", "理肤泉"]
MILK_BRANDS = ["伊利", "蒙牛", "光明", "特仑苏", "金典", "德亚", "安佳", "认养一头牛", "君乐宝", "新希望"]
NUT_BRANDS = ["三只松鼠", "良品铺子", "百草味", "洽洽", "沃隆", "来伊份", "老街口", "粒上皇", "甘源", "口水娃"]
AC_BRANDS = ["格力", "美的", "海尔", "奥克斯", "小米", "华凌", "TCL", "长虹", "海信", "志高"]


def choice(rng, seq):
    return seq[rng.randrange(len(seq))]


def maybe(rng, prob):
    return rng.random() < prob


def model_raw_variants(model):
    variants = [model, model.replace(" ", "")]
    if any(ch.isascii() and ch.isalpha() for ch in model):
        variants.append(model.lower())
        variants.append(model.lower().replace(" ", ""))
    result = []
    for item in variants:
        if item and item not in result:
            result.append(item)
    return result


def base_output(category):
    return {
        "category": category,
        "brand": None,
        "model": None,
        "color": None,
        "specs": {key: None for key in SPEC_KEYS[category]},
    }


def add_brand_model(rng, out, frags, pairs, brand_prob=0.82, model_prob=0.78):
    brand, model = choice(rng, pairs)
    if maybe(rng, brand_prob):
        out["brand"] = brand
        frags.append(brand)
    if maybe(rng, model_prob):
        out["model"] = model
        frags.append(choice(rng, model_raw_variants(model)))


def add_color(rng, out, frags, palette, prob=0.62):
    if maybe(rng, prob):
        color = choice(rng, palette)
        out["color"] = color
        frags.append(choice(rng, COLOR_RAW[color]))


def gen_phone(rng):
    out = base_output("手机")
    frags = []
    add_brand_model(rng, out, frags, PHONE_MODELS)

    ram_num = choice(rng, [8, 12, 16, 24])
    rom_norm, rom_short, rom_full = choice(
        rng,
        [("128GB", "128G", "128GB"), ("256GB", "256G", "256GB"), ("512GB", "512G", "512GB"), ("1TB", "1T", "1TB")],
    )
    has_ram = maybe(rng, 0.8)
    has_storage = maybe(rng, 0.85)
    if has_ram and has_storage:
        out["specs"]["运行内存"] = f"{ram_num}GB"
        out["specs"]["存储容量"] = rom_norm
        style = rng.randrange(3)
        if style == 0:
            frags.append(f"{ram_num}+{rom_short}")
        elif style == 1:
            frags.append(f"{ram_num}G+{rom_short}")
        else:
            frags.append(f"{ram_num}GB+{rom_full}")
    elif has_ram:
        out["specs"]["运行内存"] = f"{ram_num}GB"
        frags.append(f"{ram_num}{choice(rng, ['G', 'GB'])}运存")
    elif has_storage:
        out["specs"]["存储容量"] = rom_norm
        frags.append(choice(rng, [rom_short, rom_full]))

    if maybe(rng, 0.78):
        net = choice(rng, ["5G", "4G"])
        out["specs"]["网络"] = net
        frags.append(choice(rng, [net, f"{net}全网通"]))

    if maybe(rng, 0.7):
        screen = choice(rng, ["6.1英寸", "6.67英寸", "6.7英寸", "6.8英寸", "6.78英寸", "6.9英寸"])
        out["specs"]["屏幕尺寸"] = screen
        frags.append(choice(rng, [screen, screen.replace("英寸", "寸")]))

    add_color(rng, out, frags, ["白色", "黑色", "蓝色", "银色", "灰色", "绿色", "金色", "紫色"], 0.72)
    return out, frags


def gen_laptop(rng):
    out = base_output("笔记本电脑")
    frags = []
    brand, model = choice(rng, LAPTOP_MODELS)
    if maybe(rng, 0.84):
        out["brand"] = brand
        frags.append(brand)
    if maybe(rng, 0.8):
        out["model"] = model
        frags.append(choice(rng, model_raw_variants(model)))

    if brand == "苹果":
        cpu_pool = [("Apple M3", ["M3", "Apple M3"]), ("Apple M4", ["M4", "Apple M4"])]
    else:
        cpu_pool = [
            ("i5-13500H", ["i5-13500H", "i5 13500H", "I5-13500H"]),
            ("i7-13700H", ["i7-13700H", "i7 13700H", "I7-13700H"]),
            ("R7-8845H", ["R7-8845H", "r7-8845h", "R7 8845H"]),
            ("R9-7945HX", ["R9-7945HX", "r9-7945hx", "R9 7945HX"]),
            ("Ultra 5 125H", ["Ultra 5 125H", "Ultra5 125H", "ultra 5 125H"]),
            ("Ultra 7 155H", ["Ultra 7 155H", "Ultra7 155H", "ultra 7 155H"]),
        ]
    if maybe(rng, 0.78):
        cpu_norm, cpu_raws = choice(rng, cpu_pool)
        out["specs"]["处理器"] = cpu_norm
        frags.append(choice(rng, cpu_raws))

    ram_num = choice(rng, [8, 16, 32, 64])
    rom_norm, rom_short, rom_full = choice(
        rng,
        [("256GB", "256G", "256GB"), ("512GB", "512G", "512GB"), ("1TB", "1T", "1TB"), ("2TB", "2T", "2TB")],
    )
    has_ram = maybe(rng, 0.8)
    has_storage = maybe(rng, 0.85)
    if has_ram and has_storage:
        out["specs"]["内存"] = f"{ram_num}GB"
        out["specs"]["存储"] = rom_norm
        style = rng.randrange(3)
        if style == 0:
            frags.append(f"{ram_num}G+{rom_short}")
        elif style == 1:
            frags.append(f"{ram_num}G内存+{rom_short}固态")
        else:
            frags.append(f"{ram_num}GB内存+{rom_full}固态硬盘")
    elif has_ram:
        out["specs"]["内存"] = f"{ram_num}GB"
        frags.append(f"{ram_num}{choice(rng, ['G', 'GB'])}内存")
    elif has_storage:
        out["specs"]["存储"] = rom_norm
        frags.append(choice(rng, [f"{rom_short}固态", f"{rom_full}固态硬盘", f"{rom_short} SSD"]))

    if maybe(rng, 0.72):
        screen, screen_raws = choice(
            rng,
            [
                ("13.3英寸", ["13.3英寸", "13.3寸"]),
                ("14英寸", ["14英寸", "14寸"]),
                ("15.6英寸", ["15.6英寸", "15.6寸"]),
                ("16英寸", ["16英寸", "16寸"]),
            ],
        )
        out["specs"]["屏幕尺寸"] = screen
        frags.append(choice(rng, screen_raws))

    if maybe(rng, 0.78):
        if brand == "苹果":
            gpu_norm, gpu_raws = ("集成显卡", ["集成显卡"])
        else:
            gpu_norm, gpu_raws = choice(
                rng,
                [
                    ("RTX 4060", ["RTX 4060", "rtx4060", "RTX4060", "rtx 4060"]),
                    ("RTX 4070", ["RTX 4070", "rtx4070", "RTX4070", "rtx 4070"]),
                    ("RTX 4050", ["RTX 4050", "rtx4050", "RTX4050", "rtx 4050"]),
                    ("集成显卡", ["核显", "集成显卡"]),
                ],
            )
        out["specs"]["显卡"] = gpu_norm
        frags.append(choice(rng, gpu_raws))

    add_color(rng, out, frags, ["白色", "黑色", "银色", "灰色", "蓝色", "绿色", "金色"], 0.65)
    return out, frags


def gen_earphone(rng):
    out = base_output("耳机")
    frags = []
    add_brand_model(rng, out, frags, EARPHONE_MODELS)

    if maybe(rng, 0.8):
        wear, wear_raws = choice(
            rng,
            [
                ("入耳式", ["入耳式", "入耳"]),
                ("半入耳式", ["半入耳式", "半入耳"]),
                ("头戴式", ["头戴式", "头戴"]),
                ("开放式", ["开放式", "开放"]),
            ],
        )
        out["specs"]["佩戴方式"] = wear
        frags.append(choice(rng, wear_raws))

    if maybe(rng, 0.78):
        bt, bt_raws = choice(
            rng,
            [
                ("蓝牙5.2", ["蓝牙5.2", "BT5.2", "5.2蓝牙"]),
                ("蓝牙5.3", ["蓝牙5.3", "BT5.3", "5.3蓝牙"]),
                ("蓝牙5.4", ["蓝牙5.4", "BT5.4", "5.4蓝牙"]),
            ],
        )
        out["specs"]["蓝牙版本"] = bt
        frags.append(choice(rng, bt_raws))

    if maybe(rng, 0.78):
        hours = choice(rng, [6, 8, 24, 30, 36, 40, 50])
        out["specs"]["续航"] = f"{hours}小时"
        frags.append(choice(rng, [f"{hours}h", f"{hours}小时", f"续航{hours}h"]))

    if maybe(rng, 0.75):
        anc, anc_raws = choice(
            rng,
            [
                ("主动降噪", ["主动降噪", "ANC", "ANC主动降噪"]),
                ("被动降噪", ["被动降噪"]),
                ("无降噪", ["无降噪"]),
            ],
        )
        out["specs"]["降噪"] = anc
        frags.append(choice(rng, anc_raws))

    if maybe(rng, 0.7):
        water, water_raws = choice(
            rng,
            [
                ("IPX4", ["IPX4", "ipx4"]),
                ("IPX5", ["IPX5", "ipx5"]),
                ("IP54", ["IP54", "ip54"]),
                ("IP55", ["IP55", "ip55"]),
            ],
        )
        out["specs"]["防水等级"] = water
        frags.append(choice(rng, water_raws))

    add_color(rng, out, frags, ["白色", "黑色", "蓝色", "银色", "灰色", "绿色", "紫色", "粉色", "金色"], 0.65)
    return out, frags


def gen_sneaker(rng):
    out = base_output("运动鞋")
    frags = []
    add_brand_model(rng, out, frags, SNEAKER_MODELS)

    if maybe(rng, 0.82):
        size = str(choice(rng, list(range(36, 46))))
        out["specs"]["鞋码"] = size
        frags.append(choice(rng, [f"{size}码", size, f"EU{size}"]))

    if maybe(rng, 0.78):
        upper, upper_raws = choice(
            rng,
            [
                ("网面", ["网面", "网布"]),
                ("真皮", ["真皮", "头层牛皮"]),
                ("合成革", ["合成革", "PU皮"]),
                ("帆布", ["帆布"]),
                ("飞织", ["飞织", "针织"]),
            ],
        )
        out["specs"]["鞋面材质"] = upper
        frags.append(choice(rng, upper_raws))

    if maybe(rng, 0.75):
        midsole, midsole_raws = choice(
            rng,
            [
                ("碳板", ["碳板", "碳纤维板"]),
                ("气垫", ["气垫"]),
                ("缓震胶", ["缓震胶"]),
                ("EVA", ["EVA", "eva"]),
                ("Boost", ["Boost", "boost"]),
            ],
        )
        out["specs"]["中底科技"] = midsole
        frags.append(choice(rng, midsole_raws))

    if maybe(rng, 0.78):
        scene, scene_raws = choice(
            rng,
            [
                ("跑步", ["跑步"]),
                ("篮球", ["篮球"]),
                ("日常休闲", ["日常休闲", "日常", "休闲"]),
                ("训练", ["训练"]),
                ("户外", ["户外"]),
            ],
        )
        out["specs"]["适用场景"] = scene
        frags.append(choice(rng, scene_raws))

    add_color(rng, out, frags, ["黑色", "白色", "灰色", "红色", "蓝色", "绿色", "粉色", "米色"], 0.75)
    return out, frags


def gen_down_jacket(rng):
    out = base_output("羽绒服")
    frags = []
    if maybe(rng, 0.82):
        brand = choice(rng, DOWN_BRANDS)
        out["brand"] = brand
        frags.append(brand)

    if maybe(rng, 0.82):
        size, size_raws = choice(
            rng,
            [
                ("S", ["S", "s", "S码"]),
                ("M", ["M", "m", "M码"]),
                ("L", ["L", "l", "L码"]),
                ("XL", ["XL", "xl", "XL码"]),
                ("XXL", ["XXL", "xxl", "XXL码"]),
            ],
        )
        out["specs"]["尺码"] = size
        frags.append(choice(rng, size_raws))

    if maybe(rng, 0.85):
        fill = choice(rng, ["白鸭绒", "灰鸭绒", "白鹅绒", "灰鹅绒"])
        out["specs"]["填充物"] = fill
        frags.append(fill)

    if maybe(rng, 0.78):
        down_pct = choice(rng, ["80%", "85%", "90%", "95%"])
        out["specs"]["含绒量"] = down_pct
        frags.append(choice(rng, [down_pct, f"含绒量{down_pct}", down_pct.replace("%", "绒")]))

    if maybe(rng, 0.78):
        grams = choice(rng, [80, 100, 120, 150, 180, 200, 250])
        out["specs"]["充绒量"] = f"{grams}g"
        frags.append(choice(rng, [f"{grams}g", f"{grams}克", f"{grams}G"]))

    if maybe(rng, 0.75):
        season, season_raws = choice(
            rng,
            [("冬季", ["冬季"]), ("秋冬", ["秋冬", "秋冬款"]), ("深冬", ["深冬"])],
        )
        out["specs"]["适用季节"] = season
        frags.append(choice(rng, season_raws))

    add_color(rng, out, frags, ["黑色", "白色", "米色", "卡其色", "藏青色", "红色", "粉色", "蓝色", "绿色", "灰色"], 0.78)
    return out, frags


def gen_lipstick(rng):
    out = base_output("口红")
    frags = []
    if maybe(rng, 0.82):
        brand = choice(rng, LIPSTICK_BRANDS)
        out["brand"] = brand
        frags.append(brand)

    code, shade_raws, color_family = choice(
        rng,
        [
            ("999", ["正红色", "正红"], "红色"),
            ("888", ["橘红色", "橘红"], "橘色"),
            ("1966", ["烂番茄色", "烂番茄"], "红色"),
            ("200", ["奶茶色", "奶茶"], "棕色"),
            ("505", ["蜜桃色", "蜜桃"], "粉色"),
            ("666", ["枫叶红", "枫叶"], "红色"),
            ("275", ["豆沙色", "豆沙"], "粉色"),
            ("B04", ["梅子色", "梅子"], "紫色"),
        ],
    )
    if maybe(rng, 0.82):
        out["specs"]["色号"] = code
        frags.append(choice(rng, [code, f"#{code}", f"{code}号"]))
    if maybe(rng, 0.72):
        out["color"] = color_family
        frags.append(choice(rng, shade_raws))

    if maybe(rng, 0.8):
        texture, texture_raws = choice(
            rng,
            [
                ("哑光", ["哑光", "哑光质地"]),
                ("丝绒", ["丝绒", "丝绒质地"]),
                ("缎光", ["缎光", "缎光质地"]),
                ("镜面", ["镜面", "镜面质地"]),
                ("水润", ["水润", "水润质地"]),
                ("雾面", ["雾面", "雾面质地"]),
            ],
        )
        out["specs"]["质地"] = texture
        frags.append(choice(rng, texture_raws))

    if maybe(rng, 0.8):
        net = choice(rng, ["1.8g", "2.8g", "3g", "3.2g", "3.5g", "4g"])
        out["specs"]["净含量"] = net
        frags.append(choice(rng, [net, net.replace("g", "克"), net.replace("g", "G")]))

    if maybe(rng, 0.75):
        effect, effect_raws = choice(
            rng,
            [
                ("显白", ["显白"]),
                ("提气色", ["提气色"]),
                ("持久", ["持久", "持久不脱色", "持久不掉色"]),
                ("滋润", ["滋润"]),
                ("不拔干", ["不拔干", "不干燥"]),
            ],
        )
        out["specs"]["妆效"] = effect
        frags.append(choice(rng, effect_raws))

    return out, frags


def gen_cream(rng):
    out = base_output("面霜")
    frags = []
    if maybe(rng, 0.82):
        brand = choice(rng, CREAM_BRANDS)
        out["brand"] = brand
        frags.append(brand)

    if maybe(rng, 0.85):
        net, net_raws = choice(
            rng,
            [
                ("30g", ["30g", "30克", "30G"]),
                ("50g", ["50g", "50克", "50G"]),
                ("60g", ["60g", "60克", "60G"]),
                ("80g", ["80g", "80克", "80G"]),
                ("100g", ["100g", "100克", "100G"]),
                ("30ml", ["30ml", "30ML"]),
                ("50ml", ["50ml", "50ML"]),
            ],
        )
        out["specs"]["净含量"] = net
        frags.append(choice(rng, net_raws))

    if maybe(rng, 0.8):
        skin, skin_raws = choice(
            rng,
            [
                ("干性肌肤", ["干性肌肤", "干皮"]),
                ("油性肌肤", ["油性肌肤", "油皮"]),
                ("混合性肌肤", ["混合性肌肤", "混合肌", "混油皮"]),
                ("敏感肌", ["敏感肌", "敏感肌肤"]),
                ("所有肤质", ["所有肤质", "全肤质"]),
            ],
        )
        out["specs"]["适用肤质"] = skin
        frags.append(choice(rng, skin_raws))

    if maybe(rng, 0.82):
        efficacy, efficacy_raws = choice(
            rng,
            [
                ("保湿", ["保湿", "补水"]),
                ("美白", ["美白", "提亮"]),
                ("抗皱", ["抗皱", "淡纹"]),
                ("修护", ["修护", "修复"]),
                ("舒缓", ["舒缓"]),
                ("控油", ["控油"]),
                ("抗初老", ["抗初老", "抗老"]),
            ],
        )
        out["specs"]["功效"] = efficacy
        frags.append(choice(rng, efficacy_raws))

    if maybe(rng, 0.78):
        texture, texture_raws = choice(
            rng,
            [
                ("乳霜", ["乳霜", "乳霜质地"]),
                ("凝霜", ["凝霜", "凝霜质地"]),
                ("啫喱", ["啫喱", "啫喱质地"]),
                ("乳液", ["乳液", "乳液质地"]),
                ("膏状", ["膏状", "膏状质地"]),
            ],
        )
        out["specs"]["质地"] = texture
        frags.append(choice(rng, texture_raws))

    if maybe(rng, 0.76):
        ingredient, ingredient_raws = choice(
            rng,
            [
                ("烟酰胺", ["烟酰胺"]),
                ("玻尿酸", ["玻尿酸", "透明质酸"]),
                ("神经酰胺", ["神经酰胺"]),
                ("维C", ["维C", "VC", "vc"]),
                ("视黄醇", ["视黄醇", "A醇"]),
                ("积雪草", ["积雪草"]),
                ("胜肽", ["胜肽", "多肽"]),
            ],
        )
        out["specs"]["核心成分"] = ingredient
        frags.append(choice(rng, ingredient_raws))

    return out, frags


def gen_milk(rng):
    out = base_output("牛奶")
    frags = []
    if maybe(rng, 0.82):
        brand = choice(rng, MILK_BRANDS)
        out["brand"] = brand
        frags.append(brand)

    if maybe(rng, 0.9):
        vol_norm, vol_raws = choice(
            rng,
            [
                ("200ml", ["200ml", "200ML"]),
                ("250ml", ["250ml", "250ML"]),
                ("500ml", ["500ml", "500ML"]),
                ("1L", ["1L", "1l", "1000ml", "1升"]),
            ],
        )
        count = choice(rng, [6, 12, 16, 24])
        unit = choice(rng, ["盒", "瓶"])
        out["specs"]["规格"] = f"{vol_norm}*{count}{unit}"
        vraw = choice(rng, vol_raws)
        style = rng.randrange(6)
        if style == 0:
            frags.append(f"{vraw}*{count}{unit}")
        elif style == 1:
            frags.append(f"{vraw}x{count}{unit}")
        elif style == 2:
            frags.append(f"{vraw}×{count}{unit}")
        elif style == 3:
            frags.append(f"{vraw} {count}{unit}")
        elif style == 4:
            frags.append(f"{count}{unit}*{vraw}")
        else:
            frags.append(f"{vraw}*{count}")

    if maybe(rng, 0.85):
        milk_type, type_raws = choice(
            rng,
            [
                ("全脂", ["全脂", "全脂纯牛奶"]),
                ("脱脂", ["脱脂", "脱脂纯牛奶"]),
                ("低脂", ["低脂", "低脂纯牛奶"]),
                ("高钙", ["高钙", "高钙纯牛奶"]),
                ("有机", ["有机", "有机纯牛奶"]),
            ],
        )
        out["specs"]["类型"] = milk_type
        frags.append(choice(rng, type_raws))

    if maybe(rng, 0.72):
        shelf, shelf_raws = choice(
            rng,
            [
                ("30天", ["30天", "保质期30天"]),
                ("45天", ["45天", "保质期45天"]),
                ("60天", ["60天", "保质期60天"]),
                ("90天", ["90天", "保质期90天"]),
                ("180天", ["180天", "保质期180天"]),
                ("6个月", ["6个月", "六个月"]),
            ],
        )
        out["specs"]["保质期"] = shelf
        frags.append(choice(rng, shelf_raws))

    if maybe(rng, 0.76):
        origin, origin_raws = choice(
            rng,
            [
                ("新西兰", ["新西兰", "新西兰奶源"]),
                ("澳大利亚", ["澳大利亚", "澳洲"]),
                ("德国", ["德国", "德国进口"]),
                ("荷兰", ["荷兰", "荷兰进口"]),
                ("内蒙古", ["内蒙古", "内蒙古奶源"]),
                ("新疆", ["新疆", "新疆奶源"]),
                ("法国", ["法国", "法国进口"]),
                ("爱尔兰", ["爱尔兰", "爱尔兰进口"]),
            ],
        )
        out["specs"]["产地"] = origin
        frags.append(choice(rng, origin_raws))

    return out, frags


def gen_nuts(rng):
    out = base_output("坚果")
    frags = []
    if maybe(rng, 0.82):
        brand = choice(rng, NUT_BRANDS)
        out["brand"] = brand
        frags.append(brand)

    if maybe(rng, 0.9):
        weight, weight_raws = choice(
            rng,
            [
                ("250g", ["250g", "250克", "250G"]),
                ("500g", ["500g", "500克", "500G"]),
                ("750g", ["750g", "750克", "750G"]),
                ("1kg", ["1kg", "1KG", "1千克", "1000g"]),
                ("2kg", ["2kg", "2KG", "2千克", "2000g"]),
            ],
        )
        out["specs"]["规格"] = weight
        frags.append(choice(rng, weight_raws))

    if maybe(rng, 0.88):
        nut_type, type_raws = choice(
            rng,
            [
                ("每日坚果", ["每日坚果"]),
                ("混合坚果", ["混合坚果"]),
                ("巴旦木", ["巴旦木", "巴旦木仁"]),
                ("腰果", ["腰果", "腰果仁"]),
                ("碧根果", ["碧根果"]),
                ("夏威夷果", ["夏威夷果"]),
                ("开心果", ["开心果"]),
                ("核桃", ["核桃", "核桃仁"]),
            ],
        )
        out["specs"]["类型"] = nut_type
        frags.append(choice(rng, type_raws))

    if maybe(rng, 0.8):
        flavor, flavor_raws = choice(
            rng,
            [
                ("原味", ["原味"]),
                ("奶油味", ["奶油味", "奶油"]),
                ("盐焗味", ["盐焗味", "盐焗"]),
                ("蜂蜜黄油味", ["蜂蜜黄油味", "蜂蜜黄油"]),
                ("碳烤味", ["碳烤味", "碳烤"]),
                ("五香味", ["五香味", "五香"]),
                ("麻辣味", ["麻辣味", "麻辣"]),
            ],
        )
        out["specs"]["口味"] = flavor
        frags.append(choice(rng, flavor_raws))

    if maybe(rng, 0.72):
        shelf, shelf_raws = choice(
            rng,
            [
                ("6个月", ["6个月", "六个月"]),
                ("9个月", ["9个月"]),
                ("10个月", ["10个月"]),
                ("12个月", ["12个月", "一年"]),
                ("180天", ["180天", "保质期180天"]),
                ("240天", ["240天", "保质期240天"]),
            ],
        )
        out["specs"]["保质期"] = shelf
        frags.append(choice(rng, shelf_raws))

    return out, frags


def gen_ac(rng):
    out = base_output("空调")
    frags = []
    if maybe(rng, 0.84):
        brand = choice(rng, AC_BRANDS)
        out["brand"] = brand
        frags.append(brand)

    if maybe(rng, 0.86):
        power, power_raws = choice(
            rng,
            [
                ("1匹", ["1匹", "1P", "1p"]),
                ("1.5匹", ["1.5匹", "1.5P", "1.5p"]),
                ("2匹", ["2匹", "2P", "2p"]),
                ("3匹", ["3匹", "3P", "3p"]),
                ("大1匹", ["大1匹", "大1P"]),
                ("大1.5匹", ["大1.5匹", "大1.5P"]),
            ],
        )
        out["specs"]["匹数"] = power
        frags.append(choice(rng, power_raws))

    if maybe(rng, 0.85):
        energy, energy_raws = choice(
            rng,
            [
                ("新一级", ["新一级", "新一级能效"]),
                ("新二级", ["新二级", "新二级能效"]),
                ("新三级", ["新三级", "新三级能效"]),
                ("一级", ["一级", "一级能效"]),
                ("二级", ["二级", "二级能效"]),
                ("三级", ["三级", "三级能效"]),
            ],
        )
        out["specs"]["能效等级"] = energy
        frags.append(choice(rng, energy_raws))

    if maybe(rng, 0.82):
        ac_type, type_raws = choice(
            rng,
            [
                ("挂机", ["挂机", "壁挂式", "挂式"]),
                ("柜机", ["柜机", "立式", "立柜式"]),
            ],
        )
        out["specs"]["类型"] = ac_type
        frags.append(choice(rng, type_raws))

    if maybe(rng, 0.78):
        area, area_raws = choice(
            rng,
            [
                ("10-15㎡", ["10-15㎡", "10-15平米", "10-15平方米", "10-15平方"]),
                ("12-18㎡", ["12-18㎡", "12-18平米", "12-18平方米"]),
                ("15-20㎡", ["15-20㎡", "15-20平米", "15-20平方米"]),
                ("20-30㎡", ["20-30㎡", "20-30平米", "20-30平方米"]),
                ("30-40㎡", ["30-40㎡", "30-40平米", "30-40平方米"]),
                ("40-50㎡", ["40-50㎡", "40-50平米", "40-50平方米"]),
            ],
        )
        out["specs"]["适用面积"] = area
        frags.append(choice(rng, area_raws))

    add_color(rng, out, frags, ["白色", "银色", "金色", "灰色", "黑色"], 0.7)
    return out, frags


GENERATORS = {
    "手机": gen_phone,
    "笔记本电脑": gen_laptop,
    "耳机": gen_earphone,
    "运动鞋": gen_sneaker,
    "羽绒服": gen_down_jacket,
    "口红": gen_lipstick,
    "面霜": gen_cream,
    "牛奶": gen_milk,
    "坚果": gen_nuts,
    "空调": gen_ac,
}


def entity_key(output):
    payload = json.dumps(output, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return output["category"] + "|" + payload


def has_attributes(output):
    if output["brand"] or output["model"] or output["color"]:
        return True
    return any(value is not None for value in output["specs"].values())


def render_title(rng, category, frags):
    tokens = [CATEGORY_NOUNS[category]] + list(frags)
    noise_pool = COMMON_NOISE + CATEGORY_NOISE[category]
    noise = rng.sample(noise_pool, rng.randint(3, 6))
    tokens.extend(noise)
    rng.shuffle(tokens)
    title = tokens[0]
    for token in tokens[1:]:
        title += choice(rng, SEPARATORS) + token
    if maybe(rng, 0.35):
        promo = choice(rng, ["官方正品", "旗舰店", "热卖", "新品", "推荐"])
        title = f"【{promo}】{title}"
    return title


def build_split_entities(rng, category, pool_size=240):
    seen = set()
    entities = []
    gen = GENERATORS[category]
    while len(entities) < pool_size:
        output, frags = gen(rng)
        if not has_attributes(output):
            continue
        key = entity_key(output)
        if key in seen:
            continue
        seen.add(key)
        entities.append({"key": key, "output": output, "frags": frags})
    entities.sort(key=lambda item: hashlib.sha1(item["key"].encode("utf-8")).hexdigest())
    train_entities = entities[:140]
    val_entities = entities[140:160]
    test_entities = entities[160:200]
    return train_entities, val_entities, test_entities


def build_dataset(seed=42):
    rng = random.Random(seed)
    split_samples = {"train": [], "val": [], "test": []}
    entity_groups = {"train": set(), "val": set(), "test": set()}
    split_entities_by_category = defaultdict(dict)

    for category in CATEGORIES:
        train_entities, val_entities, test_entities = build_split_entities(rng, category)
        split_entities_by_category[category]["train"] = train_entities
        split_entities_by_category[category]["val"] = val_entities
        split_entities_by_category[category]["test"] = test_entities
        for split, entities in [("train", train_entities), ("val", val_entities), ("test", test_entities)]:
            for entity in entities:
                entity_groups[split].add(entity["key"])

        train_multiplicity = [2] * 60 + [1] * 80
        val_multiplicity = [2] * 5 + [1] * 15
        test_multiplicity = [1] * 40

        for entities, multiplicities, split in [
            (train_entities, train_multiplicity, "train"),
            (val_entities, val_multiplicity, "val"),
            (test_entities, test_multiplicity, "test"),
        ]:
            for entity, times in zip(entities, multiplicities):
                for _ in range(times):
                    title = render_title(rng, category, entity["frags"])
                    split_samples[split].append(
                        {
                            "category": category,
                            "title": title,
                            "output": json.loads(json.dumps(entity["output"], ensure_ascii=False)),
                        }
                    )

    rows = {}
    for split in ["train", "val", "test"]:
        samples = split_samples[split]
        rng.shuffle(samples)
        split_rows = []
        for index, sample in enumerate(samples):
            split_rows.append(
                {
                    "id": f"{split}_{index:05d}",
                    "category": sample["category"],
                    "title": sample["title"],
                    "output": sample["output"],
                }
            )
        rows[split] = split_rows

    overlap = {
        "train_val": len(entity_groups["train"] & entity_groups["val"]),
        "train_test": len(entity_groups["train"] & entity_groups["test"]),
        "val_test": len(entity_groups["val"] & entity_groups["test"]),
    }
    assert all(value == 0 for value in overlap.values()), overlap
    assert len(rows["train"]) == 2000 and len(rows["val"]) == 250 and len(rows["test"]) == 400

    per_category = {}
    null_rates = {}
    title_lengths = []
    for split in ["train", "val", "test"]:
        per_category[split] = dict(Counter(row["category"] for row in rows[split]))
        field_counter = Counter()
        field_total = Counter()
        for row in rows[split]:
            title_lengths.append(len(row["title"]))
            output = row["output"]
            for field in ["category", "brand", "model", "color"]:
                field_total[field] += 1
                if output[field] is None:
                    field_counter[field] += 1
            for key in SPEC_KEYS[row["category"]]:
                field_total["specs." + key] += 1
                if output["specs"][key] is None:
                    field_counter["specs." + key] += 1
        rates = {field: round(field_counter[field] / field_total[field], 4) for field in sorted(field_total)}
        null_rates[split] = rates

    stats = {
        "seed": seed,
        "total": sum(len(rows[split]) for split in rows),
        "splits": {split: len(rows[split]) for split in rows},
        "per_category": {split: per_category[split] for split in ["train", "val", "test"]},
        "spec_keys": SPEC_KEYS,
        "entity_groups": {split: len(entity_groups[split]) for split in ["train", "val", "test"]},
        "entity_overlap": overlap,
        "null_rates": null_rates,
        "title_length": {
            "min": min(title_lengths),
            "max": max(title_lengths),
            "mean": round(sum(title_lengths) / len(title_lengths), 2),
        },
    }
    return rows, stats


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build the synthetic product-title attribute dataset.")
    parser.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows, stats = build_dataset(args.seed)
    for split in ["train", "val", "test"]:
        write_jsonl(os.path.join(args.out_dir, f"{split}.jsonl"), rows[split])
    with open(os.path.join(args.out_dir, "dataset_stats.json"), "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    print(json.dumps(stats["splits"], ensure_ascii=False), "total=", stats["total"], "overlap=", stats["entity_overlap"])


if __name__ == "__main__":
    main()
