# 程序化合成 SQL 慢查询诊断数据集：DDL + SQL + EXPLAIN -> 严格 JSON 诊断
import json      # 样本存成 JSONL，一行一条
import random    # 随机化表名/数值/rows，避免模型背模板
from collections import Counter  # 质检时统计每类条数

# 11 个类别枚举，顺序固定，后面生成和评测都用它
CATEGORIES = [
    "missing_index", "implicit_type_conversion", "function_on_indexed_col",
    "deep_pagination", "leading_wildcard_like", "leftmost_prefix_violation",
    "or_index_invalidation", "filesort_temp_table", "select_star_back_table",
    "subquery_or_in_inefficiency", "healthy",
]

# 每类条数切分：慢查询每类 74/18/18，healthy 120/40/40，合计 860/220/220
SPLIT_COUNTS = {c: (74, 18, 18) for c in CATEGORIES if c != "healthy"}
SPLIT_COUNTS["healthy"] = (120, 40, 40)

# 6 套 Schema 家族：前 4 套训练、第 5 套验证、第 6 套测试，表名零重叠防泄漏
# 每张表：表名、列（列名+类型）、主键；索引不在这里写死，生成样本时按类别决定加不加
SCHEMA_FAMILIES = {
    "ecommerce": [
        {"table": "orders", "pk": "id", "cols": [("id", "BIGINT"), ("order_no", "VARCHAR(32)"),
         ("user_id", "BIGINT"), ("status", "TINYINT"), ("amount", "DECIMAL(10,2)"), ("created_at", "DATETIME")]},
        {"table": "products", "pk": "id", "cols": [("id", "BIGINT"), ("sku", "VARCHAR(32)"),
         ("category_id", "BIGINT"), ("price", "DECIMAL(10,2)"), ("stock", "INT")]},
        {"table": "order_items", "pk": "id", "cols": [("id", "BIGINT"), ("order_id", "BIGINT"),
         ("product_id", "BIGINT"), ("quantity", "INT")]},
    ],
    "social": [
        {"table": "users", "pk": "id", "cols": [("id", "BIGINT"), ("phone", "VARCHAR(20)"),
         ("city", "VARCHAR(32)"), ("register_time", "DATETIME")]},
        {"table": "posts", "pk": "id", "cols": [("id", "BIGINT"), ("author_id", "BIGINT"),
         ("title", "VARCHAR(128)"), ("like_count", "INT"), ("created_at", "DATETIME")]},
        {"table": "comments", "pk": "id", "cols": [("id", "BIGINT"), ("post_id", "BIGINT"),
         ("user_id", "BIGINT"), ("created_at", "DATETIME")]},
    ],
    "finance": [
        {"table": "accounts", "pk": "id", "cols": [("id", "BIGINT"), ("account_no", "VARCHAR(32)"),
         ("balance", "DECIMAL(14,2)"), ("status", "TINYINT")]},
        {"table": "transactions", "pk": "id", "cols": [("id", "BIGINT"), ("account_id", "BIGINT"),
         ("amount", "DECIMAL(14,2)"), ("created_at", "DATETIME")]},
        {"table": "loans", "pk": "id", "cols": [("id", "BIGINT"), ("user_id", "BIGINT"),
         ("principal", "DECIMAL(14,2)"), ("due_date", "DATE")]},
    ],
    "logistics": [
        {"table": "shipments", "pk": "id", "cols": [("id", "BIGINT"), ("tracking_no", "VARCHAR(32)"),
         ("warehouse_id", "BIGINT"), ("status", "TINYINT"), ("shipped_at", "DATETIME")]},
        {"table": "warehouses", "pk": "id", "cols": [("id", "BIGINT"), ("city", "VARCHAR(32)"),
         ("capacity", "INT")]},
        {"table": "routes", "pk": "id", "cols": [("id", "BIGINT"), ("shipment_id", "BIGINT"),
         ("node_city", "VARCHAR(32)"), ("arrived_at", "DATETIME")]},
    ],
    "content": [
        {"table": "articles", "pk": "id", "cols": [("id", "BIGINT"), ("author_id", "BIGINT"),
         ("title", "VARCHAR(128)"), ("view_count", "INT"), ("published_at", "DATETIME")]},
        {"table": "videos", "pk": "id", "cols": [("id", "BIGINT"), ("uploader_id", "BIGINT"),
         ("duration_sec", "INT"), ("published_at", "DATETIME")]},
        {"table": "tags", "pk": "id", "cols": [("id", "BIGINT"), ("name", "VARCHAR(32)"),
         ("article_count", "INT")]},
    ],
    "device_logs": [
        {"table": "devices", "pk": "id", "cols": [("id", "BIGINT"), ("device_code", "VARCHAR(32)"),
         ("factory_id", "BIGINT"), ("status", "TINYINT")]},
        {"table": "sensor_logs", "pk": "id", "cols": [("id", "BIGINT"), ("device_id", "BIGINT"),
         ("temperature", "DECIMAL(6,2)"), ("recorded_at", "DATETIME")]},
        {"table": "alerts", "pk": "id", "cols": [("id", "BIGINT"), ("device_id", "BIGINT"),
         ("level", "TINYINT"), ("created_at", "DATETIME")]},
    ],
}
TRAIN_FAMILIES = ["ecommerce", "social", "finance", "logistics"]  # 训练集只用这 4 套
VAL_FAMILIES = ["content"]       # 验证集
TEST_FAMILIES = ["device_logs"]  # 测试集，模型训练时完全没见过

# print(len(CATEGORIES), sum(sum(v) for v in SPLIT_COUNTS.values()))  # 期望输出：11 1300

# ---------- 拼装工具：所有类别共用 ----------
def pick_table(rng, families):  # 从指定家族里随机挑一张表
    fam = rng.choice(families)
    return rng.choice(SCHEMA_FAMILIES[fam])

def make_ddl(table, indexes):  # indexes 是索引列元组列表，如 [("user_id",), ("status", "created_at")]
    lines = [f"  {name} {typ}" + (" PRIMARY KEY" if name == table["pk"] else "")
             for name, typ in table["cols"]]  # 每列一行，主键列标注 PRIMARY KEY
    for idx in indexes:  # 索引名按列名拼：idx_列1_列2
        lines.append(f"  KEY idx_{'_'.join(idx)} ({', '.join(idx)})")
    return f"CREATE TABLE {table['table']} (\n" + ",\n".join(lines) + "\n);"

def make_explain(table_name, type_, possible_keys, key, rows, extra):
    # 统一成 MySQL 8 EXPLAIN 的精简一行格式，所有样本保持一致
    return (f"id=1 | select_type=SIMPLE | table={table_name} | type={type_} | "
            f"possible_keys={possible_keys} | key={key} | rows={rows} | Extra={extra}")

def literal(rng, col_type):  # 按列类型生成一个字面量值
    if "VARCHAR" in col_type:
        return f"'{rng.randint(100000, 999999)}'"  # 字符串带引号
    if "DECIMAL" in col_type:
        return f"{rng.randint(10, 9999)}.00"
    if "DATETIME" in col_type:
        return f"'2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} 00:00:00'"
    if "DATE" in col_type:
        return f"'2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}'"
    if "TINYINT" in col_type:
        return str(rng.randint(0, 5))  # 状态类小整数
    return str(rng.randint(1, 100000))

def make_sample(ddl, sql, explain, answer):  # 组装成训练样本：输入拼成 user，答案转 JSON 字符串
    user = f"DDL:\n{ddl}\nSQL:\n{sql}\nEXPLAIN:\n{explain}"
    return {"user": user, "assistant": json.dumps(answer, ensure_ascii=False)}

def answer(is_slow, category, severity, root_cause, index, rewrite):  # 6 字段固定顺序
    return {"is_slow_query": is_slow, "category": category, "severity": severity,
            "root_cause": root_cause, "recommended_index": index, "rewrite_sql": rewrite}

# ---------- 类别 1：缺索引 ----------
def gen_missing_index(rng, families):
    t = pick_table(rng, families)
    col, typ = rng.choice([(n, ty) for n, ty in t["cols"] if n != t["pk"]])  # 挑一个非主键列当查询条件
    ddl = make_ddl(t, [])  # 关键：这张表除了主键没有任何索引，所以条件列没索引
    sql = f"SELECT {t['pk']}, {col} FROM {t['table']} WHERE {col} = {literal(rng, typ)};"
    rows = rng.randint(100000, 900000)  # 全表扫描，rows 是大表量级
    explain = make_explain(t["table"], "ALL", "NULL", "NULL", rows, "Using where")
    ans = answer(True, "missing_index", "high",
                 f"{t['table']} 表的查询条件列 {col} 没有索引，EXPLAIN 显示 type=ALL 全表扫描约 {rows} 行。",
                 f"ALTER TABLE {t['table']} ADD INDEX idx_{col} ({col});", None)
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 4：深分页 ----------
def gen_deep_pagination(rng, families):
    t = pick_table(rng, families)
    offset = rng.choice([50000, 100000, 200000, 500000])  # 深分页核心：offset 很大
    page = rng.choice([10, 20, 50])
    ddl = make_ddl(t, [])  # 按主键排序走主键索引，不需要额外索引
    sql = f"SELECT * FROM {t['table']} ORDER BY {t['pk']} LIMIT {offset}, {page};"
    explain = make_explain(t["table"], "index", "PRIMARY", "PRIMARY", offset + page, "")
    ans = answer(True, "deep_pagination", "high",
                 f"{t['table']} 表 LIMIT offset={offset}，MySQL 需扫描并丢弃前 {offset} 行才返回 {page} 行。",
                 None,
                 f"SELECT * FROM {t['table']} WHERE {t['pk']} > ? ORDER BY {t['pk']} LIMIT {page};")
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 2：隐式类型转换（索引存在但没用上） ----------
def gen_implicit_type_conversion(rng, families):
    # 必须挑有 VARCHAR 列的表，因为这类问题是字符串列传了数字
    tables = [t for fam in families for t in SCHEMA_FAMILIES[fam]
              if any("VARCHAR" in ty for _, ty in t["cols"])]
    t = rng.choice(tables)
    col, typ = rng.choice([(n, ty) for n, ty in t["cols"] if "VARCHAR" in ty])
    ddl = make_ddl(t, [(col,)])  # 关键：索引是有的，possible_keys 能看到它
    num = rng.randint(10000000, 99999999)
    sql = f"SELECT {t['pk']} FROM {t['table']} WHERE {col} = {num};"  # 坑：没加引号，传了整型
    rows = rng.randint(100000, 900000)
    explain = make_explain(t["table"], "ALL", f"idx_{col}", "NULL", rows, "Using where")
    ans = answer(True, "implicit_type_conversion", "high",
                 f"{t['table']} 表 {col} 为 {typ}，查询传入整型字面量引发隐式类型转换，idx_{col} 失效并全表扫描约 {rows} 行。",
                 None,
                 f"SELECT {t['pk']} FROM {t['table']} WHERE {col} = '{num}';")  # 改写：补引号
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 3：索引列套函数 ----------
def gen_function_on_indexed_col(rng, families):
    # 必须挑有 DATETIME 列的表，经典坑是 YEAR(created_at)=2026
    tables = [t for fam in families for t in SCHEMA_FAMILIES[fam]
              if any("DATETIME" in ty for _, ty in t["cols"])]
    t = rng.choice(tables)
    col = rng.choice([n for n, ty in t["cols"] if "DATETIME" in ty])
    ddl = make_ddl(t, [(col,)])  # 索引有，但函数把它废了
    year = rng.choice([2024, 2025, 2026])
    sql = f"SELECT {t['pk']} FROM {t['table']} WHERE YEAR({col}) = {year};"
    rows = rng.randint(100000, 900000)
    explain = make_explain(t["table"], "ALL", f"idx_{col}", "NULL", rows, "Using where")
    ans = answer(True, "function_on_indexed_col", "high",
                 f"{t['table']} 表对索引列 {col} 使用 YEAR() 函数，idx_{col} 无法定位，全表扫描约 {rows} 行。",
                 None,
                 f"SELECT {t['pk']} FROM {t['table']} WHERE {col} >= '{year}-01-01' AND {col} < '{year + 1}-01-01';")
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 5：前导通配符 LIKE ----------
def gen_leading_wildcard_like(rng, families):
    tables = [t for fam in families for t in SCHEMA_FAMILIES[fam]
              if any("VARCHAR" in ty for _, ty in t["cols"])]
    t = rng.choice(tables)
    col, typ = rng.choice([(n, ty) for n, ty in t["cols"] if "VARCHAR" in ty])
    ddl = make_ddl(t, [(col,)])  # 索引有，但 % 开头让它没法定位
    kw = rng.choice(["phone", "sale", "vip", "2026", "abc"])
    sql = f"SELECT {t['pk']}, {col} FROM {t['table']} WHERE {col} LIKE '%{kw}%';"
    rows = rng.randint(100000, 900000)
    explain = make_explain(t["table"], "ALL", f"idx_{col}", "NULL", rows, "Using where")
    ans = answer(True, "leading_wildcard_like", "medium",
                 f"{t['table']} 表 {col} 使用前导通配符 LIKE '%{kw}%'，idx_{col} 无法按前缀定位，全表扫描约 {rows} 行。",
                 f"ALTER TABLE {t['table']} ADD FULLTEXT INDEX ft_{col} ({col});", None)
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 6：违背最左前缀 ----------
def gen_leftmost_prefix_violation(rng, families):
    tables = [t for fam in families for t in SCHEMA_FAMILIES[fam]
              if sum(n != t["pk"] for n, _ in t["cols"]) >= 3]  # 先排除非主键列不足三列的表
    t = rng.choice(tables)
    cols = [n for n, _ in t["cols"] if n != t["pk"]]
    a, b, c = rng.sample(cols, 3)  # 联合索引三列，随机挑
    ddl = make_ddl(t, [(a, b, c)])  # 联合索引 (a,b,c)，必须从 a 开始用
    b_type = dict(t["cols"])[b]
    sql = f"SELECT {t['pk']} FROM {t['table']} WHERE {b} = {literal(rng, b_type)};"  # 坑：跳过 a 只查 b
    rows = rng.randint(100000, 900000)
    explain = make_explain(t["table"], "ALL", f"idx_{a}_{b}_{c}", "NULL", rows, "Using where")
    ans = answer(True, "leftmost_prefix_violation", "medium",
                 f"{t['table']} 表联合索引 idx_{a}_{b}_{c} 违背最左前缀：查询未带首列 {a} 只查 {b}，索引失效全表扫描约 {rows} 行。",
                 f"ALTER TABLE {t['table']} ADD INDEX idx_{b} ({b});", None)
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 7：OR 导致索引失效 ----------
def gen_or_index_invalidation(rng, families):
    t = pick_table(rng, families)
    cols = [(n, ty) for n, ty in t["cols"] if n != t["pk"]]
    (a, a_ty), (b, b_ty) = rng.sample(cols, 2)  # a 有索引，b 没索引
    ddl = make_ddl(t, [(a,)])
    sql = (f"SELECT {t['pk']} FROM {t['table']} WHERE {a} = {literal(rng, a_ty)} "
           f"OR {b} = {literal(rng, b_ty)};")  # 坑：OR 一边没索引，整条走全表扫描
    rows = rng.randint(100000, 900000)
    explain = make_explain(t["table"], "ALL", f"idx_{a}", "NULL", rows, "Using where")
    ans = answer(True, "or_index_invalidation", "medium",
                 f"{t['table']} 表 OR 条件中 {b} 无索引，idx_{a} 无法单独生效，全表扫描约 {rows} 行。",
                 f"ALTER TABLE {t['table']} ADD INDEX idx_{b} ({b});", None)
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 8：Filesort 排序 ----------
def gen_filesort_temp_table(rng, families):
    t = pick_table(rng, families)
    cols = [(n, ty) for n, ty in t["cols"] if n != t["pk"]]
    (a, a_ty), (b, _) = rng.sample(cols, 2)  # a 是过滤列，b 是排序列
    ddl = make_ddl(t, [(a,)])  # 只有 a 的单列索引，排序帮不上忙
    sql = (f"SELECT {t['pk']}, {a}, {b} FROM {t['table']} "
           f"WHERE {a} = {literal(rng, a_ty)} ORDER BY {b};")
    rows = rng.randint(1000, 50000)
    explain = make_explain(t["table"], "ref", f"idx_{a}", f"idx_{a}", rows, "Using filesort")
    ans = answer(True, "filesort_temp_table", "medium",
                 f"{t['table']} 表按 {b} 排序无可用索引，EXPLAIN 显示 Using filesort，需对约 {rows} 行额外排序。",
                 f"ALTER TABLE {t['table']} ADD INDEX idx_{a}_{b} ({a}, {b});", None)
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 9：SELECT * 回表 ----------
def gen_select_star_back_table(rng, families):
    t = pick_table(rng, families)
    col, typ = rng.choice([(n, ty) for n, ty in t["cols"] if n != t["pk"]])
    ddl = make_ddl(t, [(col,)])
    val = literal(rng, typ)  # 先定值，原 SQL 和改写共用
    sql = f"SELECT * FROM {t['table']} WHERE {col} = {val};"
    rows = rng.randint(100, 10000)
    explain = make_explain(t["table"], "ref", f"idx_{col}", f"idx_{col}", rows, "")
    explicit = f"{t['pk']}, {col}"  # 只需主键和条件列时，二级索引即可覆盖
    ans = answer(True, "select_star_back_table", "low",
                 f"{t['table']} 表 SELECT * 需回表读取约 {rows} 行，若只需主键和 {col}，可利用 idx_{col} 覆盖查询。",
                 None,
                 f"SELECT {explicit} FROM {t['table']} WHERE {col} = {val};")
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 10：低效子查询 / 大 IN ----------
# 每项指定外表、外层条件列、内表、子查询返回列，避免把无关的编号拼在一起
SUBQUERY_LINKS = {
    "ecommerce": [("order_items", "order_id", "orders", "id"),
                  ("order_items", "product_id", "products", "id")],
    "social": [("comments", "post_id", "posts", "id"), ("comments", "user_id", "users", "id"),
               ("posts", "author_id", "users", "id")],
    "finance": [("transactions", "account_id", "accounts", "id")],
    "logistics": [("shipments", "warehouse_id", "warehouses", "id"),
                  ("routes", "shipment_id", "shipments", "id")],
    "content": [("articles", "author_id", "videos", "uploader_id")],  # 作者和上传者共用用户编号
    "device_logs": [("sensor_logs", "device_id", "devices", "id"),
                    ("alerts", "device_id", "devices", "id")],
}

def gen_subquery_or_in_inefficiency(rng, families):
    fam = rng.choice(families)
    outer, fk, inner, target = rng.choice(SUBQUERY_LINKS[fam])  # 同家族内挑一组关联列
    tables = {t["table"]: t for t in SCHEMA_FAMILIES[fam]}
    t1, t2 = tables[outer], tables[inner]
    col2, typ2 = rng.choice([(n, ty) for n, ty in t2["cols"] if n not in (t2["pk"], target)])
    distinct = "" if target == t2["pk"] else "DISTINCT "  # 同一用户可能上传多个视频，去重保持 IN 语义
    val = literal(rng, typ2)  # 先定值，原 SQL 和改写共用，保证对得上
    ddl = make_ddl(t1, []) + "\n" + make_ddl(t2, [])  # 两张表 DDL 都给
    sql = (f"SELECT {t1['pk']} FROM {t1['table']} WHERE {fk} IN "
           f"(SELECT {target} FROM {t2['table']} WHERE {col2} = {val});")
    rows = rng.randint(50000, 500000)
    explain = (f"id=1 | select_type=PRIMARY | table={t1['table']} | type=ALL | possible_keys=NULL | "
               f"key=NULL | rows={rows} | Extra=Using where\n"
               f"id=2 | select_type=DEPENDENT SUBQUERY | table={t2['table']} | type=ALL | "
               f"possible_keys=NULL | key=NULL | rows={rows // 10} | Extra=Using where")
    ans = answer(True, "subquery_or_in_inefficiency", "medium",
                 f"{outer} 表的 {fk} 无索引，外层扫描约 {rows} 行，依赖子查询每次扫描 {inner} 约 {rows // 10} 行。",
                 f"ALTER TABLE {t1['table']} ADD INDEX idx_{fk} ({fk});",
                 f"SELECT {distinct}t.{t1['pk']} FROM {outer} t JOIN {inner} s "
                 f"ON t.{fk} = s.{target} WHERE s.{col2} = {val};")
    return make_sample(ddl, sql, explain, ans)

# ---------- 类别 11：健康查询拒识（防模型乱报警） ----------
def gen_healthy(rng, families):
    t = pick_table(rng, families)
    col, typ = rng.choice([(n, ty) for n, ty in t["cols"] if n != t["pk"]])
    strings = [n for n, ty in t["cols"] if "VARCHAR" in ty]  # 仅字符串列适合前缀匹配
    variants = ["eq", "pk", "small_limit"]
    if strings:
        variants.append("prefix_like")
    variant = rng.choice(variants)
    if variant == "pk":  # 主键点查，最健康
        ddl = make_ddl(t, [])
        sql = f"SELECT {t['pk']}, {col} FROM {t['table']} WHERE {t['pk']} = {rng.randint(1, 100000)};"
        explain = make_explain(t["table"], "const", "PRIMARY", "PRIMARY", 1, "")
        cause = f"查询命中主键索引（type=const，rows=1），无全表扫描或排序风险。"
    elif variant == "prefix_like":  # 前缀 LIKE 能走索引，和前导通配形成对照
        col = rng.choice(strings)
        ddl = make_ddl(t, [(col,)])
        sql = f"SELECT {t['pk']} FROM {t['table']} WHERE {col} LIKE 'abc%';"
        explain = make_explain(t["table"], "range", f"idx_{col}", f"idx_{col}",
                               rng.randint(1, 100), "Using where; Using index")
        cause = f"前缀 LIKE 命中 idx_{col} 范围扫描，行数可控，无需优化。"
    elif variant == "small_limit":  # 小分页健康，和深分页形成对照
        ddl = make_ddl(t, [])
        sql = f"SELECT {t['pk']}, {col} FROM {t['table']} ORDER BY {t['pk']} LIMIT 20;"
        explain = make_explain(t["table"], "index", "PRIMARY", "PRIMARY", 20, "Using index")
        cause = "按主键排序取前 20 行，扫描行数小，无深分页问题。"
    else:  # 索引等值查询
        ddl = make_ddl(t, [(col,)])
        sql = f"SELECT {t['pk']}, {col} FROM {t['table']} WHERE {col} = {literal(rng, typ)};"
        explain = make_explain(t["table"], "ref", f"idx_{col}", f"idx_{col}",
                               rng.randint(1, 100), "Using index")
        cause = f"查询命中 idx_{col}（type=ref），行数可控，无需优化。"
    ans = answer(False, "healthy", "none", cause, None, None)  # 健康类建议字段全 null
    return make_sample(ddl, sql, explain, ans)

# rng = random.Random(42)
# for gen in (gen_missing_index, gen_deep_pagination,
#             gen_implicit_type_conversion, gen_function_on_indexed_col, gen_leading_wildcard_like,
#             gen_leftmost_prefix_violation, gen_or_index_invalidation, gen_filesort_temp_table,
#             gen_select_star_back_table, gen_subquery_or_in_inefficiency, gen_healthy):
#     s = gen(rng, TRAIN_FAMILIES)
#     print(s["user"]); print(s["assistant"]); print("---")

# ---------- 主程序：生成、质检、落盘 ----------
GENERATORS = {  # 类别名 -> 生成函数
    "missing_index": gen_missing_index,
    "implicit_type_conversion": gen_implicit_type_conversion,
    "function_on_indexed_col": gen_function_on_indexed_col,
    "deep_pagination": gen_deep_pagination,
    "leading_wildcard_like": gen_leading_wildcard_like,
    "leftmost_prefix_violation": gen_leftmost_prefix_violation,
    "or_index_invalidation": gen_or_index_invalidation,
    "filesort_temp_table": gen_filesort_temp_table,
    "select_star_back_table": gen_select_star_back_table,
    "subquery_or_in_inefficiency": gen_subquery_or_in_inefficiency,
    "healthy": gen_healthy,
}

def build_split(rng, families, split_idx):  # split_idx: 0=train 1=val 2=test
    samples = []
    for cat in CATEGORIES:  # 每类按配比生成
        for _ in range(SPLIT_COUNTS[cat][split_idx]):
            samples.append(GENERATORS[cat](rng, families))
    rng.shuffle(samples)  # 打乱顺序，避免同类扎堆
    return samples

def check(samples, name, split_idx):  # 质检：JSON 合法、6 字段齐全、每类配比准确
    cats = Counter()
    for s in samples:
        ans = json.loads(s["assistant"])  # 解析失败会直接报错，说明生成有 bug
        assert set(ans) == {"is_slow_query", "category", "severity",
                            "root_cause", "recommended_index", "rewrite_sql"}
        cats[ans["category"]] += 1
    assert cats == {cat: counts[split_idx] for cat, counts in SPLIT_COUNTS.items()}, f"{name} 配比错误"
    print(name, len(samples), dict(cats))

def tables_of(samples):  # 提取样本里出现的所有表名，查泄漏用
    import re
    names = set()
    for s in samples:
        names |= set(re.findall(r"CREATE TABLE (\w+)", s["user"]))
    return names

if __name__ == "__main__":
    from pathlib import Path
    rng = random.Random(42)  # 固定种子，可复现
    train = build_split(rng, TRAIN_FAMILIES, 0)
    val = build_split(rng, VAL_FAMILIES, 1)
    test = build_split(rng, TEST_FAMILIES, 2)
    splits = [("train", train), ("val", val), ("test", test)]
    for split_idx, (name, data) in enumerate(splits):
        check(data, name, split_idx)
    # 零泄漏断言：三集合表名交集必须为空
    assert not (tables_of(train) & tables_of(test)), "train/test 表名泄漏"
    assert not (tables_of(train) & tables_of(val)), "train/val 表名泄漏"
    assert not (tables_of(val) & tables_of(test)), "val/test 表名泄漏"
    print("零泄漏通过")
    out = Path(__file__).resolve().parent.parent / "data"  # 输出到项目 data 目录
    out.mkdir(parents=True, exist_ok=True)  # 首次运行时创建输出目录
    for name, data in splits:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for s in data:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    # sample_eval：test 里每类取 1 条，共 11 条供评审看格式
    seen, sample = set(), []
    for s in test:
        cat = json.loads(s["assistant"])["category"]
        if cat not in seen:
            seen.add(cat); sample.append(s)
    assert seen == set(CATEGORIES) and len(sample) == len(CATEGORIES), "评审样本需每类一条"
    print("sample_eval", len(sample))
    with open(out / "sample_eval.jsonl", "w", encoding="utf-8") as f:
        for s in sample:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("已写入", out)
