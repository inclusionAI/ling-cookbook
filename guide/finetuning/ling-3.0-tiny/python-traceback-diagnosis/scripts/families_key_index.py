#!/usr/bin/env python3
"""32 distinct Python program families for KeyError (16) and IndexError (16)."""

from __future__ import annotations

from scripts.family_schema import FamilySpec

KEY_INDEX_FAMILIES: list[FamilySpec] = [
    # =========================================================================
    # KeyError -> missing_dict_key (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="key_missing_01",
        split="train",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def resolve_timeout(config, service):\n"
            "    overrides = config.get('timeouts', {})\n"
            "    base = config.get('default_timeout', 30)\n"
            "    selected = overrides.get(service, base)\n"
            "    return max(1, selected)\n"
        ),
        fixed_line="    selected = overrides.get(service, base)",
        buggy_line="    selected = overrides[service]",
        explanation="Direct lookup overrides[service] raises KeyError for unconfigured services; use overrides.get(service, base).",
        trigger_tests=(
            "assert resolve_timeout({'timeouts': {'auth': 10}, 'default_timeout': 25}, 'billing') == 25",
            "assert resolve_timeout({'timeouts': {'search': 5}, 'default_timeout': 40}, 'orders') == 40",
            "assert resolve_timeout({'timeouts': {}}, 'gateway') == 30",
            "assert resolve_timeout({'timeouts': {'api': 12}, 'default_timeout': 15}, 'worker') == 15",
        ),
        regression_tests=(
            "assert resolve_timeout({'timeouts': {'auth': 10}, 'default_timeout': 25}, 'auth') == 10\n"
            "assert resolve_timeout({'timeouts': {'cache': 0}, 'default_timeout': 20}, 'cache') == 1"
        ),
        renames=(
            {"resolve_timeout": "get_service_deadline", "config": "cfg", "service": "svc", "overrides": "custom_map"},
            {"resolve_timeout": "lookup_timeout_sec", "config": "settings", "service": "endpoint", "base": "fallback"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_02",
        split="train",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def count_event_tags(events):\n"
            "    counts = {}\n"
            "    for ev in events:\n"
            "        tag = ev.get('tag', 'general')\n"
            "        counts[tag] = counts.get(tag, 0) + 1\n"
            "    return counts\n"
        ),
        fixed_line="        counts[tag] = counts.get(tag, 0) + 1",
        buggy_line="        counts[tag] = counts[tag] + 1",
        explanation="Incrementing counts[tag] before initializing unseen tags raises KeyError; use counts.get(tag, 0) + 1.",
        trigger_tests=(
            "assert count_event_tags([{'tag': 'login'}, {'tag': 'login'}, {'tag': 'pay'}]) == {'login': 2, 'pay': 1}",
            "assert count_event_tags([{'tag': 'click'}]) == {'click': 1}",
            "assert count_event_tags([{'tag': 'a'}, {'tag': 'b'}, {'tag': 'c'}]) == {'a': 1, 'b': 1, 'c': 1}",
            "assert count_event_tags([{'id': 1}, {'tag': 'sync'}]) == {'general': 1, 'sync': 1}",
        ),
        regression_tests="assert count_event_tags([]) == {}",
        renames=(
            {"count_event_tags": "tally_labels", "events": "records", "counts": "freq", "tag": "label"},
            {"count_event_tags": "summarize_tags", "events": "items", "counts": "buckets", "ev": "row"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_03",
        split="train",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def compute_shipping_fee(order, zone_rates):\n"
            "    weight = order.get('weight_kg', 1.0)\n"
            "    zone = order.get('zone', 'domestic')\n"
            "    rate = zone_rates.get(zone, 12.0)\n"
            "    fee = round(weight * rate, 2)\n"
            "    return fee\n"
        ),
        fixed_line="    rate = zone_rates.get(zone, 12.0)",
        buggy_line="    rate = zone_rates[zone]",
        explanation="Indexing zone_rates[zone] raises KeyError for unknown shipping zones; fall back with zone_rates.get(zone, 12.0).",
        trigger_tests=(
            "assert compute_shipping_fee({'weight_kg': 2.0, 'zone': 'remote'}, {'domestic': 5.0}) == 24.0",
            "assert compute_shipping_fee({'weight_kg': 1.5, 'zone': 'island'}, {'intl': 9.0}) == 18.0",
            "assert compute_shipping_fee({'weight_kg': 3.0}, {'eu': 8.0}) == 36.0",
            "assert compute_shipping_fee({'weight_kg': 0.5, 'zone': 'apac'}, {}) == 6.0",
        ),
        regression_tests="assert compute_shipping_fee({'weight_kg': 2.0, 'zone': 'eu'}, {'eu': 7.5}) == 15.0",
        renames=(
            {"compute_shipping_fee": "calc_freight_cost", "order": "parcel", "zone_rates": "tariffs", "fee": "cost"},
            {"compute_shipping_fee": "estimate_delivery_fee", "weight": "mass", "rate": "unit_rate"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_04",
        split="train",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def merge_feature_flags(defaults, overrides):\n"
            "    merged = {}\n"
            "    for flag, val in defaults.items():\n"
            "        merged[flag] = overrides.get(flag, val)\n"
            "    return merged\n"
        ),
        fixed_line="        merged[flag] = overrides.get(flag, val)",
        buggy_line="        merged[flag] = overrides[flag]",
        explanation="Reading overrides[flag] fails when a flag is not overridden; use overrides.get(flag, val) to preserve defaults.",
        trigger_tests=(
            "assert merge_feature_flags({'dark_mode': False, 'beta': True}, {'dark_mode': True}) == {'dark_mode': True, 'beta': True}",
            "assert merge_feature_flags({'cache': True, 'trace': False}, {}) == {'cache': True, 'trace': False}",
            "assert merge_feature_flags({'v2': False, 'audit': True}, {'v2': True}) == {'v2': True, 'audit': True}",
            "assert merge_feature_flags({'retry': True}, {'other': False}) == {'retry': True}",
        ),
        regression_tests="assert merge_feature_flags({'a': 1}, {'a': 2}) == {'a': 2}",
        renames=(
            {"merge_feature_flags": "combine_toggles", "defaults": "base_flags", "overrides": "user_flags", "merged": "out"},
            {"merge_feature_flags": "apply_flag_overrides", "flag": "name", "val": "default_val"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_05",
        split="train",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def extract_contact_emails(profiles):\n"
            "    emails = []\n"
            "    for profile in profiles:\n"
            "        addr = profile.get('email')\n"
            "        if addr:\n"
            "            emails.append(addr.lower())\n"
            "    return emails\n"
        ),
        fixed_line="        addr = profile.get('email')",
        buggy_line="        addr = profile['email']",
        explanation="Subscripting profile['email'] raises KeyError when optional email is absent; use profile.get('email').",
        trigger_tests=(
            "assert extract_contact_emails([{'name': 'Ada'}, {'email': 'Bob@X.IO'}]) == ['bob@x.io']",
            "assert extract_contact_emails([{'id': 7}]) == []",
            "assert extract_contact_emails([{'email': 'A@B.COM'}, {'name': 'Lin'}]) == ['a@b.com']",
            "assert extract_contact_emails([{'phone': '123'}, {'email': 'C@D.ORG'}]) == ['c@d.org']",
        ),
        regression_tests="assert extract_contact_emails([{'email': 'Test@Example.com'}]) == ['test@example.com']",
        renames=(
            {"extract_contact_emails": "collect_emails", "profiles": "users", "profile": "user", "addr": "mail"},
            {"extract_contact_emails": "gather_addresses", "emails": "result", "addr": "raw_email"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_06",
        split="val",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def format_http_header(headers, key):\n"
            "    lowered = {k.lower(): v for k, v in headers.items()}\n"
            "    target = key.lower()\n"
            "    val = lowered.get(target, 'N/A')\n"
            "    return f'{key}: {val}'\n"
        ),
        fixed_line="    val = lowered.get(target, 'N/A')",
        buggy_line="    val = lowered[target]",
        explanation="Accessing lowered[target] raises KeyError when the header is missing; use lowered.get(target, 'N/A').",
        trigger_tests=(
            "assert format_http_header({'Content-Type': 'json'}, 'X-Request-Id') == 'X-Request-Id: N/A'",
            "assert format_http_header({}, 'Authorization') == 'Authorization: N/A'",
            "assert format_http_header({'Host': 'api.local'}, 'User-Agent') == 'User-Agent: N/A'",
        ),
        regression_tests="assert format_http_header({'X-Trace': '42'}, 'x-trace') == 'x-trace: 42'",
        renames=(
            {"format_http_header": "render_header_line", "headers": "hdrs", "lowered": "norm_map", "val": "value"},
            {"format_http_header": "describe_header", "key": "header_name", "target": "norm_key"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_07",
        split="test",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def compute_cart_subtotal(cart, catalog):\n"
            "    total = 0.0\n"
            "    for sku, qty in cart.items():\n"
            "        price = catalog.get(sku, 0.0)\n"
            "        if price > 0:\n"
            "            total += price * qty\n"
            "    return round(total, 2)\n"
        ),
        fixed_line="        price = catalog.get(sku, 0.0)",
        buggy_line="        price = catalog[sku]",
        explanation="Unlisted SKUs trigger KeyError on catalog[sku]; use catalog.get(sku, 0.0) to skip missing catalog entries.",
        trigger_tests=(
            "assert compute_cart_subtotal({'A1': 2, 'UNKNOWN': 1}, {'A1': 10.5}) == 21.0",
            "assert compute_cart_subtotal({'GHOST': 3}, {'B2': 4.0}) == 0.0",
            "assert compute_cart_subtotal({'X': 1, 'Y': 2}, {'Y': 5.25}) == 10.5",
        ),
        regression_tests="assert compute_cart_subtotal({'A1': 2, 'B2': 3}, {'A1': 4.0, 'B2': 1.5}) == 12.5",
        renames=(
            {"compute_cart_subtotal": "sum_basket_value", "cart": "basket", "catalog": "price_book", "sku": "item_code"},
            {"compute_cart_subtotal": "price_order_items", "total": "subtotal", "qty": "units"},
        ),
    ),
    FamilySpec(
        family_id="key_missing_08",
        split="test",
        exception_type="KeyError",
        root_cause="missing_dict_key",
        clean_code=(
            "def group_scores_by_team(rows):\n"
            "    board = {}\n"
            "    for team, pts in rows:\n"
            "        board.setdefault(team, []).append(pts)\n"
            "    return {k: sum(v) for k, v in board.items()}\n"
        ),
        fixed_line="        board.setdefault(team, []).append(pts)",
        buggy_line="        board[team].append(pts)",
        explanation="Appending to board[team] before creating its list raises KeyError; initialize via board.setdefault(team, []).append(pts).",
        trigger_tests=(
            "assert group_scores_by_team([('red', 5), ('blue', 3), ('red', 2)]) == {'red': 7, 'blue': 3}",
            "assert group_scores_by_team([('alpha', 10)]) == {'alpha': 10}",
            "assert group_scores_by_team([('east', 1), ('west', 4)]) == {'east': 1, 'west': 4}",
        ),
        regression_tests="assert group_scores_by_team([]) == {}",
        renames=(
            {"group_scores_by_team": "aggregate_team_points", "rows": "entries", "board": "grouped", "pts": "score"},
            {"group_scores_by_team": "sum_squad_scores", "team": "squad", "board": "buckets"},
        ),
    ),

    # =========================================================================
    # KeyError -> wrong_key_name (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="key_wrong_01",
        split="train",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "def make_user_record(uid, username):\n"
            "    return {'uid': uid, 'username': username}\n"
            "\n"
            "def greet_user(uid, username):\n"
            "    rec = make_user_record(uid, username)\n"
            "    name = rec['username']\n"
            "    return f'Hello, {name}!'\n"
        ),
        fixed_line="    name = rec['username']",
        buggy_line="    name = rec['user_name']",
        explanation="make_user_record stores 'username', not 'user_name'; fix the mismatched key literal to rec['username'].",
        trigger_tests=(
            "assert greet_user(1, 'alice') == 'Hello, alice!'",
            "assert greet_user(2, 'bob') == 'Hello, bob!'",
            "assert greet_user(99, 'chen') == 'Hello, chen!'",
            "assert greet_user(5, 'maya') == 'Hello, maya!'",
        ),
        regression_tests="assert make_user_record(3, 'zoe') == {'uid': 3, 'username': 'zoe'}",
        renames=(
            {"make_user_record": "build_account", "greet_user": "welcome_account", "rec": "acct"},
            {"make_user_record": "create_profile", "greet_user": "format_greeting", "name": "handle"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_02",
        split="train",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "SCHEMA_KEYS = ('sku', 'unit_price', 'quantity')\n"
            "\n"
            "def line_item_total(item):\n"
            "    qty = item['quantity']\n"
            "    price = item['unit_price']\n"
            "    return round(qty * price, 2)\n"
        ),
        fixed_line="    price = item['unit_price']",
        buggy_line="    price = item['unitPrice']",
        explanation="The schema defines snake_case key 'unit_price' rather than camelCase 'unitPrice'; fix the key name.",
        trigger_tests=(
            "assert line_item_total({'sku': 'A1', 'unit_price': 12.5, 'quantity': 2}) == 25.0",
            "assert line_item_total({'sku': 'B2', 'unit_price': 3.2, 'quantity': 5}) == 16.0",
            "assert line_item_total({'sku': 'C3', 'unit_price': 9.99, 'quantity': 1}) == 9.99",
            "assert line_item_total({'sku': 'D4', 'unit_price': 0.5, 'quantity': 4}) == 2.0",
        ),
        regression_tests="assert line_item_total({'sku': 'Z0', 'unit_price': 10.0, 'quantity': 0}) == 0.0",
        renames=(
            {"line_item_total": "calc_entry_amount", "item": "entry", "qty": "count"},
            {"line_item_total": "compute_row_cost", "item": "row", "price": "rate"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_03",
        split="train",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "def build_metrics_payload(latency_ms, status_code):\n"
            "    return {'latency_ms': latency_ms, 'status_code': status_code}\n"
            "\n"
            "def is_slow_ok(latency_ms, status_code):\n"
            "    data = build_metrics_payload(latency_ms, status_code)\n"
            "    ok = data['status_code'] == 200\n"
            "    slow = data['latency_ms'] > 500\n"
            "    return ok and slow\n"
        ),
        fixed_line="    slow = data['latency_ms'] > 500",
        buggy_line="    slow = data['latency'] > 500",
        explanation="Payload uses key 'latency_ms' instead of 'latency'; change lookup to data['latency_ms'].",
        trigger_tests=(
            "assert is_slow_ok(650, 200) is True",
            "assert is_slow_ok(120, 200) is False",
            "assert is_slow_ok(800, 500) is False",
            "assert is_slow_ok(501, 200) is True",
        ),
        regression_tests="assert is_slow_ok(500, 200) is False",
        renames=(
            {"build_metrics_payload": "pack_telemetry", "is_slow_ok": "check_slow_success", "data": "payload"},
            {"build_metrics_payload": "make_probe_dict", "is_slow_ok": "flag_slow_200", "ok": "is_ok"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_04",
        split="train",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "def summarize_repo(meta):\n"
            "    # Expected dict keys: 'owner', 'repo_name', 'stars'\n"
            "    owner = meta['owner']\n"
            "    repo = meta['repo_name']\n"
            "    stars = meta['stars']\n"
            "    return f'{owner}/{repo} ({stars})'\n"
        ),
        fixed_line="    repo = meta['repo_name']",
        buggy_line="    repo = meta['repository']",
        explanation="The metadata dictionary uses key 'repo_name' as documented, not 'repository'; update the key lookup.",
        trigger_tests=(
            "assert summarize_repo({'owner': 'ant', 'repo_name': 'ling', 'stars': 900}) == 'ant/ling (900)'",
            "assert summarize_repo({'owner': 'org', 'repo_name': 'sdk', 'stars': 12}) == 'org/sdk (12)'",
            "assert summarize_repo({'owner': 'dev', 'repo_name': 'cli', 'stars': 0}) == 'dev/cli (0)'",
            "assert summarize_repo({'owner': 'lab', 'repo_name': 'eval', 'stars': 45}) == 'lab/eval (45)'",
        ),
        regression_tests="assert summarize_repo({'owner': 'a', 'repo_name': 'b', 'stars': 1}) == 'a/b (1)'",
        renames=(
            {"summarize_repo": "format_project_badge", "meta": "info", "repo": "project"},
            {"summarize_repo": "render_repo_tag", "meta": "manifest", "stars": "star_cnt"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_05",
        split="train",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "def parse_db_dsn(host, port, dbname):\n"
            "    conn = {'host': host, 'port': port, 'dbname': dbname}\n"
            "    endpoint = f\"{conn['host']}:{conn['port']}/{conn['dbname']}\"\n"
            "    return endpoint\n"
        ),
        fixed_line="    endpoint = f\"{conn['host']}:{conn['port']}/{conn['dbname']}\"",
        buggy_line="    endpoint = f\"{conn['host']}:{conn['port']}/{conn['database']}\"",
        explanation="The connection dict defines key 'dbname', not 'database'; change conn['database'] to conn['dbname'].",
        trigger_tests=(
            "assert parse_db_dsn('localhost', 5432, 'app') == 'localhost:5432/app'",
            "assert parse_db_dsn('db.internal', 3306, 'orders') == 'db.internal:3306/orders'",
            "assert parse_db_dsn('10.0.0.5', 5433, 'ledger') == '10.0.0.5:5433/ledger'",
            "assert parse_db_dsn('pg-01', 6432, 'metrics') == 'pg-01:6432/metrics'",
        ),
        regression_tests="assert parse_db_dsn('127.0.0.1', 5432, 'test') == '127.0.0.1:5432/test'",
        renames=(
            {"parse_db_dsn": "format_db_uri", "conn": "params", "endpoint": "uri"},
            {"parse_db_dsn": "build_dsn_string", "conn": "cfg", "endpoint": "target"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_06",
        split="val",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "def pack_checkpoint(epoch, val_loss):\n"
            "    return {'epoch': epoch, 'val_loss': val_loss}\n"
            "\n"
            "def pick_best_checkpoint(checkpoints):\n"
            "    best = min(checkpoints, key=lambda c: c['val_loss'])\n"
            "    return best['epoch']\n"
        ),
        fixed_line="    best = min(checkpoints, key=lambda c: c['val_loss'])",
        buggy_line="    best = min(checkpoints, key=lambda c: c['eval_loss'])",
        explanation="Checkpoint dicts store 'val_loss' rather than 'eval_loss'; fix the key selector in min().",
        trigger_tests=(
            "assert pick_best_checkpoint([pack_checkpoint(1, 0.8), pack_checkpoint(2, 0.4)]) == 2",
            "assert pick_best_checkpoint([pack_checkpoint(3, 0.2), pack_checkpoint(4, 0.5)]) == 3",
            "assert pick_best_checkpoint([pack_checkpoint(5, 1.1)]) == 5",
        ),
        regression_tests="assert pack_checkpoint(1, 0.5) == {'epoch': 1, 'val_loss': 0.5}",
        renames=(
            {"pack_checkpoint": "make_ckpt", "pick_best_checkpoint": "select_best_epoch", "checkpoints": "ckpts"},
            {"pack_checkpoint": "build_run_record", "pick_best_checkpoint": "find_lowest_loss_epoch", "best": "winner"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_07",
        split="test",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "def create_ticket(ticket_id, priority, title):\n"
            "    return {'ticket_id': ticket_id, 'priority': priority, 'title': title}\n"
            "\n"
            "def format_ticket_banner(ticket_id, priority, title):\n"
            "    t = create_ticket(ticket_id, priority, title)\n"
            "    level = t['priority'].upper()\n"
            "    return f\"[{level}] #{t['ticket_id']}: {t['title']}\"\n"
        ),
        fixed_line="    return f\"[{level}] #{t['ticket_id']}: {t['title']}\"",
        buggy_line="    return f\"[{level}] #{t['id']}: {t['title']}\"",
        explanation="create_ticket stores key 'ticket_id' instead of 'id'; replace t['id'] with t['ticket_id'].",
        trigger_tests=(
            "assert format_ticket_banner(101, 'high', 'Crash on login') == '[HIGH] #101: Crash on login'",
            "assert format_ticket_banner(42, 'low', 'Typo fix') == '[LOW] #42: Typo fix'",
            "assert format_ticket_banner(7, 'p0', 'DB timeout') == '[P0] #7: DB timeout'",
        ),
        regression_tests="assert create_ticket(1, 'med', 'Test')['ticket_id'] == 1",
        renames=(
            {"create_ticket": "new_issue", "format_ticket_banner": "render_issue_header", "level": "sev"},
            {"create_ticket": "build_ticket", "format_ticket_banner": "ticket_summary_line", "t": "item"},
        ),
    ),
    FamilySpec(
        family_id="key_wrong_08",
        split="test",
        exception_type="KeyError",
        root_cause="wrong_key_name",
        clean_code=(
            "CURRENCY_MAP = {'USD': '$', 'EUR': 'E', 'JPY': 'Y'}\n"
            "\n"
            "def format_invoice(invoice):\n"
            "    # invoice keys: 'currency_code', 'amount_cents'\n"
            "    sym = CURRENCY_MAP[invoice['currency_code']]\n"
            "    dollars = invoice['amount_cents'] / 100.0\n"
            "    return f'{sym}{dollars:.2f}'\n"
        ),
        fixed_line="    sym = CURRENCY_MAP[invoice['currency_code']]",
        buggy_line="    sym = CURRENCY_MAP[invoice['currency']]",
        explanation="Invoice uses key 'currency_code' rather than 'currency'; fix the key name in the lookup.",
        trigger_tests=(
            "assert format_invoice({'currency_code': 'USD', 'amount_cents': 1599}) == '$15.99'",
            "assert format_invoice({'currency_code': 'EUR', 'amount_cents': 250}) == 'E2.50'",
            "assert format_invoice({'currency_code': 'JPY', 'amount_cents': 10000}) == 'Y100.00'",
        ),
        regression_tests="assert format_invoice({'currency_code': 'USD', 'amount_cents': 0}) == '$0.00'",
        renames=(
            {"format_invoice": "render_bill", "invoice": "bill", "sym": "symbol"},
            {"format_invoice": "display_charge", "invoice": "charge", "dollars": "units"},
        ),
    ),

    # =========================================================================
    # IndexError -> off_by_one_index (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="idx_obo_01",
        split="train",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def pairwise_diffs(values):\n"
            "    diffs = []\n"
            "    for i in range(len(values) - 1):\n"
            "        diffs.append(values[i + 1] - values[i])\n"
            "    return diffs\n"
        ),
        fixed_line="    for i in range(len(values) - 1):",
        buggy_line="    for i in range(len(values)):",
        explanation="Looping to len(values) makes values[i + 1] exceed bounds on the last element; iterate over range(len(values) - 1).",
        trigger_tests=(
            "assert pairwise_diffs([10, 13, 20]) == [3, 7]",
            "assert pairwise_diffs([5, 2]) == [-3]",
            "assert pairwise_diffs([1, 1, 1, 4]) == [0, 0, 3]",
            "assert pairwise_diffs([9]) == []",
        ),
        regression_tests="assert pairwise_diffs([]) == []",
        renames=(
            {"pairwise_diffs": "adjacent_deltas", "values": "series", "diffs": "deltas"},
            {"pairwise_diffs": "step_differences", "values": "nums", "diffs": "out"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_02",
        split="train",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def get_last_k_sum(nums, k):\n"
            "    n = len(nums)\n"
            "    start = max(0, n - k)\n"
            "    total = 0\n"
            "    for idx in range(start, n):\n"
            "        total += nums[idx]\n"
            "    return total\n"
        ),
        fixed_line="    for idx in range(start, n):",
        buggy_line="    for idx in range(start, n + 1):",
        explanation="range(start, n + 1) visits index n which is out of bounds for length n; use range(start, n).",
        trigger_tests=(
            "assert get_last_k_sum([1, 2, 3, 4], 2) == 7",
            "assert get_last_k_sum([5, 10, 15], 3) == 30",
            "assert get_last_k_sum([8], 1) == 8",
            "assert get_last_k_sum([2, 4, 6, 8], 5) == 20",
        ),
        regression_tests="assert get_last_k_sum([], 3) == 0",
        renames=(
            {"get_last_k_sum": "sum_tail_window", "nums": "vals", "total": "acc"},
            {"get_last_k_sum": "trailing_sum", "nums": "arr", "idx": "pos"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_03",
        split="train",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def pick_percentile(sorted_vals, pct):\n"
            "    if not sorted_vals:\n"
            "        return None\n"
            "    idx = int(pct * (len(sorted_vals) - 1))\n"
            "    return sorted_vals[idx]\n"
        ),
        fixed_line="    idx = int(pct * (len(sorted_vals) - 1))",
        buggy_line="    idx = int(pct * len(sorted_vals))",
        explanation="When pct is 1.0, int(pct * len(sorted_vals)) equals len(sorted_vals) and overflows; scale by len(sorted_vals) - 1.",
        trigger_tests=(
            "assert pick_percentile([10, 20, 30, 40], 1.0) == 40",
            "assert pick_percentile([5, 15], 1.0) == 15",
            "assert pick_percentile([99], 1.0) == 99",
            "assert pick_percentile([1, 2, 3, 4, 5], 1.0) == 5",
        ),
        regression_tests=(
            "assert pick_percentile([10, 20, 30, 40], 0.0) == 10\n"
            "assert pick_percentile([], 0.5) is None"
        ),
        renames=(
            {"pick_percentile": "quantile_sample", "sorted_vals": "ordered", "pct": "ratio"},
            {"pick_percentile": "select_quantile", "sorted_vals": "samples", "idx": "pos"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_04",
        split="train",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def is_non_decreasing(seq):\n"
            "    limit = len(seq) - 1\n"
            "    i = 0\n"
            "    while i < limit:\n"
            "        if seq[i] > seq[i + 1]:\n"
            "            return False\n"
            "        i += 1\n"
            "    return True\n"
        ),
        fixed_line="    while i < limit:",
        buggy_line="    while i <= limit:",
        explanation="while i <= limit accesses seq[i + 1] at i == len(seq) - 1; tighten loop guard to while i < limit.",
        trigger_tests=(
            "assert is_non_decreasing([1, 2, 3]) is True",
            "assert is_non_decreasing([5, 5, 8]) is True",
            "assert is_non_decreasing([42]) is True",
            "assert is_non_decreasing([1, 4, 9, 12]) is True",
        ),
        regression_tests="assert is_non_decreasing([3, 1, 2]) is False",
        renames=(
            {"is_non_decreasing": "check_monotonic", "seq": "arr", "limit": "bound"},
            {"is_non_decreasing": "verify_sorted", "seq": "items", "i": "cursor"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_05",
        split="train",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def reverse_copy(items):\n"
            "    out = []\n"
            "    pos = len(items) - 1\n"
            "    while pos >= 0:\n"
            "        out.append(items[pos])\n"
            "        pos -= 1\n"
            "    return out\n"
        ),
        fixed_line="    pos = len(items) - 1",
        buggy_line="    pos = len(items)",
        explanation="Starting reverse iteration at pos = len(items) indexes past the last element; initialize pos = len(items) - 1.",
        trigger_tests=(
            "assert reverse_copy([1, 2, 3]) == [3, 2, 1]",
            "assert reverse_copy(['a', 'b']) == ['b', 'a']",
            "assert reverse_copy([7]) == [7]",
            "assert reverse_copy([10, 20, 30, 40]) == [40, 30, 20, 10]",
        ),
        regression_tests="assert reverse_copy([]) == []",
        renames=(
            {"reverse_copy": "invert_list", "items": "elements", "pos": "idx", "out": "res"},
            {"reverse_copy": "backward_clone", "items": "seq", "out": "reversed_seq"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_06",
        split="val",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def binary_search_exists(arr, target):\n"
            "    lo = 0\n"
            "    hi = len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return True\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return False\n"
        ),
        fixed_line="    hi = len(arr) - 1",
        buggy_line="    hi = len(arr)",
        explanation="Inclusive upper bound hi = len(arr) allows mid to reach len(arr) when target exceeds all elements; set hi = len(arr) - 1.",
        trigger_tests=(
            "assert binary_search_exists([1, 3, 5, 7], 99) is False",
            "assert binary_search_exists([2, 4], 10) is False",
            "assert binary_search_exists([1], 5) is False",
        ),
        regression_tests=(
            "assert binary_search_exists([1, 3, 5, 7], 5) is True\n"
            "assert binary_search_exists([], 1) is False"
        ),
        renames=(
            {"binary_search_exists": "contains_sorted", "arr": "nums", "target": "needle"},
            {"binary_search_exists": "has_value_sorted", "lo": "left", "hi": "right"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_07",
        split="test",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def find_peak_indices(heights):\n"
            "    peaks = []\n"
            "    for i in range(1, len(heights) - 1):\n"
            "        if heights[i] > heights[i - 1] and heights[i] > heights[i + 1]:\n"
            "            peaks.append(i)\n"
            "    return peaks\n"
        ),
        fixed_line="    for i in range(1, len(heights) - 1):",
        buggy_line="    for i in range(1, len(heights)):",
        explanation="Checking heights[i + 1] at i == len(heights) - 1 triggers IndexError; stop loop at len(heights) - 1.",
        trigger_tests=(
            "assert find_peak_indices([1, 5, 2, 6, 8]) == [1]",
            "assert find_peak_indices([1, 2, 3]) == []",
            "assert find_peak_indices([0, 4, 1, 7, 9]) == [1]",
        ),
        regression_tests=(
            "assert find_peak_indices([1, 5, 2, 6, 3]) == [1, 3]\n"
            "assert find_peak_indices([1, 2]) == []"
        ),
        renames=(
            {"find_peak_indices": "detect_local_maxima", "heights": "series", "peaks": "hits"},
            {"find_peak_indices": "locate_peaks", "heights": "points", "peaks": "indices"},
        ),
    ),
    FamilySpec(
        family_id="idx_obo_08",
        split="test",
        exception_type="IndexError",
        root_cause="off_by_one_index",
        clean_code=(
            "def nth_from_one(items, one_based_n):\n"
            "    if one_based_n < 1 or one_based_n > len(items):\n"
            "        return None\n"
            "    return items[one_based_n - 1]\n"
        ),
        fixed_line="    return items[one_based_n - 1]",
        buggy_line="    return items[one_based_n]",
        explanation="Using 1-based rank directly as a 0-based index overflows when one_based_n == len(items); index items[one_based_n - 1].",
        trigger_tests=(
            "assert nth_from_one(['a', 'b', 'c'], 3) == 'c'",
            "assert nth_from_one([10, 20], 2) == 20",
            "assert nth_from_one(['only'], 1) == 'only'",
        ),
        regression_tests=(
            "assert nth_from_one(['a', 'b', 'c'], 1) == 'a'\n"
            "assert nth_from_one(['a', 'b'], 0) is None"
        ),
        renames=(
            {"nth_from_one": "get_ranked_item", "items": "entries", "one_based_n": "rank"},
            {"nth_from_one": "select_ordinal", "items": "records", "one_based_n": "ordinal"},
        ),
    ),

    # =========================================================================
    # IndexError -> empty_sequence_access (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="idx_empty_01",
        split="train",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def first_positive(nums):\n"
            "    positives = [x for x in nums if x > 0]\n"
            "    return positives[0] if positives else None\n"
        ),
        fixed_line="    return positives[0] if positives else None",
        buggy_line="    return positives[0]",
        explanation="Indexing positives[0] raises IndexError when no positive numbers exist; guard with if positives else None.",
        trigger_tests=(
            "assert first_positive([-3, -1, 0]) is None",
            "assert first_positive([]) is None",
            "assert first_positive([-10, -20]) is None",
            "assert first_positive([0, 0]) is None",
        ),
        regression_tests="assert first_positive([-2, 4, 9]) == 4",
        renames=(
            {"first_positive": "find_leading_positive", "nums": "vals", "positives": "pos_vals"},
            {"first_positive": "head_positive", "nums": "samples", "positives": "filtered"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_02",
        split="train",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def pop_latest_job(queue):\n"
            "    pending = list(queue)\n"
            "    return pending.pop() if pending else None\n"
        ),
        fixed_line="    return pending.pop() if pending else None",
        buggy_line="    return pending.pop()",
        explanation="Calling pending.pop() on an empty queue raises IndexError; guard against empty list before popping.",
        trigger_tests=(
            "assert pop_latest_job([]) is None",
            "assert pop_latest_job(()) is None",
            "assert pop_latest_job(list()) is None",
            "assert pop_latest_job([x for x in []]) is None",
        ),
        regression_tests="assert pop_latest_job(['j1', 'j2']) == 'j2'",
        renames=(
            {"pop_latest_job": "take_newest_task", "queue": "tasks", "pending": "buf"},
            {"pop_latest_job": "dequeue_last", "queue": "backlog", "pending": "work"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_03",
        split="train",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def latest_log_entry(lines):\n"
            "    cleaned = [ln.strip() for ln in lines if ln.strip()]\n"
            "    last = cleaned[-1] if cleaned else ''\n"
            "    return last\n"
        ),
        fixed_line="    last = cleaned[-1] if cleaned else ''",
        buggy_line="    last = cleaned[-1]",
        explanation="Indexing cleaned[-1] raises IndexError when all lines are blank or empty; guard with if cleaned else ''.",
        trigger_tests=(
            "assert latest_log_entry([]) == ''",
            "assert latest_log_entry(['   ', '\\t']) == ''",
            "assert latest_log_entry(['', ' ']) == ''",
            "assert latest_log_entry(['\\n']) == ''",
        ),
        regression_tests="assert latest_log_entry([' ok ', ' done ']) == 'done'",
        renames=(
            {"latest_log_entry": "tail_nonblank_line", "lines": "rows", "cleaned": "non_empty"},
            {"latest_log_entry": "last_valid_message", "lines": "entries", "last": "final_msg"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_04",
        split="train",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def get_initials(full_name):\n"
            "    words = full_name.split()\n"
            "    first = words[0][0].upper() if words else ''\n"
            "    return first\n"
        ),
        fixed_line="    first = words[0][0].upper() if words else ''",
        buggy_line="    first = words[0][0].upper()",
        explanation="Blank input yields an empty words list so words[0] raises IndexError; guard with if words else ''.",
        trigger_tests=(
            "assert get_initials('') == ''",
            "assert get_initials('   ') == ''",
            "assert get_initials('\\t\\n') == ''",
            "assert get_initials('     ') == ''",
        ),
        regression_tests="assert get_initials('ada lovelace') == 'A'",
        renames=(
            {"get_initials": "first_name_letter", "full_name": "raw_name", "words": "tokens"},
            {"get_initials": "leading_initial", "full_name": "text", "first": "ch"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_05",
        split="train",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def extract_extension(filename):\n"
            "    parts = [p for p in filename.split('.') if p]\n"
            "    ext = parts[-1].lower() if len(parts) >= 2 else ''\n"
            "    return ext\n"
        ),
        fixed_line="    ext = parts[-1].lower() if len(parts) >= 2 else ''",
        buggy_line="    ext = parts[-1].lower()",
        explanation="When filename has only dots or is empty, parts is empty and parts[-1] raises IndexError; check len(parts) >= 2.",
        trigger_tests=(
            "assert extract_extension('') == ''",
            "assert extract_extension('...') == ''",
            "assert extract_extension('.') == ''",
            "assert extract_extension('..') == ''",
        ),
        regression_tests=(
            "assert extract_extension('report.PDF') == 'pdf'\n"
            "assert extract_extension('README') == ''"
        ),
        renames=(
            {"extract_extension": "parse_file_suffix", "filename": "path_name", "ext": "suffix"},
            {"extract_extension": "get_file_ext", "parts": "segments"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_06",
        split="val",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def top_scorer_name(players):\n"
            "    ranked = sorted(players, key=lambda p: p[1], reverse=True)\n"
            "    return ranked[0][0] if ranked else 'none'\n"
        ),
        fixed_line="    return ranked[0][0] if ranked else 'none'",
        buggy_line="    return ranked[0][0]",
        explanation="Accessing ranked[0][0] raises IndexError when players is empty; return 'none' if ranked is empty.",
        trigger_tests=(
            "assert top_scorer_name([]) == 'none'",
            "assert top_scorer_name(()) == 'none'",
            "assert top_scorer_name(list()) == 'none'",
        ),
        regression_tests="assert top_scorer_name([('ann', 10), ('bob', 25)]) == 'bob'",
        renames=(
            {"top_scorer_name": "leader_name", "players": "entries", "ranked": "ordered"},
            {"top_scorer_name": "highest_rank_user", "players": "scores"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_07",
        split="test",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def median_middle_element(values):\n"
            "    ordered = sorted(values)\n"
            "    mid = len(ordered) // 2\n"
            "    return ordered[mid] if ordered else 0\n"
        ),
        fixed_line="    return ordered[mid] if ordered else 0",
        buggy_line="    return ordered[mid]",
        explanation="When values is empty, mid is 0 and ordered[0] raises IndexError; guard with if ordered else 0.",
        trigger_tests=(
            "assert median_middle_element([]) == 0",
            "assert median_middle_element(()) == 0",
            "assert median_middle_element(list()) == 0",
        ),
        regression_tests="assert median_middle_element([9, 1, 5]) == 5",
        renames=(
            {"median_middle_element": "center_value", "values": "nums", "ordered": "sorted_nums"},
            {"median_middle_element": "pick_midpoint", "values": "data", "mid": "center_idx"},
        ),
    ),
    FamilySpec(
        family_id="idx_empty_08",
        split="test",
        exception_type="IndexError",
        root_cause="empty_sequence_access",
        clean_code=(
            "def first_csv_column(row_text):\n"
            "    cells = [c.strip() for c in row_text.split(',') if c.strip()]\n"
            "    return cells[0] if cells else None\n"
        ),
        fixed_line="    return cells[0] if cells else None",
        buggy_line="    return cells[0]",
        explanation="When row_text has no non-empty cells, cells is empty and cells[0] raises IndexError; guard with if cells else None.",
        trigger_tests=(
            "assert first_csv_column('') is None",
            "assert first_csv_column(',,,') is None",
            "assert first_csv_column(' , , ') is None",
        ),
        regression_tests="assert first_csv_column(' alpha , beta ') == 'alpha'",
        renames=(
            {"first_csv_column": "head_csv_field", "row_text": "line", "cells": "fields"},
            {"first_csv_column": "leading_csv_cell", "row_text": "raw_row", "cells": "cols"},
        ),
    ),
]
