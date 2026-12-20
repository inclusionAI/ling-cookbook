#!/usr/bin/env python3
"""48 distinct Python program families for TypeError (16), ValueError (16), and AttributeError (16)."""

from __future__ import annotations

from scripts.family_schema import FamilySpec

TYPE_VAL_ATTR_FAMILIES: list[FamilySpec] = [
    # =========================================================================
    # TypeError -> none_type_operation (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="type_none_01",
        split="train",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def total_order_price(base_price, extra_fee):\n"
            "    fee = extra_fee if extra_fee is not None else 0.0\n"
            "    return round(base_price + fee, 2)\n"
        ),
        fixed_line="    fee = extra_fee if extra_fee is not None else 0.0",
        buggy_line="    fee = extra_fee",
        explanation="Adding None extra_fee to base_price raises TypeError; coerce None to 0.0 before addition.",
        trigger_tests=(
            "assert total_order_price(19.99, None) == 19.99",
            "assert total_order_price(100.0, None) == 100.0",
            "assert total_order_price(0.5, None) == 0.5",
            "assert total_order_price(42.25, None) == 42.25",
        ),
        regression_tests="assert total_order_price(10.0, 2.5) == 12.5",
        renames=(
            {"total_order_price": "sum_bill_amount", "base_price": "subtotal", "extra_fee": "surcharge"},
            {"total_order_price": "calc_gross_cost", "base_price": "net_cost", "fee": "addon"},
        ),
    ),
    FamilySpec(
        family_id="type_none_02",
        split="train",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def count_active_tags(payload):\n"
            "    tags = payload.get('tags') or []\n"
            "    return len(tags)\n"
        ),
        fixed_line="    tags = payload.get('tags') or []",
        buggy_line="    tags = payload.get('tags', [])",
        explanation="When 'tags' is explicitly None, dict.get returns None and len(None) raises TypeError; use `or []`.",
        trigger_tests=(
            "assert count_active_tags({'tags': None}) == 0",
            "assert count_active_tags({'id': 1, 'tags': None}) == 0",
            "assert count_active_tags({'name': 'a', 'tags': None}) == 0",
            "assert count_active_tags({'tags': None, 'ok': True}) == 0",
        ),
        regression_tests=(
            "assert count_active_tags({'tags': ['x', 'y']}) == 2\n"
            "assert count_active_tags({}) == 0"
        ),
        renames=(
            {"count_active_tags": "num_item_tags", "payload": "record", "tags": "labels"},
            {"count_active_tags": "tag_cardinality", "payload": "doc"},
        ),
    ),
    FamilySpec(
        family_id="type_none_03",
        split="train",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def collect_unique_ids(batches):\n"
            "    seen = set()\n"
            "    for batch in batches:\n"
            "        for uid in (batch or []):\n"
            "            seen.add(uid)\n"
            "    return sorted(seen)\n"
        ),
        fixed_line="        for uid in (batch or []):",
        buggy_line="        for uid in batch:",
        explanation="Iterating over a None batch raises TypeError; replace None with an empty list via `batch or []`.",
        trigger_tests=(
            "assert collect_unique_ids([[2, 1], None, [2, 3]]) == [1, 2, 3]",
            "assert collect_unique_ids([None]) == []",
            "assert collect_unique_ids([None, [5], None]) == [5]",
            "assert collect_unique_ids([[9], None]) == [9]",
        ),
        regression_tests="assert collect_unique_ids([[3, 1], [2, 1]]) == [1, 2, 3]",
        renames=(
            {"collect_unique_ids": "flatten_distinct_ids", "batches": "chunks", "batch": "chunk"},
            {"collect_unique_ids": "dedup_nested_ids", "seen": "uniq", "uid": "item_id"},
        ),
    ),
    FamilySpec(
        family_id="type_none_04",
        split="train",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def apply_optional_discount(amount, pct):\n"
            "    rate = 0.0 if pct is None else pct\n"
            "    saved = amount * rate\n"
            "    return round(amount - saved, 2)\n"
        ),
        fixed_line="    rate = 0.0 if pct is None else pct",
        buggy_line="    rate = pct",
        explanation="Multiplying amount by None pct raises TypeError; default None pct to 0.0 before multiplying.",
        trigger_tests=(
            "assert apply_optional_discount(80.0, None) == 80.0",
            "assert apply_optional_discount(250.0, None) == 250.0",
            "assert apply_optional_discount(12.5, None) == 12.5",
            "assert apply_optional_discount(99.9, None) == 99.9",
        ),
        regression_tests="assert apply_optional_discount(100.0, 0.2) == 80.0",
        renames=(
            {"apply_optional_discount": "discount_price", "amount": "price", "pct": "ratio"},
            {"apply_optional_discount": "net_after_promo", "saved": "deduction"},
        ),
    ),
    FamilySpec(
        family_id="type_none_05",
        split="train",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def first_two_chars(maybe_text):\n"
            "    safe = maybe_text if maybe_text is not None else ''\n"
            "    return safe[:2]\n"
        ),
        fixed_line="    safe = maybe_text if maybe_text is not None else ''",
        buggy_line="    safe = maybe_text",
        explanation="Slicing None raises TypeError; normalize None to an empty string before slicing.",
        trigger_tests=(
            "assert first_two_chars(None) == ''",
            "assert first_two_chars(None) == '' and first_two_chars('abc') == 'ab'",
            "assert first_two_chars(None) == '' and first_two_chars('z') == 'z'",
            "assert first_two_chars(None) == '' and first_two_chars('') == ''",
        ),
        regression_tests="assert first_two_chars('python') == 'py'",
        renames=(
            {"first_two_chars": "prefix_pair", "maybe_text": "raw_str", "safe": "text"},
            {"first_two_chars": "leading_bigram", "maybe_text": "val"},
        ),
    ),
    FamilySpec(
        family_id="type_none_06",
        split="val",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def exceeds_limit(usage, limit):\n"
            "    if limit is None:\n"
            "        return False\n"
            "    return usage > limit\n"
        ),
        fixed_line="    if limit is None:",
        buggy_line="    if limit == -1:",
        explanation="Comparing usage > None raises TypeError when limit is None (unlimited); guard with `if limit is None:`.",
        trigger_tests=(
            "assert exceeds_limit(50, None) is False",
            "assert exceeds_limit(0, None) is False",
            "assert exceeds_limit(999, None) is False",
        ),
        regression_tests=(
            "assert exceeds_limit(12, 10) is True\n"
            "assert exceeds_limit(8, 10) is False"
        ),
        renames=(
            {"exceeds_limit": "is_over_quota", "usage": "used", "limit": "quota"},
            {"exceeds_limit": "above_cap", "usage": "current", "limit": "cap"},
        ),
    ),
    FamilySpec(
        family_id="type_none_07",
        split="test",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def sum_optional_scores(scores):\n"
            "    total = 0\n"
            "    for val in scores:\n"
            "        total += val if val is not None else 0\n"
            "    return total\n"
        ),
        fixed_line="        total += val if val is not None else 0",
        buggy_line="        total += val",
        explanation="Adding None into an integer accumulator raises TypeError; substitute 0 when val is None.",
        trigger_tests=(
            "assert sum_optional_scores([10, None, 5]) == 15",
            "assert sum_optional_scores([None, None]) == 0",
            "assert sum_optional_scores([3, 4, None]) == 7",
        ),
        regression_tests="assert sum_optional_scores([1, 2, 3]) == 6",
        renames=(
            {"sum_optional_scores": "aggregate_nullable_pts", "scores": "points", "total": "acc"},
            {"sum_optional_scores": "total_valid_readings", "scores": "readings", "val": "item"},
        ),
    ),
    FamilySpec(
        family_id="type_none_08",
        split="test",
        exception_type="TypeError",
        root_cause="none_type_operation",
        clean_code=(
            "def has_nested_key(cfg, section, key):\n"
            "    sec = cfg.get(section) or {}\n"
            "    return key in sec\n"
        ),
        fixed_line="    sec = cfg.get(section) or {}",
        buggy_line="    sec = cfg.get(section)",
        explanation="Membership test `key in sec` raises TypeError when sec is None; coalesce missing section via `or {}`.",
        trigger_tests=(
            "assert has_nested_key({'db': None}, 'db', 'ssl') is False",
            "assert has_nested_key({}, 'cache', 'enabled') is False",
            "assert has_nested_key({'auth': None}, 'auth', 'mfa') is False",
        ),
        regression_tests="assert has_nested_key({'db': {'ssl': True}}, 'db', 'ssl') is True",
        renames=(
            {"has_nested_key": "section_contains_key", "cfg": "settings", "sec": "group"},
            {"has_nested_key": "check_nested_option", "section": "block", "key": "opt"},
        ),
    ),

    # =========================================================================
    # TypeError -> incompatible_operand_types (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="type_incompat_01",
        split="train",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def build_cache_key(prefix, user_id):\n"
            "    head = prefix.strip()\n"
            "    return head + ':' + str(user_id)\n"
        ),
        fixed_line="    return head + ':' + str(user_id)",
        buggy_line="    return head + ':' + user_id",
        explanation="Concatenating str with int user_id raises TypeError; convert user_id with str(user_id).",
        trigger_tests=(
            "assert build_cache_key('usr', 42) == 'usr:42'",
            "assert build_cache_key('sess ', 1001) == 'sess:1001'",
            "assert build_cache_key('acct', 0) == 'acct:0'",
            "assert build_cache_key('org', 77) == 'org:77'",
        ),
        regression_tests="assert build_cache_key('k', 'abc') == 'k:abc'",
        renames=(
            {"build_cache_key": "make_redis_key", "prefix": "ns", "user_id": "uid"},
            {"build_cache_key": "format_entry_key", "head": "clean_prefix"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_02",
        split="train",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def join_version_parts(parts):\n"
            "    tokens = [str(p) for p in parts]\n"
            "    return '.'.join(tokens)\n"
        ),
        fixed_line="    tokens = [str(p) for p in parts]",
        buggy_line="    tokens = list(parts)",
        explanation="str.join() requires string elements and fails on integers; stringify each item with [str(p) for p in parts].",
        trigger_tests=(
            "assert join_version_parts([1, 2, 3]) == '1.2.3'",
            "assert join_version_parts((3, 12, 0)) == '3.12.0'",
            "assert join_version_parts([0, 1]) == '0.1'",
            "assert join_version_parts([2, 0, 4, 1]) == '2.0.4.1'",
        ),
        regression_tests="assert join_version_parts(['1', '0']) == '1.0'",
        renames=(
            {"join_version_parts": "format_semver", "parts": "segments", "tokens": "strs"},
            {"join_version_parts": "render_version", "parts": "nums"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_03",
        split="train",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def sum_string_amounts(raw_values):\n"
            "    total = 0.0\n"
            "    for v in raw_values:\n"
            "        total += float(v)\n"
            "    return round(total, 2)\n"
        ),
        fixed_line="        total += float(v)",
        buggy_line="        total += v",
        explanation="Adding string entries directly to a float accumulator raises TypeError; cast with float(v).",
        trigger_tests=(
            "assert sum_string_amounts(['1.5', '2.25']) == 3.75",
            "assert sum_string_amounts(['10', '20.5']) == 30.5",
            "assert sum_string_amounts(['0.1', '0.2']) == 0.3",
            "assert sum_string_amounts(['42']) == 42.0",
        ),
        regression_tests="assert sum_string_amounts([]) == 0.0",
        renames=(
            {"sum_string_amounts": "accumulate_prices", "raw_values": "items", "total": "acc"},
            {"sum_string_amounts": "parse_and_sum", "raw_values": "entries"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_04",
        split="train",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def filter_above_threshold(readings, threshold):\n"
            "    cutoff = float(threshold)\n"
            "    return [x for x in readings if x > cutoff]\n"
        ),
        fixed_line="    cutoff = float(threshold)",
        buggy_line="    cutoff = str(threshold)",
        explanation="Comparing numeric readings against a string cutoff raises TypeError; convert threshold via float(threshold).",
        trigger_tests=(
            "assert filter_above_threshold([1.0, 5.5, 9.2], '5.0') == [5.5, 9.2]",
            "assert filter_above_threshold([10, 20, 30], 15) == [20, 30]",
            "assert filter_above_threshold([0.1, 0.8], '0.5') == [0.8]",
            "assert filter_above_threshold([3, 7], '4') == [7]",
        ),
        regression_tests="assert filter_above_threshold([], 10) == []",
        renames=(
            {"filter_above_threshold": "keep_over_cutoff", "readings": "vals", "threshold": "limit"},
            {"filter_above_threshold": "select_high_values", "readings": "samples", "cutoff": "bound"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_05",
        split="train",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def repeat_banner(label, times):\n"
            "    count = int(times)\n"
            "    return (label + ' ') * count\n"
        ),
        fixed_line="    count = int(times)",
        buggy_line="    count = str(times)",
        explanation="Multiplying a string by another string raises TypeError; convert repeat count with int(times).",
        trigger_tests=(
            "assert repeat_banner('GO', '3') == 'GO GO GO '",
            "assert repeat_banner('HI', 2) == 'HI HI '",
            "assert repeat_banner('OK', '1') == 'OK '",
            "assert repeat_banner('RUN', '4') == 'RUN RUN RUN RUN '",
        ),
        regression_tests="assert repeat_banner('X', 0) == ''",
        renames=(
            {"repeat_banner": "echo_tag", "label": "word", "times": "reps", "count": "n"},
            {"repeat_banner": "tile_token", "label": "tok", "times": "num"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_06",
        split="val",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def format_progress(done, total):\n"
            "    pct = int(done * 100 / total)\n"
            "    return 'Progress: ' + str(pct) + '%'\n"
        ),
        fixed_line="    return 'Progress: ' + str(pct) + '%'",
        buggy_line="    return 'Progress: ' + pct + '%'",
        explanation="Concatenating integer pct with strings raises TypeError; wrap pct in str(pct).",
        trigger_tests=(
            "assert format_progress(3, 4) == 'Progress: 75%'",
            "assert format_progress(1, 2) == 'Progress: 50%'",
            "assert format_progress(5, 5) == 'Progress: 100%'",
        ),
        regression_tests="assert format_progress(0, 10) == 'Progress: 0%'",
        renames=(
            {"format_progress": "render_completion", "done": "completed", "pct": "percent"},
            {"format_progress": "progress_label", "done": "finished", "total": "all_tasks"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_07",
        split="test",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def merge_tag_sets(primary, extra_tag):\n"
            "    combined = list(primary)\n"
            "    combined.append(extra_tag)\n"
            "    return sorted(set(combined))\n"
        ),
        fixed_line="    combined.append(extra_tag)",
        buggy_line="    combined = combined + extra_tag",
        explanation="Adding a scalar string to a list with `+` raises TypeError; append the element via combined.append(extra_tag).",
        trigger_tests=(
            "assert merge_tag_sets(['b', 'a'], 'c') == ['a', 'b', 'c']",
            "assert merge_tag_sets(['x'], 'a') == ['a', 'x']",
            "assert merge_tag_sets([], 'init') == ['init']",
        ),
        regression_tests="assert merge_tag_sets(['a', 'a'], 'a') == ['a']",
        renames=(
            {"merge_tag_sets": "add_single_label", "primary": "base_tags", "extra_tag": "new_tag"},
            {"merge_tag_sets": "include_tag", "combined": "merged"},
        ),
    ),
    FamilySpec(
        family_id="type_incompat_08",
        split="test",
        exception_type="TypeError",
        root_cause="incompatible_operand_types",
        clean_code=(
            "def sort_records_by_age(records):\n"
            "    return sorted(records, key=lambda r: int(r['age']))\n"
        ),
        fixed_line="    return sorted(records, key=lambda r: int(r['age']))",
        buggy_line="    return sorted(records, key=lambda r: r['age'])",
        explanation="Sorting mixed int and str ages directly raises TypeError in Python 3; normalize keys with int(r['age']).",
        trigger_tests=(
            "assert [r['name'] for r in sort_records_by_age([{'name': 'b', 'age': '30'}, {'name': 'a', 'age': 20}])] == ['a', 'b']",
            "assert [r['name'] for r in sort_records_by_age([{'name': 'x', 'age': 15}, {'name': 'y', 'age': '9'}])] == ['y', 'x']",
            "assert [r['name'] for r in sort_records_by_age([{'name': 'm', 'age': '42'}, {'name': 'n', 'age': 18}])] == ['n', 'm']",
        ),
        regression_tests="assert sort_records_by_age([]) == []",
        renames=(
            {"sort_records_by_age": "order_users_by_age", "records": "users"},
            {"sort_records_by_age": "rank_by_age", "records": "profiles"},
        ),
    ),

    # =========================================================================
    # ValueError -> invalid_type_conversion (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="val_conv_01",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_comma_int(text):\n"
            "    cleaned = text.strip().replace(',', '')\n"
            "    return int(cleaned)\n"
        ),
        fixed_line="    cleaned = text.strip().replace(',', '')",
        buggy_line="    cleaned = text.strip()",
        explanation="int() rejects thousands commas in formatted integers; strip commas before calling int().",
        trigger_tests=(
            "assert parse_comma_int('1,250') == 1250",
            "assert parse_comma_int(' 10,000 ') == 10000",
            "assert parse_comma_int('1,234,567') == 1234567",
            "assert parse_comma_int('99,001') == 99001",
        ),
        regression_tests="assert parse_comma_int('42') == 42",
        renames=(
            {"parse_comma_int": "decode_formatted_int", "text": "raw", "cleaned": "digits"},
            {"parse_comma_int": "to_plain_int", "text": "s"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_02",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_price_cents(price_str):\n"
            "    num_str = price_str.strip().lstrip('$')\n"
            "    return int(round(float(num_str) * 100))\n"
        ),
        fixed_line="    num_str = price_str.strip().lstrip('$')",
        buggy_line="    num_str = price_str.strip()",
        explanation="float() raises ValueError on a leading '$' currency symbol; strip '$' via lstrip('$') first.",
        trigger_tests=(
            "assert parse_price_cents('$12.50') == 1250",
            "assert parse_price_cents(' $0.99 ') == 99",
            "assert parse_price_cents('$100.00') == 10000",
            "assert parse_price_cents('$4.25') == 425",
        ),
        regression_tests="assert parse_price_cents('3.50') == 350",
        renames=(
            {"parse_price_cents": "dollars_to_cents", "price_str": "raw_price", "num_str": "clean"},
            {"parse_price_cents": "convert_usd_cents", "price_str": "label"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_03",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_int_from_decimal(raw):\n"
            "    val = int(float(raw.strip()))\n"
            "    return val\n"
        ),
        fixed_line="    val = int(float(raw.strip()))",
        buggy_line="    val = int(raw.strip())",
        explanation="Calling int() directly on a decimal string like '42.0' raises ValueError; parse via int(float(...)).",
        trigger_tests=(
            "assert parse_int_from_decimal('42.0') == 42",
            "assert parse_int_from_decimal(' 7.9 ') == 7",
            "assert parse_int_from_decimal('100.5') == 100",
            "assert parse_int_from_decimal('0.0') == 0",
        ),
        regression_tests="assert parse_int_from_decimal('15') == 15",
        renames=(
            {"parse_int_from_decimal": "truncate_numeric_str", "raw": "text", "val": "res"},
            {"parse_int_from_decimal": "coerce_whole_int", "raw": "token"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_04",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def sum_valid_ints(tokens):\n"
            "    total = 0\n"
            "    for tok in tokens:\n"
            "        if tok.strip().isdigit():\n"
            "            total += int(tok.strip())\n"
            "    return total\n"
        ),
        fixed_line="        if tok.strip().isdigit():",
        buggy_line="        if tok.strip():",
        explanation="Non-numeric tokens pass truthiness checks and raise ValueError in int(); verify tok.strip().isdigit().",
        trigger_tests=(
            "assert sum_valid_ints(['10', 'N/A', '5']) == 15",
            "assert sum_valid_ints(['err', '3', 'bad']) == 3",
            "assert sum_valid_ints(['--', '7', '8']) == 15",
            "assert sum_valid_ints(['abc']) == 0",
        ),
        regression_tests="assert sum_valid_ints(['1', '2', '3']) == 6",
        renames=(
            {"sum_valid_ints": "add_digit_tokens", "tokens": "cells", "tok": "cell"},
            {"sum_valid_ints": "accumulate_integers", "total": "acc"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_05",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_port(env_val, default_port):\n"
            "    cleaned = env_val.strip()\n"
            "    return int(cleaned) if cleaned.isdigit() else default_port\n"
        ),
        fixed_line="    return int(cleaned) if cleaned.isdigit() else default_port",
        buggy_line="    return int(cleaned)",
        explanation="Calling int() on an empty or non-digit env string raises ValueError; validate with cleaned.isdigit().",
        trigger_tests=(
            "assert parse_port('', 8080) == 8080",
            "assert parse_port('   ', 3000) == 3000",
            "assert parse_port('auto', 5000) == 5000",
            "assert parse_port('unset', 9000) == 9000",
        ),
        regression_tests="assert parse_port(' 8443 ', 8080) == 8443",
        renames=(
            {"parse_port": "read_port_number", "env_val": "raw_port", "default_port": "fallback"},
            {"parse_port": "resolve_tcp_port", "cleaned": "txt"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_06",
        split="val",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_hex_color_channel(hex_str):\n"
            "    body = hex_str.strip().lstrip('#')\n"
            "    return int(body[:2], 16)\n"
        ),
        fixed_line="    return int(body[:2], 16)",
        buggy_line="    return int(body[:2])",
        explanation="Base-10 int() fails on hexadecimal letters A-F; specify radix 16 via int(body[:2], 16).",
        trigger_tests=(
            "assert parse_hex_color_channel('#FF00AA') == 255",
            "assert parse_hex_color_channel('#0A1234') == 10",
            "assert parse_hex_color_channel('C81020') == 200",
        ),
        regression_tests="assert parse_hex_color_channel('#100000') == 16",
        renames=(
            {"parse_hex_color_channel": "extract_red_byte", "hex_str": "color_code", "body": "hex_body"},
            {"parse_hex_color_channel": "red_channel_int", "hex_str": "rgb_hex"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_07",
        split="test",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_percentage(label):\n"
            "    num = label.strip().rstrip('%')\n"
            "    return round(float(num) / 100.0, 4)\n"
        ),
        fixed_line="    num = label.strip().rstrip('%')",
        buggy_line="    num = label.strip()",
        explanation="float() raises ValueError when a trailing '%' remains; remove it with rstrip('%') before conversion.",
        trigger_tests=(
            "assert parse_percentage('25%') == 0.25",
            "assert parse_percentage(' 12.5% ') == 0.125",
            "assert parse_percentage('100%') == 1.0",
        ),
        regression_tests="assert parse_percentage('50') == 0.5",
        renames=(
            {"parse_percentage": "pct_to_ratio", "label": "raw_pct", "num": "stripped"},
            {"parse_percentage": "decode_percent", "label": "text"},
        ),
    ),
    FamilySpec(
        family_id="val_conv_08",
        split="test",
        exception_type="ValueError",
        root_cause="invalid_type_conversion",
        clean_code=(
            "def parse_kilobytes(size_text):\n"
            "    clean = size_text.strip().upper().removesuffix('KB').strip()\n"
            "    return int(clean) * 1024\n"
        ),
        fixed_line="    clean = size_text.strip().upper().removesuffix('KB').strip()",
        buggy_line="    clean = size_text.strip().upper()",
        explanation="int() fails when the unit suffix 'KB' is not removed; strip the suffix via removesuffix('KB').",
        trigger_tests=(
            "assert parse_kilobytes('4KB') == 4096",
            "assert parse_kilobytes(' 16 kb ') == 16384",
            "assert parse_kilobytes('1KB') == 1024",
        ),
        regression_tests="assert parse_kilobytes('2') == 2048",
        renames=(
            {"parse_kilobytes": "kb_string_to_bytes", "size_text": "raw_size", "clean": "digits"},
            {"parse_kilobytes": "decode_kb_bytes", "size_text": "spec"},
        ),
    ),

    # =========================================================================
    # ValueError -> invalid_unpack_or_domain (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="val_domain_01",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "def parse_header_pair(line):\n"
            "    key, value = line.split(':', 1)\n"
            "    return key.strip(), value.strip()\n"
        ),
        fixed_line="    key, value = line.split(':', 1)",
        buggy_line="    key, value = line.split(':')",
        explanation="Splitting without maxsplit=1 produces >2 parts when value contains ':' and breaks 2-tuple unpacking.",
        trigger_tests=(
            "assert parse_header_pair('Origin: https://example.com:8443') == ('Origin', 'https://example.com:8443')",
            "assert parse_header_pair('Time: 12:30:00') == ('Time', '12:30:00')",
            "assert parse_header_pair('Host: api:8080') == ('Host', 'api:8080')",
            "assert parse_header_pair('Addr: ::1') == ('Addr', '::1')",
        ),
        regression_tests="assert parse_header_pair('Accept: json') == ('Accept', 'json')",
        renames=(
            {"parse_header_pair": "split_kv_header", "line": "raw_line", "key": "name"},
            {"parse_header_pair": "extract_colon_pair", "value": "val"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_02",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "import math\n"
            "\n"
            "def safe_std_dev(variance):\n"
            "    clamped = max(0.0, variance)\n"
            "    return round(math.sqrt(clamped), 4)\n"
        ),
        fixed_line="    clamped = max(0.0, variance)",
        buggy_line="    clamped = variance",
        explanation="math.sqrt raises ValueError on small negative floating-point variance; clamp with max(0.0, variance).",
        trigger_tests=(
            "assert safe_std_dev(-1e-12) == 0.0",
            "assert safe_std_dev(-0.5) == 0.0",
            "assert safe_std_dev(-4.0) == 0.0",
            "assert safe_std_dev(-0.001) == 0.0",
        ),
        regression_tests="assert safe_std_dev(9.0) == 3.0",
        renames=(
            {"safe_std_dev": "clamped_sqrt", "variance": "var_val", "clamped": "non_neg"},
            {"safe_std_dev": "nonneg_stddev", "variance": "v"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_03",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "def find_item_position(items, target):\n"
            "    pos = items.index(target) if target in items else -1\n"
            "    return pos\n"
        ),
        fixed_line="    pos = items.index(target) if target in items else -1",
        buggy_line="    pos = items.index(target)",
        explanation="list.index(target) raises ValueError when target is absent; check `target in items` and return -1 otherwise.",
        trigger_tests=(
            "assert find_item_position(['a', 'b'], 'z') == -1",
            "assert find_item_position([1, 2, 3], 9) == -1",
            "assert find_item_position([], 'x') == -1",
            "assert find_item_position(['k1'], 'k2') == -1",
        ),
        regression_tests="assert find_item_position(['a', 'b', 'c'], 'b') == 1",
        renames=(
            {"find_item_position": "locate_entry", "items": "entries", "target": "needle"},
            {"find_item_position": "index_or_minus_one", "pos": "idx"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_04",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "def highest_temperature(readings):\n"
            "    cleaned = [r for r in readings if r is not None]\n"
            "    return max(cleaned, default=0.0)\n"
        ),
        fixed_line="    return max(cleaned, default=0.0)",
        buggy_line="    return max(cleaned)",
        explanation="Calling max() on an empty iterable raises ValueError; pass default=0.0 to max().",
        trigger_tests=(
            "assert highest_temperature([]) == 0.0",
            "assert highest_temperature([None, None]) == 0.0",
            "assert highest_temperature([None]) == 0.0",
            "assert highest_temperature(()) == 0.0",
        ),
        regression_tests="assert highest_temperature([18.5, None, 24.0]) == 24.0",
        renames=(
            {"highest_temperature": "peak_temp", "readings": "samples", "cleaned": "valid"},
            {"highest_temperature": "max_valid_temp", "readings": "temps"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_05",
        split="train",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "def parse_env_assignment(line):\n"
            "    key, _, val = line.partition('=')\n"
            "    return key.strip(), val.strip()\n"
        ),
        fixed_line="    key, _, val = line.partition('=')",
        buggy_line="    key, val = line.split('=')",
        explanation="line.split('=') raises ValueError when '=' is absent or repeated; use line.partition('=') for safe unpacking.",
        trigger_tests=(
            "assert parse_env_assignment('TOKEN=a=b=c') == ('TOKEN', 'a=b=c')",
            "assert parse_env_assignment('DEBUG') == ('DEBUG', '')",
            "assert parse_env_assignment('DSN=k=1=2') == ('DSN', 'k=1=2')",
            "assert parse_env_assignment('EMPTY_FLAG') == ('EMPTY_FLAG', '')",
        ),
        regression_tests="assert parse_env_assignment('PORT=8080') == ('PORT', '8080')",
        renames=(
            {"parse_env_assignment": "decode_env_line", "line": "entry", "key": "var"},
            {"parse_env_assignment": "split_setting", "val": "value"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_06",
        split="val",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "def remove_item_if_present(bag, elem):\n"
            "    copy_bag = list(bag)\n"
            "    if elem in copy_bag:\n"
            "        copy_bag.remove(elem)\n"
            "    return copy_bag\n"
        ),
        fixed_line="    if elem in copy_bag:",
        buggy_line="    if copy_bag:",
        explanation="list.remove(elem) raises ValueError when elem is not in the non-empty list; guard with `if elem in copy_bag:`.",
        trigger_tests=(
            "assert remove_item_if_present([1, 2, 3], 9) == [1, 2, 3]",
            "assert remove_item_if_present(['a', 'b'], 'c') == ['a', 'b']",
            "assert remove_item_if_present([10], 20) == [10]",
        ),
        regression_tests=(
            "assert remove_item_if_present([1, 2, 3], 2) == [1, 3]\n"
            "assert remove_item_if_present([], 1) == []"
        ),
        renames=(
            {"remove_item_if_present": "discard_from_list", "bag": "items", "copy_bag": "out"},
            {"remove_item_if_present": "drop_first_match", "elem": "target"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_07",
        split="test",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "def lowest_latency_ms(samples):\n"
            "    valid = [s for s in samples if s > 0]\n"
            "    return min(valid, default=-1)\n"
        ),
        fixed_line="    return min(valid, default=-1)",
        buggy_line="    return min(valid)",
        explanation="Calling min() on an empty filtered list raises ValueError; pass default=-1 to min().",
        trigger_tests=(
            "assert lowest_latency_ms([]) == -1",
            "assert lowest_latency_ms([0, -5]) == -1",
            "assert lowest_latency_ms([-1]) == -1",
        ),
        regression_tests="assert lowest_latency_ms([0, 45, 12, 30]) == 12",
        renames=(
            {"lowest_latency_ms": "min_positive_rtt", "samples": "rtts", "valid": "pos"},
            {"lowest_latency_ms": "fastest_ping", "samples": "timings"},
        ),
    ),
    FamilySpec(
        family_id="val_domain_08",
        split="test",
        exception_type="ValueError",
        root_cause="invalid_unpack_or_domain",
        clean_code=(
            "import math\n"
            "\n"
            "def safe_log10(value):\n"
            "    if value <= 0:\n"
            "        return 0.0\n"
            "    return round(math.log10(value), 4)\n"
        ),
        fixed_line="    if value <= 0:",
        buggy_line="    if value < 0:",
        explanation="math.log10(0) is outside the positive domain and raises ValueError; guard with `if value <= 0:`.",
        trigger_tests=(
            "assert safe_log10(0) == 0.0",
            "assert safe_log10(0.0) == 0.0",
            "assert safe_log10(0) == 0.0 and safe_log10(-3) == 0.0",
        ),
        regression_tests="assert safe_log10(100) == 2.0",
        renames=(
            {"safe_log10": "clamped_log10", "value": "num"},
            {"safe_log10": "log_magnitude", "value": "x"},
        ),
    ),

    # =========================================================================
    # AttributeError -> none_attribute_access (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="attr_none_01",
        split="train",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "def normalize_nickname(profile):\n"
            "    nick = profile.get('nickname') or ''\n"
            "    return nick.strip().lower()\n"
        ),
        fixed_line="    nick = profile.get('nickname') or ''",
        buggy_line="    nick = profile.get('nickname')",
        explanation="profile.get('nickname') returns None when absent, causing .strip() to raise AttributeError; coerce with `or ''`.",
        trigger_tests=(
            "assert normalize_nickname({}) == ''",
            "assert normalize_nickname({'nickname': None}) == ''",
            "assert normalize_nickname({'id': 3}) == ''",
            "assert normalize_nickname({'name': 'Ada', 'nickname': None}) == ''",
        ),
        regression_tests="assert normalize_nickname({'nickname': '  Ace '}) == 'ace'",
        renames=(
            {"normalize_nickname": "clean_alias", "profile": "user", "nick": "alias"},
            {"normalize_nickname": "sanitize_handle", "profile": "acct", "nick": "handle"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_02",
        split="train",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "import re\n"
            "\n"
            "def extract_ticket_num(text):\n"
            "    m = re.search(r'#(\\d+)', text)\n"
            "    return m.group(1) if m else ''\n"
        ),
        fixed_line="    return m.group(1) if m else ''",
        buggy_line="    return m.group(1)",
        explanation="re.search returns None when no ticket number matches, so m.group(1) raises AttributeError; check `if m else ''`.",
        trigger_tests=(
            "assert extract_ticket_num('no ticket here') == ''",
            "assert extract_ticket_num('fix typo') == ''",
            "assert extract_ticket_num('') == ''",
            "assert extract_ticket_num('ref #abc') == ''",
        ),
        regression_tests="assert extract_ticket_num('Closes #402 today') == '402'",
        renames=(
            {"extract_ticket_num": "parse_issue_digits", "text": "commit_msg", "m": "match"},
            {"extract_ticket_num": "find_pr_number", "text": "msg"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_03",
        split="train",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "def split_env_hosts(env_map):\n"
            "    raw = env_map.get('ALLOWED_HOSTS') or ''\n"
            "    return [h.strip() for h in raw.split(',') if h.strip()]\n"
        ),
        fixed_line="    raw = env_map.get('ALLOWED_HOSTS') or ''",
        buggy_line="    raw = env_map.get('ALLOWED_HOSTS')",
        explanation="Calling raw.split(',') raises AttributeError when ALLOWED_HOSTS is missing or None; default to '' via `or ''`.",
        trigger_tests=(
            "assert split_env_hosts({}) == []",
            "assert split_env_hosts({'ALLOWED_HOSTS': None}) == []",
            "assert split_env_hosts({'DEBUG': '1'}) == []",
            "assert split_env_hosts({'HOST': 'local'}) == []",
        ),
        regression_tests="assert split_env_hosts({'ALLOWED_HOSTS': 'a.com, b.com'}) == ['a.com', 'b.com']",
        renames=(
            {"split_env_hosts": "parse_host_list", "env_map": "environ", "raw": "host_str"},
            {"split_env_hosts": "read_allowed_domains", "env_map": "cfg"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_04",
        split="train",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "class Node:\n"
            "    def __init__(self, name, parent=None):\n"
            "        self.name = name\n"
            "        self.parent = parent\n"
            "\n"
            "def parent_name(node):\n"
            "    return node.parent.name if node.parent is not None else 'ROOT'\n"
        ),
        fixed_line="    return node.parent.name if node.parent is not None else 'ROOT'",
        buggy_line="    return node.parent.name",
        explanation="Root nodes have node.parent == None, so node.parent.name raises AttributeError; guard with `if node.parent is not None`.",
        trigger_tests=(
            "assert parent_name(Node('top')) == 'ROOT'",
            "assert parent_name(Node('root', None)) == 'ROOT'",
            "assert parent_name(Node('main')) == 'ROOT'",
            "assert parent_name(Node('entry', parent=None)) == 'ROOT'",
        ),
        regression_tests="assert parent_name(Node('child', Node('top'))) == 'top'",
        renames=(
            {"parent_name": "get_parent_label", "node": "item"},
            {"parent_name": "resolve_parent_title", "node": "entry"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_05",
        split="train",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "def uppercase_region(meta):\n"
            "    region = meta.get('region')\n"
            "    return region.upper() if region is not None else 'GLOBAL'\n"
        ),
        fixed_line="    return region.upper() if region is not None else 'GLOBAL'",
        buggy_line="    return region.upper()",
        explanation="When 'region' is None or missing, region.upper() raises AttributeError; check `if region is not None`.",
        trigger_tests=(
            "assert uppercase_region({}) == 'GLOBAL'",
            "assert uppercase_region({'region': None}) == 'GLOBAL'",
            "assert uppercase_region({'env': 'prod'}) == 'GLOBAL'",
            "assert uppercase_region({'zone': 'a'}) == 'GLOBAL'",
        ),
        regression_tests="assert uppercase_region({'region': 'us-east'}) == 'US-EAST'",
        renames=(
            {"uppercase_region": "format_region_code", "meta": "info", "region": "loc"},
            {"uppercase_region": "normalize_zone", "meta": "tags"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_06",
        split="val",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "def extract_domain(email):\n"
            "    if email is None or '@' not in email:\n"
            "        return ''\n"
            "    return email.split('@', 1)[1].lower()\n"
        ),
        fixed_line="    if email is None or '@' not in email:",
        buggy_line="    if email == '':",
        explanation="When email is None, email.split('@', 1) raises AttributeError; guard against None and missing '@'.",
        trigger_tests=(
            "assert extract_domain(None) == ''",
            "assert extract_domain(None) == '' and extract_domain('a@B.COM') == 'b.com'",
            "assert extract_domain(None) == '' and extract_domain('x@Y.IO') == 'y.io'",
        ),
        regression_tests="assert extract_domain('User@Example.ORG') == 'example.org'",
        renames=(
            {"extract_domain": "get_mail_host", "email": "addr"},
            {"extract_domain": "parse_email_domain", "email": "contact"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_07",
        split="test",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "def sanitize_comment(text):\n"
            "    clean = (text or '').replace('\\n', ' ')\n"
            "    return clean.strip()\n"
        ),
        fixed_line="    clean = (text or '').replace('\\n', ' ')",
        buggy_line="    clean = text.replace('\\n', ' ')",
        explanation="Calling .replace() on None text raises AttributeError; coalesce None via `(text or '').replace(...)`.",
        trigger_tests=(
            "assert sanitize_comment(None) == ''",
            "assert sanitize_comment(None) == '' and sanitize_comment('a\\nb') == 'a b'",
            "assert sanitize_comment(None) == '' and sanitize_comment(' ok ') == 'ok'",
        ),
        regression_tests="assert sanitize_comment(' hi\\nthere ') == 'hi there'",
        renames=(
            {"sanitize_comment": "flatten_note", "text": "raw_note", "clean": "flat"},
            {"sanitize_comment": "clean_remark", "text": "body"},
        ),
    ),
    FamilySpec(
        family_id="attr_none_08",
        split="test",
        exception_type="AttributeError",
        root_cause="none_attribute_access",
        clean_code=(
            "def has_https_scheme(url):\n"
            "    return bool(url and url.startswith('https://'))\n"
        ),
        fixed_line="    return bool(url and url.startswith('https://'))",
        buggy_line="    return url.startswith('https://')",
        explanation="Calling url.startswith() when url is None raises AttributeError; short-circuit with `bool(url and ...)`.",
        trigger_tests=(
            "assert has_https_scheme(None) is False",
            "assert has_https_scheme(None) is False and has_https_scheme('https://a.io') is True",
            "assert has_https_scheme(None) is False and has_https_scheme('http://a.io') is False",
        ),
        regression_tests="assert has_https_scheme('https://ant-ling.com') is True",
        renames=(
            {"has_https_scheme": "is_secure_url", "url": "endpoint"},
            {"has_https_scheme": "check_tls_link", "url": "link"},
        ),
    ),

    # =========================================================================
    # AttributeError -> wrong_attribute_name (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="attr_wrong_01",
        split="train",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "def collect_even_squares(nums):\n"
            "    out = []\n"
            "    for n in nums:\n"
            "        if n % 2 == 0:\n"
            "            out.append(n * n)\n"
            "    return out\n"
        ),
        fixed_line="            out.append(n * n)",
        buggy_line="            out.push(n * n)",
        explanation="Python lists have no .push() method; replace out.push(n * n) with out.append(n * n).",
        trigger_tests=(
            "assert collect_even_squares([1, 2, 3, 4]) == [4, 16]",
            "assert collect_even_squares([2, 6]) == [4, 36]",
            "assert collect_even_squares([0, 5, 8]) == [0, 64]",
            "assert collect_even_squares([10]) == [100]",
        ),
        regression_tests="assert collect_even_squares([1, 3, 5]) == []",
        renames=(
            {"collect_even_squares": "square_evens", "nums": "vals", "out": "res"},
            {"collect_even_squares": "even_powers", "nums": "arr"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_02",
        split="train",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "def add_unique_domains(existing, incoming):\n"
            "    seen = set(existing)\n"
            "    for dom in incoming:\n"
            "        seen.add(dom.lower())\n"
            "    return sorted(seen)\n"
        ),
        fixed_line="        seen.add(dom.lower())",
        buggy_line="        seen.append(dom.lower())",
        explanation="Python sets use .add(), not .append(); change seen.append(...) to seen.add(...).",
        trigger_tests=(
            "assert add_unique_domains(['a.io'], ['B.IO', 'a.io']) == ['a.io', 'b.io']",
            "assert add_unique_domains([], ['X.COM']) == ['x.com']",
            "assert add_unique_domains(['c.org'], ['D.NET']) == ['c.org', 'd.net']",
            "assert add_unique_domains(['k.dev'], ['K.DEV']) == ['k.dev']",
        ),
        regression_tests="assert add_unique_domains(['z.io'], []) == ['z.io']",
        renames=(
            {"add_unique_domains": "merge_hosts", "existing": "base", "incoming": "extra", "seen": "uniq"},
            {"add_unique_domains": "dedup_domains", "dom": "host"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_03",
        split="train",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "class JobSpec:\n"
            "    def __init__(self, job_id, retries):\n"
            "        self.job_id = job_id\n"
            "        self.retries = retries\n"
            "\n"
            "def describe_job(spec):\n"
            "    return f'{spec.job_id}:{spec.retries}'\n"
        ),
        fixed_line="    return f'{spec.job_id}:{spec.retries}'",
        buggy_line="    return f'{spec.job_id}:{spec.retry_count}'",
        explanation="JobSpec defines attribute self.retries, not retry_count; access spec.retries.",
        trigger_tests=(
            "assert describe_job(JobSpec('j1', 3)) == 'j1:3'",
            "assert describe_job(JobSpec('sync', 0)) == 'sync:0'",
            "assert describe_job(JobSpec('etl', 5)) == 'etl:5'",
            "assert describe_job(JobSpec('mail', 2)) == 'mail:2'",
        ),
        regression_tests="assert JobSpec('a', 1).retries == 1",
        renames=(
            {"describe_job": "format_job_tag", "spec": "job"},
            {"describe_job": "render_job_info", "spec": "task"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_04",
        split="train",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "def contains_keyword(sentence, keyword):\n"
            "    low = sentence.lower()\n"
            "    return keyword.lower() in low\n"
        ),
        fixed_line="    return keyword.lower() in low",
        buggy_line="    return low.contains(keyword.lower())",
        explanation="Python str has no .contains() method; use the `in` membership operator.",
        trigger_tests=(
            "assert contains_keyword('Timeout on DB', 'timeout') is True",
            "assert contains_keyword('All good', 'error') is False",
            "assert contains_keyword('Cache MISS', 'miss') is True",
            "assert contains_keyword('HTTP 200', '500') is False",
        ),
        regression_tests="assert contains_keyword('', 'x') is False",
        renames=(
            {"contains_keyword": "has_term", "sentence": "text", "keyword": "term", "low": "lowered"},
            {"contains_keyword": "matches_word", "sentence": "line", "keyword": "needle"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_05",
        split="train",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "class Account:\n"
            "    def __init__(self, owner, balance):\n"
            "        self.owner = owner\n"
            "        self.balance = balance\n"
            "\n"
            "def can_withdraw(acct, amount):\n"
            "    return acct.balance >= amount\n"
        ),
        fixed_line="    return acct.balance >= amount",
        buggy_line="    return acct.amount_balance >= amount",
        explanation="Account defines attribute self.balance, not amount_balance; use acct.balance >= amount.",
        trigger_tests=(
            "assert can_withdraw(Account('Li', 100), 60) is True",
            "assert can_withdraw(Account('Wu', 50), 80) is False",
            "assert can_withdraw(Account('Jo', 20), 20) is True",
            "assert can_withdraw(Account('Bo', 0), 1) is False",
        ),
        regression_tests="assert Account('A', 10).owner == 'A'",
        renames=(
            {"can_withdraw": "has_funds", "acct": "wallet", "amount": "cost"},
            {"can_withdraw": "check_solvency", "acct": "account"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_06",
        split="val",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "def list_sorted_keys(mapping):\n"
            "    names = list(mapping.keys())\n"
            "    names.sort()\n"
            "    return names\n"
        ),
        fixed_line="    names = list(mapping.keys())",
        buggy_line="    names = list(mapping.key_list())",
        explanation="Python dict has no .key_list() method; retrieve keys via mapping.keys().",
        trigger_tests=(
            "assert list_sorted_keys({'b': 1, 'a': 2}) == ['a', 'b']",
            "assert list_sorted_keys({'z': 9}) == ['z']",
            "assert list_sorted_keys({'k2': 0, 'k1': 1}) == ['k1', 'k2']",
        ),
        regression_tests="assert list_sorted_keys({}) == []",
        renames=(
            {"list_sorted_keys": "ordered_dict_keys", "mapping": "table", "names": "keys"},
            {"list_sorted_keys": "sorted_field_names", "mapping": "cfg"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_07",
        split="test",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "class MetricPoint:\n"
            "    def __init__(self, ts, value):\n"
            "        self.ts = ts\n"
            "        self.value = value\n"
            "\n"
            "def sum_metric_values(points):\n"
            "    return sum(p.value for p in points)\n"
        ),
        fixed_line="    return sum(p.value for p in points)",
        buggy_line="    return sum(p.val for p in points)",
        explanation="MetricPoint stores self.value rather than val; replace p.val with p.value.",
        trigger_tests=(
            "assert sum_metric_values([MetricPoint(1, 5), MetricPoint(2, 7)]) == 12",
            "assert sum_metric_values([MetricPoint(0, 10)]) == 10",
            "assert sum_metric_values([MetricPoint(3, 1.5), MetricPoint(4, 2.5)]) == 4.0",
        ),
        regression_tests="assert sum_metric_values([]) == 0",
        renames=(
            {"sum_metric_values": "total_series_value", "points": "samples"},
            {"sum_metric_values": "aggregate_metrics", "points": "entries"},
        ),
    ),
    FamilySpec(
        family_id="attr_wrong_08",
        split="test",
        exception_type="AttributeError",
        root_cause="wrong_attribute_name",
        clean_code=(
            "def count_unique_words(sentence):\n"
            "    tokens = sentence.lower().split()\n"
            "    return len(set(tokens))\n"
        ),
        fixed_line="    return len(set(tokens))",
        buggy_line="    return set(tokens).size()",
        explanation="Python set has no .size() method; use built-in len(set(tokens)).",
        trigger_tests=(
            "assert count_unique_words('Red red blue') == 2",
            "assert count_unique_words('one two three') == 3",
            "assert count_unique_words('echo ECHO') == 1",
        ),
        regression_tests="assert count_unique_words('') == 0",
        renames=(
            {"count_unique_words": "vocab_size", "sentence": "text", "tokens": "words"},
            {"count_unique_words": "distinct_word_count", "sentence": "line"},
        ),
    ),
]
