#!/usr/bin/env python3
"""48 distinct Python program families for ZeroDivisionError (16), UnboundLocalError (16), and NameError (16)."""

from __future__ import annotations

from scripts.family_schema import FamilySpec

ZERO_UNBOUND_NAME_FAMILIES: list[FamilySpec] = [
    # =========================================================================
    # ZeroDivisionError -> empty_denominator_length (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="zero_len_01",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def average_score(scores):\n"
            "    total = sum(scores)\n"
            "    return round(total / len(scores), 2) if scores else 0.0\n"
        ),
        fixed_line="    return round(total / len(scores), 2) if scores else 0.0",
        buggy_line="    return round(total / len(scores), 2)",
        explanation="Dividing by len(scores) raises ZeroDivisionError on an empty sequence; return 0.0 when scores is empty.",
        trigger_tests=(
            "assert average_score([]) == 0.0",
            "assert average_score(()) == 0.0",
            "assert average_score(list()) == 0.0",
            "assert average_score([]) == 0.0 and average_score([10, 20]) == 15.0",
        ),
        regression_tests="assert average_score([80, 90, 100]) == 90.0",
        renames=(
            {"average_score": "mean_points", "scores": "vals", "total": "acc"},
            {"average_score": "compute_mean", "scores": "nums"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_02",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def pass_rate_percent(results):\n"
            "    passed = sum(1 for ok in results if ok)\n"
            "    denom = len(results) or 1\n"
            "    return round(passed * 100.0 / denom, 1)\n"
        ),
        fixed_line="    denom = len(results) or 1",
        buggy_line="    denom = len(results)",
        explanation="When results is empty, len(results) is 0 and causes ZeroDivisionError; guard denominator via `len(results) or 1`.",
        trigger_tests=(
            "assert pass_rate_percent([]) == 0.0",
            "assert pass_rate_percent(()) == 0.0",
            "assert pass_rate_percent(list()) == 0.0",
            "assert pass_rate_percent([]) == 0.0 and pass_rate_percent([True, False]) == 50.0",
        ),
        regression_tests="assert pass_rate_percent([True, True, False, True]) == 75.0",
        renames=(
            {"pass_rate_percent": "success_pct", "results": "outcomes", "passed": "hits"},
            {"pass_rate_percent": "ok_ratio_pct", "denom": "count"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_03",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def average_word_length(sentence):\n"
            "    words = sentence.split()\n"
            "    chars = sum(len(w) for w in words)\n"
            "    return round(chars / len(words), 2) if words else 0.0\n"
        ),
        fixed_line="    return round(chars / len(words), 2) if words else 0.0",
        buggy_line="    return round(chars / len(words), 2)",
        explanation="Blank input yields zero words, causing division by len(words) == 0; guard with `if words else 0.0`.",
        trigger_tests=(
            "assert average_word_length('') == 0.0",
            "assert average_word_length('   ') == 0.0",
            "assert average_word_length('\\t\\n') == 0.0",
            "assert average_word_length('     ') == 0.0",
        ),
        regression_tests="assert average_word_length('hi python') == 4.0",
        renames=(
            {"average_word_length": "mean_token_len", "sentence": "text", "words": "tokens"},
            {"average_word_length": "avg_char_per_word", "chars": "total_chars"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_04",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def mean_positive_latency(samples):\n"
            "    valid = [x for x in samples if x > 0]\n"
            "    if not valid:\n"
            "        return 0.0\n"
            "    return round(sum(valid) / len(valid), 2)\n"
        ),
        fixed_line="    if not valid:",
        buggy_line="    if not samples:",
        explanation="Checking `if not samples` misses cases where all elements are filtered out, leaving len(valid) == 0; check `if not valid:`.",
        trigger_tests=(
            "assert mean_positive_latency([0, -2, -5]) == 0.0",
            "assert mean_positive_latency([-1]) == 0.0",
            "assert mean_positive_latency([0, 0]) == 0.0",
            "assert mean_positive_latency([-10, 0]) == 0.0",
        ),
        regression_tests=(
            "assert mean_positive_latency([0, 10, 20]) == 15.0\n"
            "assert mean_positive_latency([]) == 0.0"
        ),
        renames=(
            {"mean_positive_latency": "avg_valid_rtt", "samples": "rtts", "valid": "pos"},
            {"mean_positive_latency": "positive_mean_ms", "samples": "values"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_05",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def distinct_token_ratio(tokens):\n"
            "    n = len(tokens)\n"
            "    return round(len(set(tokens)) / n, 3) if n > 0 else 0.0\n"
        ),
        fixed_line="    return round(len(set(tokens)) / n, 3) if n > 0 else 0.0",
        buggy_line="    return round(len(set(tokens)) / n, 3)",
        explanation="Empty token list makes n == 0 and raises ZeroDivisionError; guard division with `if n > 0 else 0.0`.",
        trigger_tests=(
            "assert distinct_token_ratio([]) == 0.0",
            "assert distinct_token_ratio(()) == 0.0",
            "assert distinct_token_ratio(list()) == 0.0",
            "assert distinct_token_ratio([]) == 0.0 and distinct_token_ratio(['a', 'a']) == 0.5",
        ),
        regression_tests="assert distinct_token_ratio(['a', 'b', 'a', 'c']) == 0.75",
        renames=(
            {"distinct_token_ratio": "lexical_diversity", "tokens": "words", "n": "total"},
            {"distinct_token_ratio": "unique_share", "tokens": "items"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_06",
        split="val",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def average_order_value(orders):\n"
            "    paid = [o['amount'] for o in orders if o.get('paid')]\n"
            "    count = len(paid)\n"
            "    return round(sum(paid) / count, 2) if count else 0.0\n"
        ),
        fixed_line="    return round(sum(paid) / count, 2) if count else 0.0",
        buggy_line="    return round(sum(paid) / count, 2)",
        explanation="When no orders are paid, count is 0 and sum(paid) / count raises ZeroDivisionError; return 0.0 if count is 0.",
        trigger_tests=(
            "assert average_order_value([{'amount': 50, 'paid': False}]) == 0.0",
            "assert average_order_value([]) == 0.0",
            "assert average_order_value([{'amount': 20}]) == 0.0",
        ),
        regression_tests="assert average_order_value([{'amount': 10, 'paid': True}, {'amount': 30, 'paid': True}]) == 20.0",
        renames=(
            {"average_order_value": "mean_paid_order", "orders": "bills", "paid": "settled"},
            {"average_order_value": "avg_settled_amount", "count": "num_paid"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_07",
        split="test",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def error_line_fraction(log_lines):\n"
            "    errs = [ln for ln in log_lines if 'ERROR' in ln]\n"
            "    total = len(log_lines)\n"
            "    return round(len(errs) / total, 4) if total else 0.0\n"
        ),
        fixed_line="    return round(len(errs) / total, 4) if total else 0.0",
        buggy_line="    return round(len(errs) / total, 4)",
        explanation="Empty log_lines gives total == 0, causing ZeroDivisionError; return 0.0 when total is zero.",
        trigger_tests=(
            "assert error_line_fraction([]) == 0.0",
            "assert error_line_fraction(()) == 0.0",
            "assert error_line_fraction(list()) == 0.0",
        ),
        regression_tests="assert error_line_fraction(['INFO ok', 'ERROR fail']) == 0.5",
        renames=(
            {"error_line_fraction": "err_ratio", "log_lines": "rows", "errs": "bad_rows"},
            {"error_line_fraction": "failure_line_rate", "log_lines": "entries"},
        ),
    ),
    FamilySpec(
        family_id="zero_len_08",
        split="test",
        exception_type="ZeroDivisionError",
        root_cause="empty_denominator_length",
        clean_code=(
            "def mean_active_balance(accounts):\n"
            "    active = [a['bal'] for a in accounts if a.get('active')]\n"
            "    if len(active) == 0:\n"
            "        return 0.0\n"
            "    return round(sum(active) / len(active), 2)\n"
        ),
        fixed_line="    if len(active) == 0:",
        buggy_line="    if len(accounts) == 0:",
        explanation="Guarding only len(accounts) == 0 still divides by zero when no account is active; check `if len(active) == 0:`.",
        trigger_tests=(
            "assert mean_active_balance([{'bal': 100, 'active': False}]) == 0.0",
            "assert mean_active_balance([{'bal': 50}]) == 0.0",
            "assert mean_active_balance([{'bal': 10, 'active': False}, {'bal': 20, 'active': False}]) == 0.0",
        ),
        regression_tests=(
            "assert mean_active_balance([{'bal': 10, 'active': True}, {'bal': 30, 'active': True}]) == 20.0\n"
            "assert mean_active_balance([]) == 0.0"
        ),
        renames=(
            {"mean_active_balance": "avg_open_balance", "accounts": "wallets", "active": "open_bals"},
            {"mean_active_balance": "active_wallet_mean", "accounts": "records"},
        ),
    ),

    # =========================================================================
    # ZeroDivisionError -> zero_divisor_unchecked (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="zero_div_01",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def compute_ctr(clicks, impressions):\n"
            "    if impressions == 0:\n"
            "        return 0.0\n"
            "    return round(clicks / impressions, 4)\n"
        ),
        fixed_line="    if impressions == 0:",
        buggy_line="    if impressions < 0:",
        explanation="Checking `impressions < 0` leaves impressions == 0 unguarded, causing ZeroDivisionError; check `impressions == 0`.",
        trigger_tests=(
            "assert compute_ctr(0, 0) == 0.0",
            "assert compute_ctr(5, 0) == 0.0",
            "assert compute_ctr(1, 0) == 0.0",
            "assert compute_ctr(0, 0) == 0.0 and compute_ctr(10, 100) == 0.1",
        ),
        regression_tests="assert compute_ctr(25, 200) == 0.125",
        renames=(
            {"compute_ctr": "click_through_rate", "clicks": "hits", "impressions": "views"},
            {"compute_ctr": "calc_click_ratio", "clicks": "taps", "impressions": "shows"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_02",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def weighted_average(pairs):\n"
            "    num = sum(v * w for v, w in pairs)\n"
            "    w_sum = sum(w for _, w in pairs)\n"
            "    return round(num / w_sum, 3) if w_sum != 0 else 0.0\n"
        ),
        fixed_line="    return round(num / w_sum, 3) if w_sum != 0 else 0.0",
        buggy_line="    return round(num / w_sum, 3)",
        explanation="When all weights sum to 0, dividing by w_sum raises ZeroDivisionError; guard with `if w_sum != 0 else 0.0`.",
        trigger_tests=(
            "assert weighted_average([(10, 0), (20, 0)]) == 0.0",
            "assert weighted_average([(5, 1), (5, -1)]) == 0.0",
            "assert weighted_average([]) == 0.0",
            "assert weighted_average([(99, 0.0)]) == 0.0",
        ),
        regression_tests="assert weighted_average([(10, 1), (20, 3)]) == 17.5",
        renames=(
            {"weighted_average": "calc_weighted_mean", "pairs": "entries", "w_sum": "total_w"},
            {"weighted_average": "weighted_score", "num": "weighted_sum"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_03",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def normalize_value(x, lo, hi):\n"
            "    span = hi - lo\n"
            "    return (x - lo) / span if span != 0 else 0.0\n"
        ),
        fixed_line="    return (x - lo) / span if span != 0 else 0.0",
        buggy_line="    return (x - lo) / span",
        explanation="When lo == hi, span is 0 and `(x - lo) / span` raises ZeroDivisionError; return 0.0 if span == 0.",
        trigger_tests=(
            "assert normalize_value(5, 5, 5) == 0.0",
            "assert normalize_value(0, 10, 10) == 0.0",
            "assert normalize_value(3.0, 3.0, 3.0) == 0.0",
            "assert normalize_value(7, 7, 7) == 0.0",
        ),
        regression_tests="assert normalize_value(15, 10, 20) == 0.5",
        renames=(
            {"normalize_value": "minmax_scale", "lo": "low", "hi": "high", "span": "width"},
            {"normalize_value": "rescale_scalar", "x": "val", "span": "rng"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_04",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def compute_f1(precision, recall):\n"
            "    denom = precision + recall\n"
            "    return round(2 * precision * recall / denom, 4) if denom > 0 else 0.0\n"
        ),
        fixed_line="    return round(2 * precision * recall / denom, 4) if denom > 0 else 0.0",
        buggy_line="    return round(2 * precision * recall / denom, 4)",
        explanation="When precision and recall are both 0, denom is 0 and causes ZeroDivisionError; guard with `if denom > 0 else 0.0`.",
        trigger_tests=(
            "assert compute_f1(0.0, 0.0) == 0.0",
            "assert compute_f1(0, 0) == 0.0",
            "assert compute_f1(0.0, 0.0) == 0.0 and compute_f1(1.0, 1.0) == 1.0",
            "assert compute_f1(0, 0) == 0.0 and compute_f1(0.5, 0.5) == 0.5",
        ),
        regression_tests="assert compute_f1(0.8, 0.5) == 0.6154",
        renames=(
            {"compute_f1": "harmonic_f1", "precision": "prec", "recall": "rec"},
            {"compute_f1": "f1_metric", "denom": "pr_sum"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_05",
        split="train",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def throughput_per_sec(items_done, elapsed_sec):\n"
            "    duration = elapsed_sec if elapsed_sec > 0 else 1e-6\n"
            "    return round(items_done / duration, 2)\n"
        ),
        fixed_line="    duration = elapsed_sec if elapsed_sec > 0 else 1e-6",
        buggy_line="    duration = elapsed_sec",
        explanation="Zero elapsed_sec causes ZeroDivisionError in items_done / duration; clamp non-positive duration to 1e-6.",
        trigger_tests=(
            "assert throughput_per_sec(0, 0.0) == 0.0",
            "assert throughput_per_sec(1, 0) > 0",
            "assert throughput_per_sec(5, 0.0) > 0",
            "assert throughput_per_sec(10, 0) > 0",
        ),
        regression_tests="assert throughput_per_sec(50, 2.0) == 25.0",
        renames=(
            {"throughput_per_sec": "calc_qps", "items_done": "requests", "elapsed_sec": "secs"},
            {"throughput_per_sec": "items_rate", "duration": "dt"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_06",
        split="val",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def shard_bucket(key_hash, num_shards):\n"
            "    shards = max(1, num_shards)\n"
            "    return key_hash % shards\n"
        ),
        fixed_line="    shards = max(1, num_shards)",
        buggy_line="    shards = num_shards",
        explanation="Modulo by num_shards == 0 raises ZeroDivisionError; ensure at least 1 shard with `max(1, num_shards)`.",
        trigger_tests=(
            "assert shard_bucket(42, 0) == 0",
            "assert shard_bucket(100, 0) == 0",
            "assert shard_bucket(7, 0) == 0",
        ),
        regression_tests="assert shard_bucket(10, 4) == 2",
        renames=(
            {"shard_bucket": "route_partition", "key_hash": "digest", "num_shards": "partitions"},
            {"shard_bucket": "pick_shard", "shards": "buckets"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_07",
        split="test",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def budget_utilization(spent, budget):\n"
            "    if budget <= 0:\n"
            "        return 0.0\n"
            "    return round(spent / budget * 100.0, 2)\n"
        ),
        fixed_line="    if budget <= 0:",
        buggy_line="    if spent <= 0:",
        explanation="Checking `spent <= 0` does not guard `budget == 0`, causing ZeroDivisionError; check `if budget <= 0:`.",
        trigger_tests=(
            "assert budget_utilization(100.0, 0.0) == 0.0",
            "assert budget_utilization(50, 0) == 0.0",
            "assert budget_utilization(1.5, 0.0) == 0.0",
        ),
        regression_tests=(
            "assert budget_utilization(25, 100) == 25.0\n"
            "assert budget_utilization(0, 100) == 0.0"
        ),
        renames=(
            {"budget_utilization": "spend_pct", "spent": "used", "budget": "cap"},
            {"budget_utilization": "quota_usage_pct", "spent": "cost", "budget": "limit"},
        ),
    ),
    FamilySpec(
        family_id="zero_div_08",
        split="test",
        exception_type="ZeroDivisionError",
        root_cause="zero_divisor_unchecked",
        clean_code=(
            "def pages_needed(total_items, page_size):\n"
            "    size = max(1, page_size)\n"
            "    return (total_items + size - 1) // size\n"
        ),
        fixed_line="    size = max(1, page_size)",
        buggy_line="    size = page_size",
        explanation="Floor division by page_size == 0 raises ZeroDivisionError; enforce positive size with `max(1, page_size)`.",
        trigger_tests=(
            "assert pages_needed(10, 0) == 10",
            "assert pages_needed(0, 0) == 0",
            "assert pages_needed(3, 0) == 3",
        ),
        regression_tests="assert pages_needed(25, 10) == 3",
        renames=(
            {"pages_needed": "count_pages", "total_items": "count", "page_size": "per_page"},
            {"pages_needed": "calc_num_pages", "size": "step"},
        ),
    ),

    # =========================================================================
    # UnboundLocalError -> missing_branch_initialization (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="unbound_branch_01",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def classify_tier(spend):\n"
            "    label, bonus = 'bronze', 0\n"
            "    if spend >= 1000:\n"
            "        label = 'gold'\n"
            "        bonus = 50\n"
            "    elif spend >= 500:\n"
            "        label = 'silver'\n"
            "        bonus = 20\n"
            "    return f'{label}:{bonus}'\n"
        ),
        fixed_line="    label, bonus = 'bronze', 0",
        buggy_line="    label = 'bronze'",
        explanation="bonus is only assigned in the >= 500 branches, causing UnboundLocalError for lower spend; initialize bonus = 0 upfront.",
        trigger_tests=(
            "assert classify_tier(100) == 'bronze:0'",
            "assert classify_tier(0) == 'bronze:0'",
            "assert classify_tier(499) == 'bronze:0'",
            "assert classify_tier(250) == 'bronze:0'",
        ),
        regression_tests=(
            "assert classify_tier(1200) == 'gold:50'\n"
            "assert classify_tier(600) == 'silver:20'"
        ),
        renames=(
            {"classify_tier": "assign_member_level", "spend": "amount", "label": "tier"},
            {"classify_tier": "loyalty_badge", "bonus": "perk"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_02",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def find_first_even(nums):\n"
            "    seen, result = 0, -1\n"
            "    for x in nums:\n"
            "        seen += 1\n"
            "        if x % 2 == 0:\n"
            "            result = x\n"
            "            break\n"
            "    return result\n"
        ),
        fixed_line="    seen, result = 0, -1",
        buggy_line="    seen = 0",
        explanation="When no even number exists, result is never assigned before return, raising UnboundLocalError; initialize `seen, result = 0, -1`.",
        trigger_tests=(
            "assert find_first_even([1, 3, 5]) == -1",
            "assert find_first_even([]) == -1",
            "assert find_first_even([7, 9]) == -1",
            "assert find_first_even([11]) == -1",
        ),
        regression_tests="assert find_first_even([1, 4, 6]) == 4",
        renames=(
            {"find_first_even": "first_even_value", "nums": "vals", "result": "hit"},
            {"find_first_even": "locate_even", "seen": "checked"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_03",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def compute_penalty(days_late, waived):\n"
            "    fee = 0.0\n"
            "    if not waived and days_late > 0:\n"
            "        fee = days_late * 2.5\n"
            "    return round(fee, 2)\n"
        ),
        fixed_line="    fee = 0.0",
        buggy_line="    rate = 2.5",
        explanation="fee is unassigned when waived is True or days_late <= 0, causing UnboundLocalError on return; initialize fee = 0.0.",
        trigger_tests=(
            "assert compute_penalty(0, False) == 0.0",
            "assert compute_penalty(5, True) == 0.0",
            "assert compute_penalty(-1, False) == 0.0",
            "assert compute_penalty(10, True) == 0.0",
        ),
        regression_tests="assert compute_penalty(4, False) == 10.0",
        renames=(
            {"compute_penalty": "late_charge", "days_late": "overdue_days", "fee": "fine"},
            {"compute_penalty": "calc_overdue_fee", "waived": "exempt"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_04",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def parse_severity(code):\n"
            "    level = 'INFO'\n"
            "    if code >= 500:\n"
            "        level = 'CRITICAL'\n"
            "    elif code >= 400:\n"
            "        level = 'WARN'\n"
            "    return level\n"
        ),
        fixed_line="    level = 'INFO'",
        buggy_line="    default_code = 200",
        explanation="When code < 400, neither branch binds level, causing UnboundLocalError on return; initialize level = 'INFO'.",
        trigger_tests=(
            "assert parse_severity(200) == 'INFO'",
            "assert parse_severity(204) == 'INFO'",
            "assert parse_severity(301) == 'INFO'",
            "assert parse_severity(100) == 'INFO'",
        ),
        regression_tests=(
            "assert parse_severity(404) == 'WARN'\n"
            "assert parse_severity(503) == 'CRITICAL'"
        ),
        renames=(
            {"parse_severity": "http_log_level", "code": "status", "level": "sev"},
            {"parse_severity": "status_to_level", "code": "http_code"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_05",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def sum_positive_and_count(values):\n"
            "    acc, cnt = 0, 0\n"
            "    for v in values:\n"
            "        if v > 0:\n"
            "            acc += v\n"
            "            cnt += 1\n"
            "    return acc, cnt\n"
        ),
        fixed_line="    acc, cnt = 0, 0",
        buggy_line="    cnt = 0",
        explanation="acc is referenced in `acc += v` and return without prior initialization; initialize `acc, cnt = 0, 0`.",
        trigger_tests=(
            "assert sum_positive_and_count([1, 2, -1]) == (3, 2)",
            "assert sum_positive_and_count([]) == (0, 0)",
            "assert sum_positive_and_count([-5, 0]) == (0, 0)",
            "assert sum_positive_and_count([10]) == (10, 1)",
        ),
        regression_tests="assert sum_positive_and_count([4, -2, 6]) == (10, 2)",
        renames=(
            {"sum_positive_and_count": "tally_positives", "values": "nums", "acc": "total"},
            {"sum_positive_and_count": "pos_sum_count", "cnt": "num"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_06",
        split="val",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def resolve_route(method, is_admin):\n"
            "    target = '/denied'\n"
            "    if method == 'GET':\n"
            "        target = '/read'\n"
            "    elif method == 'POST' and is_admin:\n"
            "        target = '/write'\n"
            "    return target\n"
        ),
        fixed_line="    target = '/denied'",
        buggy_line="    fallback = '/denied'",
        explanation="When method is POST without admin rights, target is never bound, causing UnboundLocalError; initialize target = '/denied'.",
        trigger_tests=(
            "assert resolve_route('POST', False) == '/denied'",
            "assert resolve_route('DELETE', False) == '/denied'",
            "assert resolve_route('PUT', True) == '/denied'",
        ),
        regression_tests=(
            "assert resolve_route('GET', False) == '/read'\n"
            "assert resolve_route('POST', True) == '/write'"
        ),
        renames=(
            {"resolve_route": "dispatch_path", "method": "verb", "target": "route"},
            {"resolve_route": "pick_endpoint", "is_admin": "privileged"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_07",
        split="test",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def max_streak(flags):\n"
            "    cur, best = 0, 0\n"
            "    for ok in flags:\n"
            "        if ok:\n"
            "            cur += 1\n"
            "            if cur > best:\n"
            "                best = cur\n"
            "        else:\n"
            "            cur = 0\n"
            "    return best\n"
        ),
        fixed_line="    cur, best = 0, 0",
        buggy_line="    cur = 0",
        explanation="best is read before assignment inside the loop and on empty flags; initialize `cur, best = 0, 0`.",
        trigger_tests=(
            "assert max_streak([True, True, False, True]) == 2",
            "assert max_streak([]) == 0",
            "assert max_streak([False, False]) == 0",
        ),
        regression_tests="assert max_streak([True, True, True]) == 3",
        renames=(
            {"max_streak": "longest_true_run", "flags": "bits", "cur": "run"},
            {"max_streak": "best_run_len", "best": "peak"},
        ),
    ),
    FamilySpec(
        family_id="unbound_branch_08",
        split="test",
        exception_type="UnboundLocalError",
        root_cause="missing_branch_initialization",
        clean_code=(
            "def pick_discount_code(cart_total, is_vip):\n"
            "    promo = 'NONE'\n"
            "    if is_vip:\n"
            "        promo = 'VIP20'\n"
            "    elif cart_total >= 200:\n"
            "        promo = 'SAVE10'\n"
            "    return promo\n"
        ),
        fixed_line="    promo = 'NONE'",
        buggy_line="    default_promo = 'NONE'",
        explanation="Non-VIP carts under 200 skip both branches, leaving promo unbound on return; initialize promo = 'NONE'.",
        trigger_tests=(
            "assert pick_discount_code(50, False) == 'NONE'",
            "assert pick_discount_code(0, False) == 'NONE'",
            "assert pick_discount_code(199, False) == 'NONE'",
        ),
        regression_tests=(
            "assert pick_discount_code(10, True) == 'VIP20'\n"
            "assert pick_discount_code(250, False) == 'SAVE10'"
        ),
        renames=(
            {"pick_discount_code": "select_coupon", "cart_total": "subtotal", "promo": "coupon"},
            {"pick_discount_code": "choose_voucher", "is_vip": "member"},
        ),
    ),

    # =========================================================================
    # UnboundLocalError -> local_shadowing_before_assignment (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="unbound_shadow_01",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "BASE_TAX = 0.08\n"
            "\n"
            "def calc_sales_tax(price, reduced):\n"
            "    rate = BASE_TAX\n"
            "    if reduced:\n"
            "        rate = 0.05\n"
            "    return round(price * rate, 2)\n"
        ),
        fixed_line="        rate = 0.05",
        buggy_line="        BASE_TAX = 0.05",
        explanation="Assigning BASE_TAX inside the function shadows the module constant and triggers UnboundLocalError on read; assign local `rate = 0.05`.",
        trigger_tests=(
            "assert calc_sales_tax(100.0, False) == 8.0",
            "assert calc_sales_tax(100.0, True) == 5.0",
            "assert calc_sales_tax(50.0, False) == 4.0",
            "assert calc_sales_tax(200.0, True) == 10.0",
        ),
        regression_tests="assert calc_sales_tax(0.0, False) == 0.0",
        renames=(
            {"calc_sales_tax": "compute_vat", "price": "amount", "reduced": "discounted"},
            {"calc_sales_tax": "estimate_tax", "rate": "tax_rate"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_02",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "DEFAULT_RETRIES = 3\n"
            "\n"
            "def effective_retries(is_critical):\n"
            "    retries = DEFAULT_RETRIES\n"
            "    if is_critical:\n"
            "        retries = DEFAULT_RETRIES + 2\n"
            "    return retries\n"
        ),
        fixed_line="        retries = DEFAULT_RETRIES + 2",
        buggy_line="        DEFAULT_RETRIES = DEFAULT_RETRIES + 2",
        explanation="Rebinding DEFAULT_RETRIES locally shadows the global constant before read; assign to local `retries` instead.",
        trigger_tests=(
            "assert effective_retries(True) == 5",
            "assert effective_retries(False) == 3",
            "assert effective_retries(True) == 5 and effective_retries(False) == 3",
            "assert effective_retries(1) == 5",
        ),
        regression_tests="assert DEFAULT_RETRIES == 3",
        renames=(
            {"effective_retries": "resolve_attempts", "is_critical": "urgent", "retries": "attempts"},
            {"effective_retries": "get_retry_budget", "is_critical": "high_prio"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_03",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "SCALE_FACTOR = 10\n"
            "\n"
            "def scale_reading(val, boost):\n"
            "    factor = SCALE_FACTOR\n"
            "    if boost:\n"
            "        factor = SCALE_FACTOR * 2\n"
            "    return val * factor\n"
        ),
        fixed_line="        factor = SCALE_FACTOR * 2",
        buggy_line="        SCALE_FACTOR = SCALE_FACTOR * 2",
        explanation="Reassigning SCALE_FACTOR inside scale_reading shadows the module global and raises UnboundLocalError; assign `factor = SCALE_FACTOR * 2`.",
        trigger_tests=(
            "assert scale_reading(4, False) == 40",
            "assert scale_reading(4, True) == 80",
            "assert scale_reading(3, True) == 60",
            "assert scale_reading(7, False) == 70",
        ),
        regression_tests="assert scale_reading(0, True) == 0",
        renames=(
            {"scale_reading": "amplify_sample", "val": "sample", "boost": "double"},
            {"scale_reading": "apply_gain", "factor": "gain"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_04",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "MAX_LIMIT = 100\n"
            "\n"
            "def clamp_batch_size(requested, allow_large):\n"
            "    cap = MAX_LIMIT\n"
            "    if allow_large:\n"
            "        cap = 500\n"
            "    return min(requested, cap)\n"
        ),
        fixed_line="        cap = 500",
        buggy_line="        MAX_LIMIT = 500",
        explanation="Assigning MAX_LIMIT = 500 turns MAX_LIMIT into an uninitialized local on `cap = MAX_LIMIT`; assign `cap = 500` instead.",
        trigger_tests=(
            "assert clamp_batch_size(250, False) == 100",
            "assert clamp_batch_size(250, True) == 250",
            "assert clamp_batch_size(80, False) == 80",
            "assert clamp_batch_size(900, True) == 500",
        ),
        regression_tests="assert MAX_LIMIT == 100",
        renames=(
            {"clamp_batch_size": "cap_chunk_size", "requested": "want", "allow_large": "extended"},
            {"clamp_batch_size": "bound_batch", "cap": "upper"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_05",
        split="train",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "def make_step_counter(start):\n"
            "    total = start\n"
            "    def advance(step):\n"
            "        nonlocal total\n"
            "        total += step\n"
            "        return total\n"
            "    return advance\n"
        ),
        fixed_line="        nonlocal total",
        buggy_line="        # update outer total",
        explanation="Augmented assignment `total += step` treats total as an unbound local inside the closure; declare `nonlocal total`.",
        trigger_tests=(
            "fn = make_step_counter(10)\nassert fn(5) == 15 and fn(3) == 18",
            "fn = make_step_counter(0)\nassert fn(1) == 1 and fn(2) == 3",
            "fn = make_step_counter(100)\nassert fn(25) == 125",
            "fn = make_step_counter(7)\nassert fn(0) == 7 and fn(4) == 11",
        ),
        regression_tests="f = make_step_counter(2)\nassert f(8) == 10",
        renames=(
            {"make_step_counter": "build_accumulator", "advance": "bump", "total": "acc"},
            {"make_step_counter": "create_tally", "start": "init_val", "step": "delta"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_06",
        split="val",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "BASE_QUOTA = 60\n"
            "\n"
            "def compute_quota(tier):\n"
            "    quota = BASE_QUOTA\n"
            "    if tier == 'pro':\n"
            "        quota = BASE_QUOTA * 4\n"
            "    return quota\n"
        ),
        fixed_line="        quota = BASE_QUOTA * 4",
        buggy_line="        BASE_QUOTA = BASE_QUOTA * 4",
        explanation="Assigning BASE_QUOTA inside compute_quota shadows the module constant before read; update local `quota` instead.",
        trigger_tests=(
            "assert compute_quota('free') == 60",
            "assert compute_quota('pro') == 240",
            "assert compute_quota('starter') == 60",
        ),
        regression_tests="assert BASE_QUOTA == 60",
        renames=(
            {"compute_quota": "rate_limit_rpm", "tier": "plan", "quota": "limit"},
            {"compute_quota": "resolve_rpm_cap", "tier": "level"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_07",
        split="test",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "BASE_PORT = 8000\n"
            "\n"
            "def service_port(offset):\n"
            "    port = BASE_PORT\n"
            "    if offset > 0:\n"
            "        port = BASE_PORT + offset\n"
            "    return port\n"
        ),
        fixed_line="        port = BASE_PORT + offset",
        buggy_line="        BASE_PORT = BASE_PORT + offset",
        explanation="Rebinding BASE_PORT in the `if` block shadows the module global before `port = BASE_PORT`; assign `port = BASE_PORT + offset`.",
        trigger_tests=(
            "assert service_port(0) == 8000",
            "assert service_port(80) == 8080",
            "assert service_port(5) == 8005",
        ),
        regression_tests="assert BASE_PORT == 8000",
        renames=(
            {"service_port": "worker_port", "offset": "shift", "port": "listen_port"},
            {"service_port": "resolve_bind_port", "offset": "delta"},
        ),
    ),
    FamilySpec(
        family_id="unbound_shadow_08",
        split="test",
        exception_type="UnboundLocalError",
        root_cause="local_shadowing_before_assignment",
        clean_code=(
            "def make_hit_tracker():\n"
            "    hits = 0\n"
            "    def record(ok):\n"
            "        nonlocal hits\n"
            "        if ok:\n"
            "            hits += 1\n"
            "        return hits\n"
            "    return record\n"
        ),
        fixed_line="        nonlocal hits",
        buggy_line="        # track closure hits",
        explanation="Incrementing `hits += 1` inside the nested function shadows the enclosing variable without `nonlocal hits`.",
        trigger_tests=(
            "rec = make_hit_tracker()\nassert rec(True) == 1 and rec(False) == 1",
            "rec = make_hit_tracker()\nassert rec(False) == 0 and rec(True) == 1",
            "rec = make_hit_tracker()\nassert rec(True) == 1 and rec(True) == 2",
        ),
        regression_tests="t = make_hit_tracker()\nassert t(True) == 1",
        renames=(
            {"make_hit_tracker": "new_pass_counter", "hits": "cnt", "record": "log_event"},
            {"make_hit_tracker": "build_ok_counter", "ok": "success"},
        ),
    ),

    # =========================================================================
    # NameError -> typo_identifier (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="name_typo_01",
        split="train",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def compute_discounted_total(prices, discount):\n"
            "    subtotal = sum(prices)\n"
            "    payable = subtotal * (1.0 - discount)\n"
            "    return round(payable, 2)\n"
        ),
        fixed_line="    payable = subtotal * (1.0 - discount)",
        buggy_line="    payable = subtoal * (1.0 - discount)",
        explanation="Identifier `subtoal` is a typo for local variable `subtotal`; correct the spelling.",
        trigger_tests=(
            "assert compute_discounted_total([10, 20], 0.1) == 27.0",
            "assert compute_discounted_total([50], 0.2) == 40.0",
            "assert compute_discounted_total([5, 5, 10], 0.0) == 20.0",
            "assert compute_discounted_total([100], 0.5) == 50.0",
        ),
        regression_tests="assert compute_discounted_total([], 0.1) == 0.0",
        renames=(
            {"compute_discounted_total": "net_cart_amount", "prices": "costs", "payable": "final_amt"},
            {"compute_discounted_total": "apply_rebate", "discount": "rebate"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_02",
        split="train",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def count_above_threshold(values, threshold):\n"
            "    hits = 0\n"
            "    for v in values:\n"
            "        if v > threshold:\n"
            "            hits += 1\n"
            "    return hits\n"
        ),
        fixed_line="        if v > threshold:",
        buggy_line="        if v > treshold:",
        explanation="Identifier `treshold` misspells parameter `threshold`; fix the variable name.",
        trigger_tests=(
            "assert count_above_threshold([1, 5, 10], 4) == 2",
            "assert count_above_threshold([2, 3], 10) == 0",
            "assert count_above_threshold([8, 9, 12], 8) == 2",
            "assert count_above_threshold([100], 50) == 1",
        ),
        regression_tests="assert count_above_threshold([], 5) == 0",
        renames=(
            {"count_above_threshold": "tally_exceeding", "values": "nums", "hits": "cnt"},
            {"count_above_threshold": "num_over_cutoff", "values": "readings"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_03",
        split="train",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def build_audit_tag(customer_id, action):\n"
            "    clean_action = action.strip().upper()\n"
            "    return f'{customer_id}:{clean_action}'\n"
        ),
        fixed_line="    return f'{customer_id}:{clean_action}'",
        buggy_line="    return f'{customr_id}:{clean_action}'",
        explanation="Identifier `customr_id` is a misspelling of parameter `customer_id`; fix the typo.",
        trigger_tests=(
            "assert build_audit_tag(101, ' login ') == '101:LOGIN'",
            "assert build_audit_tag(7, 'pay') == '7:PAY'",
            "assert build_audit_tag(55, 'logout') == '55:LOGOUT'",
            "assert build_audit_tag(9, 'edit') == '9:EDIT'",
        ),
        regression_tests="assert build_audit_tag(0, 'ping') == '0:PING'",
        renames=(
            {"build_audit_tag": "format_audit_id", "action": "event", "clean_action": "norm_event"},
            {"build_audit_tag": "make_log_label", "action": "verb"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_04",
        split="train",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def weighted_dot(values, weights):\n"
            "    total = 0.0\n"
            "    for v, w in zip(values, weights):\n"
            "        total += v * w\n"
            "    return round(total, 3)\n"
        ),
        fixed_line="    for v, w in zip(values, weights):",
        buggy_line="    for v, w in zip(values, weigths):",
        explanation="Identifier `weigths` misspells parameter `weights`; correct to `weights`.",
        trigger_tests=(
            "assert weighted_dot([2, 3], [0.5, 1.5]) == 5.5",
            "assert weighted_dot([1, 4], [2, 3]) == 14.0",
            "assert weighted_dot([5], [0.2]) == 1.0",
            "assert weighted_dot([10, 0], [0.5, 9.0]) == 5.0",
        ),
        regression_tests="assert weighted_dot([], []) == 0.0",
        renames=(
            {"weighted_dot": "inner_product", "values": "xs", "total": "acc"},
            {"weighted_dot": "dot_score", "values": "feats"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_05",
        split="train",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def sanitize_slug(title):\n"
            "    lowered = title.strip().lower()\n"
            "    return '-'.join(lowered.split())\n"
        ),
        fixed_line="    return '-'.join(lowered.split())",
        buggy_line="    return '-'.join(lowred.split())",
        explanation="Identifier `lowred` misspells local variable `lowered`; fix spelling to `lowered`.",
        trigger_tests=(
            "assert sanitize_slug(' Hello World ') == 'hello-world'",
            "assert sanitize_slug('Fast API') == 'fast-api'",
            "assert sanitize_slug('One') == 'one'",
            "assert sanitize_slug('  A  B  C ') == 'a-b-c'",
        ),
        regression_tests="assert sanitize_slug('') == ''",
        renames=(
            {"sanitize_slug": "make_url_slug", "title": "heading"},
            {"sanitize_slug": "slugify_text", "title": "raw"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_06",
        split="val",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def clamp_temperature(celsius, min_val, max_val):\n"
            "    clipped = max(min_val, min(celsius, max_val))\n"
            "    return round(clipped, 1)\n"
        ),
        fixed_line="    clipped = max(min_val, min(celsius, max_val))",
        buggy_line="    clipped = max(min_val, min(celcius, max_val))",
        explanation="Identifier `celcius` misspells parameter `celsius`; rename to `celsius`.",
        trigger_tests=(
            "assert clamp_temperature(25.5, 0.0, 100.0) == 25.5",
            "assert clamp_temperature(-10.0, 0.0, 50.0) == 0.0",
            "assert clamp_temperature(120.0, 0.0, 100.0) == 100.0",
        ),
        regression_tests="assert clamp_temperature(10.0, 10.0, 10.0) == 10.0",
        renames=(
            {"clamp_temperature": "bound_temp_c", "min_val": "lo", "max_val": "hi"},
            {"clamp_temperature": "limit_reading", "clipped": "bounded"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_07",
        split="test",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def filter_by_prefix(entries, prefix):\n"
            "    matched = [e for e in entries if e.startswith(prefix)]\n"
            "    return sorted(matched)\n"
        ),
        fixed_line="    matched = [e for e in entries if e.startswith(prefix)]",
        buggy_line="    matched = [e for e in entries if e.startswith(perfix)]",
        explanation="Identifier `perfix` misspells parameter `prefix`; fix spelling to `prefix`.",
        trigger_tests=(
            "assert filter_by_prefix(['app_1', 'db_1', 'app_2'], 'app_') == ['app_1', 'app_2']",
            "assert filter_by_prefix(['x', 'y'], 'z') == []",
            "assert filter_by_prefix(['pre_b', 'pre_a'], 'pre_') == ['pre_a', 'pre_b']",
        ),
        regression_tests="assert filter_by_prefix([], 'a') == []",
        renames=(
            {"filter_by_prefix": "select_prefixed", "entries": "names", "matched": "hits"},
            {"filter_by_prefix": "keep_starting_with", "entries": "items"},
        ),
    ),
    FamilySpec(
        family_id="name_typo_08",
        split="test",
        exception_type="NameError",
        root_cause="typo_identifier",
        clean_code=(
            "def elapsed_minutes(start_sec, end_sec):\n"
            "    duration_sec = max(0, end_sec - start_sec)\n"
            "    return round(duration_sec / 60.0, 2)\n"
        ),
        fixed_line="    return round(duration_sec / 60.0, 2)",
        buggy_line="    return round(duraton_sec / 60.0, 2)",
        explanation="Identifier `duraton_sec` misspells local variable `duration_sec`; correct to `duration_sec`.",
        trigger_tests=(
            "assert elapsed_minutes(0, 120) == 2.0",
            "assert elapsed_minutes(30, 120) == 1.5",
            "assert elapsed_minutes(100, 100) == 0.0",
        ),
        regression_tests="assert elapsed_minutes(200, 100) == 0.0",
        renames=(
            {"elapsed_minutes": "span_in_minutes", "start_sec": "t0", "end_sec": "t1"},
            {"elapsed_minutes": "minutes_between", "start_sec": "begin", "end_sec": "finish"},
        ),
    ),

    # =========================================================================
    # NameError -> undefined_variable_in_scope (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="name_undef_01",
        split="train",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "import math\n"
            "\n"
            "def ceil_batches(num_items, batch_size):\n"
            "    return math.ceil(num_items / batch_size)\n"
        ),
        fixed_line="import math",
        buggy_line="import sys",
        explanation="Module `math` is used for math.ceil but was never imported; import `math` at top of module.",
        trigger_tests=(
            "assert ceil_batches(10, 3) == 4",
            "assert ceil_batches(9, 3) == 3",
            "assert ceil_batches(1, 4) == 1",
            "assert ceil_batches(25, 8) == 4",
        ),
        regression_tests="assert ceil_batches(0, 5) == 0",
        renames=(
            {"ceil_batches": "calc_batch_count", "num_items": "total", "batch_size": "chunk"},
            {"ceil_batches": "num_chunks_ceil", "num_items": "n"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_02",
        split="train",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "import json\n"
            "\n"
            "def serialize_record(record):\n"
            "    return json.dumps(record, sort_keys=True)\n"
        ),
        fixed_line="import json",
        buggy_line="import os",
        explanation="Module `json` is referenced by json.dumps without being imported; replace the unused import with `import json`.",
        trigger_tests=(
            "assert serialize_record({'b': 1, 'a': 2}) == '{\"a\": 2, \"b\": 1}'",
            "assert serialize_record({'k': 'v'}) == '{\"k\": \"v\"}'",
            "assert serialize_record({'x': 10}) == '{\"x\": 10}'",
            "assert serialize_record({}) == '{}'",
        ),
        regression_tests="assert serialize_record({'z': True}) == '{\"z\": true}'",
        renames=(
            {"serialize_record": "encode_canonical_json", "record": "payload"},
            {"serialize_record": "to_sorted_json", "record": "obj"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_03",
        split="train",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "def count_non_empty(items):\n"
            "    valid = [x for x in items if x]\n"
            "    return len(valid)\n"
        ),
        fixed_line="    return len(valid)",
        buggy_line="    return size(valid)",
        explanation="Function `size` is not defined in Python builtins; use built-in `len(valid)`.",
        trigger_tests=(
            "assert count_non_empty(['a', '', 'b']) == 2",
            "assert count_non_empty([0, 1, 2]) == 2",
            "assert count_non_empty([None, 'ok']) == 1",
            "assert count_non_empty([]) == 0",
        ),
        regression_tests="assert count_non_empty(['x', 'y', 'z']) == 3",
        renames=(
            {"count_non_empty": "num_truthy", "items": "entries", "valid": "kept"},
            {"count_non_empty": "tally_present", "items": "vals"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_04",
        split="train",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "def format_flag(enabled):\n"
            "    return 'ON' if enabled is True else 'OFF'\n"
        ),
        fixed_line="    return 'ON' if enabled is True else 'OFF'",
        buggy_line="    return 'ON' if enabled is true else 'OFF'",
        explanation="Lowercase `true` is undefined in Python; use the boolean constant `True`.",
        trigger_tests=(
            "assert format_flag(True) == 'ON'",
            "assert format_flag(False) == 'OFF'",
            "assert format_flag(None) == 'OFF'",
            "assert format_flag(0) == 'OFF'",
        ),
        regression_tests="assert format_flag(1 == 1) == 'ON'",
        renames=(
            {"format_flag": "switch_label", "enabled": "active"},
            {"format_flag": "render_toggle", "enabled": "flag"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_05",
        split="train",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "def default_if_missing(value, fallback):\n"
            "    return fallback if value is None else value\n"
        ),
        fixed_line="    return fallback if value is None else value",
        buggy_line="    return fallback if value is null else value",
        explanation="Identifier `null` is undefined in Python; check against `None` instead.",
        trigger_tests=(
            "assert default_if_missing(None, 'N/A') == 'N/A'",
            "assert default_if_missing('ok', 'N/A') == 'ok'",
            "assert default_if_missing(0, 5) == 0",
            "assert default_if_missing(None, 42) == 42",
        ),
        regression_tests="assert default_if_missing('', 'x') == ''",
        renames=(
            {"default_if_missing": "coalesce_value", "value": "val", "fallback": "default"},
            {"default_if_missing": "fill_none", "value": "item"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_06",
        split="val",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "import re\n"
            "\n"
            "def extract_digits(raw):\n"
            "    return ''.join(re.findall(r'\\d+', raw))\n"
        ),
        fixed_line="import re",
        buggy_line="import string",
        explanation="Module `re` is used in re.findall but was not imported; import `re`.",
        trigger_tests=(
            "assert extract_digits('v1.2.3') == '123'",
            "assert extract_digits('ID-409') == '409'",
            "assert extract_digits('abc') == ''",
        ),
        regression_tests="assert extract_digits('2026-12') == '202612'",
        renames=(
            {"extract_digits": "keep_numbers", "raw": "text"},
            {"extract_digits": "digits_only", "raw": "src"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_07",
        split="test",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "def absolute_gap(a, b):\n"
            "    return abs(a - b)\n"
        ),
        fixed_line="    return abs(a - b)",
        buggy_line="    return fabs(a - b)",
        explanation="Name `fabs` is not imported into scope; use Python built-in `abs(a - b)`.",
        trigger_tests=(
            "assert absolute_gap(10, 3) == 7",
            "assert absolute_gap(2, 9) == 7",
            "assert absolute_gap(-4, 4) == 8",
        ),
        regression_tests="assert absolute_gap(5, 5) == 0",
        renames=(
            {"absolute_gap": "distance_1d", "a": "x", "b": "y"},
            {"absolute_gap": "delta_magnitude", "a": "left", "b": "right"},
        ),
    ),
    FamilySpec(
        family_id="name_undef_08",
        split="test",
        exception_type="NameError",
        root_cause="undefined_variable_in_scope",
        clean_code=(
            "def build_pair_list(keys, vals):\n"
            "    return list(zip(keys, vals))\n"
        ),
        fixed_line="    return list(zip(keys, vals))",
        buggy_line="    return array(zip(keys, vals))",
        explanation="Name `array` is not defined in scope; convert the zip iterator with built-in `list(...)`.",
        trigger_tests=(
            "assert build_pair_list(['a', 'b'], [1, 2]) == [('a', 1), ('b', 2)]",
            "assert build_pair_list([1], ['x']) == [(1, 'x')]",
            "assert build_pair_list([], []) == []",
        ),
        regression_tests="assert build_pair_list(['k'], [9]) == [('k', 9)]",
        renames=(
            {"build_pair_list": "pair_sequences", "keys": "left", "vals": "right"},
            {"build_pair_list": "zip_entries", "keys": "names", "vals": "scores"},
        ),
    ),
]
