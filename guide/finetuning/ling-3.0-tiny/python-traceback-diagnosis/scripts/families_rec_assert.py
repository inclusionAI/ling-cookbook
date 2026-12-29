#!/usr/bin/env python3
"""32 distinct Python program families for RecursionError (16) and AssertionError (16)."""

from __future__ import annotations

from scripts.family_schema import FamilySpec

REC_ASSERT_FAMILIES: list[FamilySpec] = [
    # =========================================================================
    # RecursionError -> missing_base_case (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="rec_base_01",
        split="train",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def sum_down_to_zero(n):\n"
            "    if n <= 0:\n"
            "        return 0\n"
            "    return n + sum_down_to_zero(n - 1)\n"
        ),
        fixed_line="    if n <= 0:",
        buggy_line="    if n == 0:",
        explanation="Using `n == 0` misses negative inputs and recurses infinitely; broaden base case to `if n <= 0:`.",
        trigger_tests=(
            "assert sum_down_to_zero(-1) == 0",
            "assert sum_down_to_zero(-5) == 0",
            "assert sum_down_to_zero(-2) == 0",
            "assert sum_down_to_zero(-10) == 0",
        ),
        regression_tests=(
            "assert sum_down_to_zero(4) == 10\n"
            "assert sum_down_to_zero(0) == 0"
        ),
        renames=(
            {"sum_down_to_zero": "triangular_sum", "n": "num"},
            {"sum_down_to_zero": "rec_countdown_total", "n": "val"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_02",
        split="train",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def sum_step_two(n):\n"
            "    if n <= 0:\n"
            "        return 0\n"
            "    return n + sum_step_two(n - 2)\n"
        ),
        fixed_line="    if n <= 0:",
        buggy_line="    if n == 0:",
        explanation="Decrementing odd n by 2 skips 0 and recurses forever under `n == 0`; change base case to `if n <= 0:`.",
        trigger_tests=(
            "assert sum_step_two(5) == 9",
            "assert sum_step_two(7) == 16",
            "assert sum_step_two(3) == 4",
            "assert sum_step_two(1) == 1",
        ),
        regression_tests=(
            "assert sum_step_two(6) == 12\n"
            "assert sum_step_two(0) == 0"
        ),
        renames=(
            {"sum_step_two": "stride_two_sum", "n": "top"},
            {"sum_step_two": "parity_sum_rec", "n": "k"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_03",
        split="train",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def factorial_nonneg(n):\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial_nonneg(n - 1)\n"
        ),
        fixed_line="    if n <= 1:",
        buggy_line="    if n == 1:",
        explanation="Base case `n == 1` misses n == 0 and negative inputs, causing RecursionError; use `if n <= 1:`.",
        trigger_tests=(
            "assert factorial_nonneg(0) == 1",
            "assert factorial_nonneg(-1) == 1",
            "assert factorial_nonneg(-3) == 1",
            "assert factorial_nonneg(0) == 1 and factorial_nonneg(4) == 24",
        ),
        regression_tests="assert factorial_nonneg(5) == 120",
        renames=(
            {"factorial_nonneg": "safe_factorial", "n": "k"},
            {"factorial_nonneg": "fact_rec", "n": "num"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_04",
        split="train",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def compound_growth(amount, years):\n"
            "    if years <= 0:\n"
            "        return round(amount, 2)\n"
            "    return compound_growth(amount * 1.05, years - 1)\n"
        ),
        fixed_line="    if years <= 0:",
        buggy_line="    if years == 0:",
        explanation="Base case `years == 0` misses negative year counts and recurses infinitely; guard with `if years <= 0:`.",
        trigger_tests=(
            "assert compound_growth(100.0, -1) == 100.0",
            "assert compound_growth(250.0, -3) == 250.0",
            "assert compound_growth(50.5, -2) == 50.5",
            "assert compound_growth(10.0, -5) == 10.0",
        ),
        regression_tests=(
            "assert compound_growth(100.0, 2) == 110.25\n"
            "assert compound_growth(100.0, 0) == 100.0"
        ),
        renames=(
            {"compound_growth": "grow_principal", "amount": "principal", "years": "periods"},
            {"compound_growth": "accrue_interest_rec", "amount": "balance", "years": "steps"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_05",
        split="train",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def count_halvings(n):\n"
            "    if n <= 1:\n"
            "        return 0\n"
            "    return 1 + count_halvings(n // 2)\n"
        ),
        fixed_line="    if n <= 1:",
        buggy_line="    if n == 1:",
        explanation="When n is 0, `0 // 2` stays 0 forever under `n == 1`; change termination guard to `if n <= 1:`.",
        trigger_tests=(
            "assert count_halvings(0) == 0",
            "assert count_halvings(-4) == 0",
            "assert count_halvings(-1) == 0",
            "assert count_halvings(0) == 0 and count_halvings(8) == 3",
        ),
        regression_tests="assert count_halvings(16) == 4",
        renames=(
            {"count_halvings": "floor_log2_rec", "n": "val"},
            {"count_halvings": "bit_shifts_needed", "n": "num"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_06",
        split="val",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def sum_stride_down(limit, step):\n"
            "    if limit <= 0:\n"
            "        return 0\n"
            "    nxt = limit - step\n"
            "    return limit + sum_stride_down(nxt, step)\n"
        ),
        fixed_line="    if limit <= 0:",
        buggy_line="    if limit == 0:",
        explanation="Subtracting step when limit is not divisible by step skips 0 under `limit == 0`; broaden base case to `if limit <= 0:`.",
        trigger_tests=(
            "assert sum_stride_down(7, 3) == 12",
            "assert sum_stride_down(10, 4) == 18",
            "assert sum_stride_down(5, 2) == 9",
        ),
        regression_tests="assert sum_stride_down(6, 3) == 9",
        renames=(
            {"sum_stride_down": "dec_step_sum", "limit": "start", "nxt": "rem"},
            {"sum_stride_down": "hop_sum_rec", "step": "stride"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_07",
        split="test",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def power_pos(base, exp):\n"
            "    if exp <= 0:\n"
            "        return 1\n"
            "    return base * power_pos(base, exp - 1)\n"
        ),
        fixed_line="    if exp <= 0:",
        buggy_line="    if exp == 0:",
        explanation="Negative exp bypasses `exp == 0` and recurses indefinitely; guard with `if exp <= 0:`.",
        trigger_tests=(
            "assert power_pos(2, -1) == 1",
            "assert power_pos(5, -3) == 1",
            "assert power_pos(3, -2) == 1",
        ),
        regression_tests=(
            "assert power_pos(2, 4) == 16\n"
            "assert power_pos(7, 0) == 1"
        ),
        renames=(
            {"power_pos": "int_pow_rec", "base": "b", "exp": "e"},
            {"power_pos": "raise_nonneg", "exp": "power"},
        ),
    ),
    FamilySpec(
        family_id="rec_base_08",
        split="test",
        exception_type="RecursionError",
        root_cause="missing_base_case",
        clean_code=(
            "def fib_nonneg(n):\n"
            "    if n <= 1:\n"
            "        return max(0, n)\n"
            "    return fib_nonneg(n - 1) + fib_nonneg(n - 2)\n"
        ),
        fixed_line="    if n <= 1:",
        buggy_line="    if n == 1:",
        explanation="Checking only `n == 1` lets `fib_nonneg(0)` recurse into negative arguments indefinitely; guard with `if n <= 1:`.",
        trigger_tests=(
            "assert fib_nonneg(0) == 0",
            "assert fib_nonneg(2) == 1",
            "assert fib_nonneg(5) == 5",
        ),
        regression_tests=(
            "assert fib_nonneg(1) == 1\n"
            "assert fib_nonneg(6) == 8"
        ),
        renames=(
            {"fib_nonneg": "fibonacci_rec", "n": "idx"},
            {"fib_nonneg": "compute_fib", "n": "k"},
        ),
    ),

    # =========================================================================
    # RecursionError -> non_converging_recursive_step (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="rec_step_01",
        split="train",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def sum_list_rec(nums):\n"
            "    if not nums:\n"
            "        return 0\n"
            "    return nums[0] + sum_list_rec(nums[1:])\n"
        ),
        fixed_line="    return nums[0] + sum_list_rec(nums[1:])",
        buggy_line="    return nums[0] + sum_list_rec(nums[0:])",
        explanation="Passing `nums[0:]` does not shrink the list toward the empty base case; slice `nums[1:]`.",
        trigger_tests=(
            "assert sum_list_rec([1, 2, 3]) == 6",
            "assert sum_list_rec([10]) == 10",
            "assert sum_list_rec([4, 5]) == 9",
            "assert sum_list_rec([2, 2, 2, 2]) == 8",
        ),
        regression_tests="assert sum_list_rec([]) == 0",
        renames=(
            {"sum_list_rec": "recursive_total", "nums": "vals"},
            {"sum_list_rec": "add_elements_rec", "nums": "seq"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_02",
        split="train",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def count_char_rec(text, ch):\n"
            "    if not text:\n"
            "        return 0\n"
            "    hit = 1 if text[0] == ch else 0\n"
            "    return hit + count_char_rec(text[1:], ch)\n"
        ),
        fixed_line="    return hit + count_char_rec(text[1:], ch)",
        buggy_line="    return hit + count_char_rec(text, ch)",
        explanation="Recursing with unchanged `text` never shrinks the string; pass `text[1:]`.",
        trigger_tests=(
            "assert count_char_rec('banana', 'a') == 3",
            "assert count_char_rec('hello', 'l') == 2",
            "assert count_char_rec('xyz', 'a') == 0",
            "assert count_char_rec('aaa', 'a') == 3",
        ),
        regression_tests="assert count_char_rec('', 'a') == 0",
        renames=(
            {"count_char_rec": "tally_letter_rec", "text": "s", "ch": "target"},
            {"count_char_rec": "occurrences_rec", "hit": "inc"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_03",
        split="train",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def digit_sum_rec(n):\n"
            "    n = abs(n)\n"
            "    if n < 10:\n"
            "        return n\n"
            "    return (n % 10) + digit_sum_rec(n // 10)\n"
        ),
        fixed_line="    return (n % 10) + digit_sum_rec(n // 10)",
        buggy_line="    return (n % 10) + digit_sum_rec(n)",
        explanation="Calling digit_sum_rec(n) without dropping the last digit never converges; divide via `n // 10`.",
        trigger_tests=(
            "assert digit_sum_rec(123) == 6",
            "assert digit_sum_rec(99) == 18",
            "assert digit_sum_rec(4050) == 9",
            "assert digit_sum_rec(-82) == 10",
        ),
        regression_tests="assert digit_sum_rec(7) == 7",
        renames=(
            {"digit_sum_rec": "sum_base10_digits", "n": "num"},
            {"digit_sum_rec": "rec_digits_total", "n": "val"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_04",
        split="train",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def gcd_rec(a, b):\n"
            "    if b == 0:\n"
            "        return abs(a)\n"
            "    return gcd_rec(b, a % b)\n"
        ),
        fixed_line="    return gcd_rec(b, a % b)",
        buggy_line="    return gcd_rec(a, b)",
        explanation="Calling gcd_rec(a, b) with identical arguments never reduces b toward 0; recurse with `gcd_rec(b, a % b)`.",
        trigger_tests=(
            "assert gcd_rec(12, 8) == 4",
            "assert gcd_rec(21, 14) == 7",
            "assert gcd_rec(100, 25) == 25",
            "assert gcd_rec(17, 5) == 1",
        ),
        regression_tests="assert gcd_rec(9, 0) == 9",
        renames=(
            {"gcd_rec": "euclid_gcd", "a": "x", "b": "y"},
            {"gcd_rec": "greatest_divisor", "a": "m", "b": "n"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_05",
        split="train",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def reverse_text_rec(s):\n"
            "    if len(s) <= 1:\n"
            "        return s\n"
            "    return reverse_text_rec(s[1:]) + s[0]\n"
        ),
        fixed_line="    return reverse_text_rec(s[1:]) + s[0]",
        buggy_line="    return reverse_text_rec(s[:]) + s[0]",
        explanation="Slicing `s[:]` copies the full string without shortening it, causing RecursionError; pass `s[1:]`.",
        trigger_tests=(
            "assert reverse_text_rec('abc') == 'cba'",
            "assert reverse_text_rec('hello') == 'olleh'",
            "assert reverse_text_rec('xy') == 'yx'",
            "assert reverse_text_rec('1234') == '4321'",
        ),
        regression_tests="assert reverse_text_rec('a') == 'a'",
        renames=(
            {"reverse_text_rec": "flip_str_rec", "s": "word"},
            {"reverse_text_rec": "invert_string", "s": "text"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_06",
        split="val",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def count_countdown_steps(n, step):\n"
            "    if n <= 0:\n"
            "        return 0\n"
            "    return 1 + count_countdown_steps(n - step, step)\n"
        ),
        fixed_line="    return 1 + count_countdown_steps(n - step, step)",
        buggy_line="    return 1 + count_countdown_steps(n + step, step)",
        explanation="Adding `n + step` moves away from base case `n <= 0` instead of shrinking; subtract via `n - step`.",
        trigger_tests=(
            "assert count_countdown_steps(10, 3) == 4",
            "assert count_countdown_steps(6, 2) == 3",
            "assert count_countdown_steps(5, 5) == 1",
        ),
        regression_tests="assert count_countdown_steps(0, 2) == 0",
        renames=(
            {"count_countdown_steps": "steps_to_zero", "n": "start", "step": "stride"},
            {"count_countdown_steps": "dec_hops", "n": "val", "step": "delta"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_07",
        split="test",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def max_val_rec(items):\n"
            "    if len(items) == 1:\n"
            "        return items[0]\n"
            "    rest_max = max_val_rec(items[1:])\n"
            "    return items[0] if items[0] > rest_max else rest_max\n"
        ),
        fixed_line="    rest_max = max_val_rec(items[1:])",
        buggy_line="    rest_max = max_val_rec(items)",
        explanation="Recursing on full `items` never reaches len(items) == 1; advance with `items[1:]`.",
        trigger_tests=(
            "assert max_val_rec([3, 9, 2]) == 9",
            "assert max_val_rec([1, 5]) == 5",
            "assert max_val_rec([-5, -2, -8]) == -2",
        ),
        regression_tests="assert max_val_rec([42]) == 42",
        renames=(
            {"max_val_rec": "largest_rec", "items": "nums", "rest_max": "tail_max"},
            {"max_val_rec": "peak_element_rec", "items": "vals"},
        ),
    ),
    FamilySpec(
        family_id="rec_step_08",
        split="test",
        exception_type="RecursionError",
        root_cause="non_converging_recursive_step",
        clean_code=(
            "def is_palindrome_rec(word):\n"
            "    if len(word) <= 1:\n"
            "        return True\n"
            "    if word[0] != word[-1]:\n"
            "        return False\n"
            "    return is_palindrome_rec(word[1:-1])\n"
        ),
        fixed_line="    return is_palindrome_rec(word[1:-1])",
        buggy_line="    return is_palindrome_rec(word[0:])",
        explanation="Passing `word[0:]` never strips the matched ends, causing infinite recursion; slice `word[1:-1]`.",
        trigger_tests=(
            "assert is_palindrome_rec('radar') is True",
            "assert is_palindrome_rec('abba') is True",
            "assert is_palindrome_rec('level') is True",
        ),
        regression_tests=(
            "assert is_palindrome_rec('hello') is False\n"
            "assert is_palindrome_rec('a') is True"
        ),
        renames=(
            {"is_palindrome_rec": "check_mirror_rec", "word": "text"},
            {"is_palindrome_rec": "symmetric_str", "word": "s"},
        ),
    ),

    # =========================================================================
    # AssertionError -> inverted_invariant_condition (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="assert_inv_01",
        split="train",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def withdraw_balance(balance, amount):\n"
            "    remaining = balance - amount\n"
            "    assert remaining >= 0, 'balance cannot be negative'\n"
            "    return remaining\n"
        ),
        fixed_line="    assert remaining >= 0, 'balance cannot be negative'",
        buggy_line="    assert remaining < 0, 'balance cannot be negative'",
        explanation="Assertion checks `remaining < 0` instead of non-negativity invariant `remaining >= 0`; flip the comparison.",
        trigger_tests=(
            "assert withdraw_balance(100, 40) == 60",
            "assert withdraw_balance(50, 50) == 0",
            "assert withdraw_balance(200, 25) == 175",
            "assert withdraw_balance(10, 1) == 9",
        ),
        regression_tests=(
            "assert withdraw_balance(5, 0) == 5\n"
            "_raised = False\n"
            "try:\n"
            "    withdraw_balance(10, 50)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"withdraw_balance": "debit_funds", "remaining": "after", "amount": "debit"},
            {"withdraw_balance": "deduct_credit", "balance": "credit"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_02",
        split="train",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def validate_interval(low, high):\n"
            "    assert low <= high, 'low must not exceed high'\n"
            "    return high - low\n"
        ),
        fixed_line="    assert low <= high, 'low must not exceed high'",
        buggy_line="    assert low > high, 'low must not exceed high'",
        explanation="Interval assertion is inverted (`low > high`); enforce the valid invariant `low <= high`.",
        trigger_tests=(
            "assert validate_interval(2, 10) == 8",
            "assert validate_interval(0, 5) == 5",
            "assert validate_interval(7, 7) == 0",
            "assert validate_interval(-3, 4) == 7",
        ),
        regression_tests=(
            "assert validate_interval(1, 2) == 1\n"
            "_raised = False\n"
            "try:\n"
            "    validate_interval(10, 2)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"validate_interval": "span_length", "low": "start", "high": "end"},
            {"validate_interval": "checked_range_width", "low": "lo", "high": "hi"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_03",
        split="train",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "ALLOWED_ROLES = {'admin', 'editor', 'viewer'}\n"
            "\n"
            "def assign_role(user, role):\n"
            "    assert role in ALLOWED_ROLES, 'unknown role'\n"
            "    return f'{user}:{role}'\n"
        ),
        fixed_line="    assert role in ALLOWED_ROLES, 'unknown role'",
        buggy_line="    assert role not in ALLOWED_ROLES, 'unknown role'",
        explanation="Membership invariant is negated (`role not in ALLOWED_ROLES`); change to `assert role in ALLOWED_ROLES`.",
        trigger_tests=(
            "assert assign_role('alice', 'admin') == 'alice:admin'",
            "assert assign_role('bob', 'editor') == 'bob:editor'",
            "assert assign_role('lin', 'viewer') == 'lin:viewer'",
            "assert assign_role('zoe', 'admin') == 'zoe:admin'",
        ),
        regression_tests=(
            "assert 'viewer' in ALLOWED_ROLES\n"
            "_raised = False\n"
            "try:\n"
            "    assign_role('eve', 'root')\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"assign_role": "grant_role", "user": "member"},
            {"assign_role": "bind_user_role", "user": "account"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_04",
        split="train",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def scale_vector(values, factor):\n"
            "    assert factor >= 0, 'factor must be non-negative'\n"
            "    scaled = [v * factor for v in values]\n"
            "    return scaled\n"
        ),
        fixed_line="    assert factor >= 0, 'factor must be non-negative'",
        buggy_line="    assert factor < 0, 'factor must be non-negative'",
        explanation="Precondition asserts `factor < 0` instead of non-negativity invariant `factor >= 0`; flip to `>=`.",
        trigger_tests=(
            "assert scale_vector([1, 2, 3], 2) == [2, 4, 6]",
            "assert scale_vector([5], 3) == [15]",
            "assert scale_vector([], 4) == []",
            "assert scale_vector([0, -1], 5) == [0, -5]",
        ),
        regression_tests=(
            "assert scale_vector([2, 4], 0.5) == [1.0, 2.0]\n"
            "_raised = False\n"
            "try:\n"
            "    scale_vector([1, 2], -2)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"scale_vector": "multiply_series", "values": "vec", "scaled": "out"},
            {"scale_vector": "gain_list", "factor": "k"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_05",
        split="train",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def dedup_preserve_order(items, max_unique):\n"
            "    out = []\n"
            "    for x in items:\n"
            "        if x not in out:\n"
            "            out.append(x)\n"
            "    assert len(out) <= max_unique, 'exceeded max unique count'\n"
            "    return out\n"
        ),
        fixed_line="    assert len(out) <= max_unique, 'exceeded max unique count'",
        buggy_line="    assert len(out) > max_unique, 'exceeded max unique count'",
        explanation="Capacity assertion is inverted (`len(out) > max_unique`); enforce `assert len(out) <= max_unique`.",
        trigger_tests=(
            "assert dedup_preserve_order([1, 2, 1, 3], 5) == [1, 2, 3]",
            "assert dedup_preserve_order(['a', 'a'], 2) == ['a']",
            "assert dedup_preserve_order([5, 6], 2) == [5, 6]",
            "assert dedup_preserve_order([], 1) == []",
        ),
        regression_tests=(
            "assert dedup_preserve_order([3, 2, 3], 3) == [3, 2]\n"
            "_raised = False\n"
            "try:\n"
            "    dedup_preserve_order([1, 2, 3], 2)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"dedup_preserve_order": "unique_ordered", "items": "seq", "out": "uniq"},
            {"dedup_preserve_order": "remove_dups", "items": "vals", "max_unique": "cap"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_06",
        split="val",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def split_into_halves(total):\n"
            "    assert total >= 0, 'total must be non-negative'\n"
            "    left = total // 2\n"
            "    right = total - left\n"
            "    return left, right\n"
        ),
        fixed_line="    assert total >= 0, 'total must be non-negative'",
        buggy_line="    assert total < 0, 'total must be non-negative'",
        explanation="Non-negativity assertion is inverted (`total < 0`); fix invariant to `assert total >= 0`.",
        trigger_tests=(
            "assert split_into_halves(10) == (5, 5)",
            "assert split_into_halves(7) == (3, 4)",
            "assert split_into_halves(0) == (0, 0)",
        ),
        regression_tests=(
            "assert split_into_halves(1) == (0, 1)\n"
            "_raised = False\n"
            "try:\n"
            "    split_into_halves(-3)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"split_into_halves": "bisect_integer", "left": "first", "right": "second"},
            {"split_into_halves": "halve_count", "total": "amount"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_07",
        split="test",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def add_nonneg_bonus(base, bonus):\n"
            "    total = base + bonus\n"
            "    assert total >= base, 'bonus must not reduce base'\n"
            "    return total\n"
        ),
        fixed_line="    assert total >= base, 'bonus must not reduce base'",
        buggy_line="    assert total < base, 'bonus must not reduce base'",
        explanation="Assertion checks inverted condition `total < base`; fix invariant to `assert total >= base`.",
        trigger_tests=(
            "assert add_nonneg_bonus(100, 15) == 115",
            "assert add_nonneg_bonus(50, 0) == 50",
            "assert add_nonneg_bonus(20, 5) == 25",
        ),
        regression_tests=(
            "assert add_nonneg_bonus(0, 10) == 10\n"
            "_raised = False\n"
            "try:\n"
            "    add_nonneg_bonus(50, -10)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"add_nonneg_bonus": "apply_reward", "base": "salary", "bonus": "reward"},
            {"add_nonneg_bonus": "boost_score", "total": "final"},
        ),
    ),
    FamilySpec(
        family_id="assert_inv_08",
        split="test",
        exception_type="AssertionError",
        root_cause="inverted_invariant_condition",
        clean_code=(
            "def sort_nonneg_prices(nums):\n"
            "    ordered = sorted(nums)\n"
            "    if ordered:\n"
            "        assert ordered[0] >= 0, 'prices must be non-negative'\n"
            "    return ordered\n"
        ),
        fixed_line="        assert ordered[0] >= 0, 'prices must be non-negative'",
        buggy_line="        assert ordered[0] < 0, 'prices must be non-negative'",
        explanation="Non-negative price invariant is inverted (`ordered[0] < 0`); change to `ordered[0] >= 0`.",
        trigger_tests=(
            "assert sort_nonneg_prices([3, 1, 2]) == [1, 2, 3]",
            "assert sort_nonneg_prices([5, 5]) == [5, 5]",
            "assert sort_nonneg_prices([9, 0, 4]) == [0, 4, 9]",
        ),
        regression_tests=(
            "assert sort_nonneg_prices([7]) == [7]\n"
            "_raised = False\n"
            "try:\n"
            "    sort_nonneg_prices([5, -1, 3])\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"sort_nonneg_prices": "order_valid_prices", "nums": "vals", "ordered": "res"},
            {"sort_nonneg_prices": "checked_price_sort", "nums": "arr"},
        ),
    ),

    # =========================================================================
    # AssertionError -> incorrect_boundary_assertion (5 train, 1 val, 2 test)
    # =========================================================================
    FamilySpec(
        family_id="assert_bnd_01",
        split="train",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def record_exam_score(score):\n"
            "    assert 0 <= score <= 100, 'score must be in [0, 100]'\n"
            "    return 'PASS' if score >= 60 else 'FAIL'\n"
        ),
        fixed_line="    assert 0 <= score <= 100, 'score must be in [0, 100]'",
        buggy_line="    assert 0 < score < 100, 'score must be in [0, 100]'",
        explanation="Strict bounds `0 < score < 100` reject valid boundary scores 0 and 100; use inclusive `0 <= score <= 100`.",
        trigger_tests=(
            "assert record_exam_score(100) == 'PASS'",
            "assert record_exam_score(0) == 'FAIL'",
            "assert record_exam_score(100) == 'PASS' and record_exam_score(75) == 'PASS'",
            "assert record_exam_score(0) == 'FAIL' and record_exam_score(59) == 'FAIL'",
        ),
        regression_tests=(
            "assert record_exam_score(60) == 'PASS'\n"
            "_raised = False\n"
            "try:\n"
            "    record_exam_score(105)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"record_exam_score": "grade_score", "score": "marks"},
            {"record_exam_score": "evaluate_grade", "score": "pts"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_02",
        split="train",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def process_nonempty_batch(batch):\n"
            "    assert len(batch) >= 1, 'batch must contain at least 1 item'\n"
            "    return sum(batch)\n"
        ),
        fixed_line="    assert len(batch) >= 1, 'batch must contain at least 1 item'",
        buggy_line="    assert len(batch) > 1, 'batch must contain at least 1 item'",
        explanation="Strict check `len(batch) > 1` rejects valid single-item batches; change to `len(batch) >= 1`.",
        trigger_tests=(
            "assert process_nonempty_batch([42]) == 42",
            "assert process_nonempty_batch([0]) == 0",
            "assert process_nonempty_batch([7]) == 7",
            "assert process_nonempty_batch([99]) == 99",
        ),
        regression_tests=(
            "assert process_nonempty_batch([1, 2, 3]) == 6\n"
            "_raised = False\n"
            "try:\n"
            "    process_nonempty_batch([])\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"process_nonempty_batch": "sum_valid_batch", "batch": "items"},
            {"process_nonempty_batch": "reduce_chunk", "batch": "chunk"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_03",
        split="train",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def format_probability(prob):\n"
            "    assert 0.0 <= prob <= 1.0, 'probability must be in [0, 1]'\n"
            "    return f'{prob * 100:.1f}%'\n"
        ),
        fixed_line="    assert 0.0 <= prob <= 1.0, 'probability must be in [0, 1]'",
        buggy_line="    assert 0.0 <= prob < 1.0, 'probability must be in [0, 1]'",
        explanation="Strict upper bound `prob < 1.0` rejects valid probability 1.0; use inclusive `0.0 <= prob <= 1.0`.",
        trigger_tests=(
            "assert format_probability(1.0) == '100.0%'",
            "assert format_probability(1.0) == '100.0%' and format_probability(0.0) == '0.0%'",
            "assert format_probability(1.0) == '100.0%' and format_probability(0.5) == '50.0%'",
            "assert format_probability(1) == '100.0%'",
        ),
        regression_tests=(
            "assert format_probability(0.25) == '25.0%'\n"
            "_raised = False\n"
            "try:\n"
            "    format_probability(1.2)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"format_probability": "render_prob_pct", "prob": "p"},
            {"format_probability": "display_likelihood", "prob": "ratio"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_04",
        split="train",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def configure_retries(retries):\n"
            "    assert retries >= 0, 'retries must be non-negative'\n"
            "    return retries + 1\n"
        ),
        fixed_line="    assert retries >= 0, 'retries must be non-negative'",
        buggy_line="    assert retries > 0, 'retries must be non-negative'",
        explanation="Using `retries > 0` rejects 0 retries (1 total attempt); allow zero via `assert retries >= 0`.",
        trigger_tests=(
            "assert configure_retries(0) == 1",
            "assert configure_retries(0) == 1 and configure_retries(2) == 3",
            "assert configure_retries(0) == 1 and configure_retries(5) == 6",
            "assert configure_retries(0) == 1 and configure_retries(1) == 2",
        ),
        regression_tests=(
            "assert configure_retries(3) == 4\n"
            "_raised = False\n"
            "try:\n"
            "    configure_retries(-1)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"configure_retries": "total_attempts", "retries": "max_retries"},
            {"configure_retries": "attempt_budget", "retries": "retry_cnt"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_05",
        split="train",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def validate_pin(pin):\n"
            "    assert 4 <= len(pin) <= 6, 'PIN length must be 4 to 6'\n"
            "    return pin.isdigit()\n"
        ),
        fixed_line="    assert 4 <= len(pin) <= 6, 'PIN length must be 4 to 6'",
        buggy_line="    assert 4 <= len(pin) < 6, 'PIN length must be 4 to 6'",
        explanation="Exclusive bound `< 6` rejects valid 6-digit PINs; change to inclusive `4 <= len(pin) <= 6`.",
        trigger_tests=(
            "assert validate_pin('123456') is True",
            "assert validate_pin('000000') is True",
            "assert validate_pin('987654') is True",
            "assert validate_pin('12ab56') is False",
        ),
        regression_tests=(
            "assert validate_pin('1234') is True\n"
            "_raised = False\n"
            "try:\n"
            "    validate_pin('1234567')\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"validate_pin": "check_passcode", "pin": "code"},
            {"validate_pin": "verify_pin_str", "pin": "digits"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_06",
        split="val",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def apply_capped_discount(price, rate):\n"
            "    assert 0.0 <= rate <= 0.5, 'discount rate up to 50%'\n"
            "    return round(price * (1.0 - rate), 2)\n"
        ),
        fixed_line="    assert 0.0 <= rate <= 0.5, 'discount rate up to 50%'",
        buggy_line="    assert 0.0 <= rate < 0.5, 'discount rate up to 50%'",
        explanation="Strict bound `rate < 0.5` rejects the allowed maximum 50% discount; use `0.0 <= rate <= 0.5`.",
        trigger_tests=(
            "assert apply_capped_discount(100.0, 0.5) == 50.0",
            "assert apply_capped_discount(80.0, 0.5) == 40.0",
            "assert apply_capped_discount(20.0, 0.5) == 10.0",
        ),
        regression_tests=(
            "assert apply_capped_discount(100.0, 0.2) == 80.0\n"
            "_raised = False\n"
            "try:\n"
            "    apply_capped_discount(100.0, 0.8)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"apply_capped_discount": "discount_up_to_half", "price": "amount", "rate": "pct"},
            {"apply_capped_discount": "net_capped_promo", "price": "cost"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_07",
        split="test",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def verify_adult_age(age):\n"
            "    assert age >= 18, 'minimum adult age is 18'\n"
            "    return True\n"
        ),
        fixed_line="    assert age >= 18, 'minimum adult age is 18'",
        buggy_line="    assert age > 18, 'minimum adult age is 18'",
        explanation="Strict inequality `age > 18` rejects boundary age 18; fix assertion to `assert age >= 18`.",
        trigger_tests=(
            "assert verify_adult_age(18) is True",
            "assert verify_adult_age(18) is True and verify_adult_age(21) is True",
            "assert verify_adult_age(18) is True and verify_adult_age(30) is True",
        ),
        regression_tests=(
            "assert verify_adult_age(25) is True\n"
            "_raised = False\n"
            "try:\n"
            "    verify_adult_age(15)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"verify_adult_age": "check_legal_age", "age": "years"},
            {"verify_adult_age": "require_adult", "age": "user_age"},
        ),
    ),
    FamilySpec(
        family_id="assert_bnd_08",
        split="test",
        exception_type="AssertionError",
        root_cause="incorrect_boundary_assertion",
        clean_code=(
            "def accept_sensor_temp(temp_c):\n"
            "    assert -40 <= temp_c <= 85, 'operating range [-40, 85]'\n"
            "    return round(temp_c * 9 / 5 + 32, 1)\n"
        ),
        fixed_line="    assert -40 <= temp_c <= 85, 'operating range [-40, 85]'",
        buggy_line="    assert -40 < temp_c < 85, 'operating range [-40, 85]'",
        explanation="Strict bounds reject valid operating endpoints -40C and 85C; use inclusive `-40 <= temp_c <= 85`.",
        trigger_tests=(
            "assert accept_sensor_temp(-40) == -40.0",
            "assert accept_sensor_temp(85) == 185.0",
            "assert accept_sensor_temp(-40) == -40.0 and accept_sensor_temp(0) == 32.0",
        ),
        regression_tests=(
            "assert accept_sensor_temp(25) == 77.0\n"
            "_raised = False\n"
            "try:\n"
            "    accept_sensor_temp(120)\n"
            "except AssertionError:\n"
            "    _raised = True\n"
            "assert _raised"
        ),
        renames=(
            {"accept_sensor_temp": "sensor_c_to_f", "temp_c": "celsius"},
            {"accept_sensor_temp": "convert_operating_temp", "temp_c": "reading"},
        ),
    ),
]
