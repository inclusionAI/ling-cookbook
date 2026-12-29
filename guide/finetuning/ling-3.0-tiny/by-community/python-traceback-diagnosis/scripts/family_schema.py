#!/usr/bin/env python3
"""Declarative specification for clean Python program families and single-line mutations."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FamilySpec:
    """One original Python program family with a targeted single-line bug mutation.

    - `clean_code`: Valid, passing Python module (1-2 functions, realistic logic).
    - `fixed_line`: Exact single line in `clean_code` (must appear uniquely) to mutate.
    - `buggy_line`: Replacement line that introduces the exact runtime exception.
    - `explanation`: Concise 1-sentence technical explanation (<= 160 chars).
    - `trigger_tests`: List of 3+ distinct test harnesses; each triggers the bug on
      `buggy_code` (raising `exception_type`) and passes all assertions on `clean_code`.
    - `regression_tests`: Shared normal/edge-case assertions appended to every variant's
      unit test suite so degenerate patches (like `return 0` or `pass`) fail sandbox eval.
    - `renames`: Optional identifier rename variants (list of `{old_name: new_name}` dicts)
      applied cleanly via AST/token-boundary rewriting across code and tests.
    """

    family_id: str
    split: str  # "train" | "val" | "test"
    exception_type: str
    root_cause: str
    clean_code: str
    fixed_line: str
    buggy_line: str
    explanation: str
    trigger_tests: tuple[str, ...]
    regression_tests: str
    renames: tuple[dict[str, str], ...] = field(default_factory=tuple)
