"""Leak-free A1-coordinate Markdown table serialization, prompt builders, and formula extraction."""

from __future__ import annotations

import json
import re

from openpyxl.utils.cell import column_index_from_string, coordinate_to_tuple, get_column_letter

from sandbox import InputIssue, NUMERIC, excel_formula, load_table, target_parts

SYSTEM_REPAIR = (
    "You are an expert Excel formula repair assistant. "
    "Given a spreadsheet table, the user's calculation request, a target cell, and the user's current formula, "
    "output ONLY the corrected Excel formula starting with '=' that can be placed directly into the target cell. "
    "Fix both Excel runtime errors (such as #DIV/0!, #NAME?, #N/A, #VALUE!, #REF!) and silent logic errors "
    "(where the formula returns a value without error, but violates the user's intent on the table or updated values). "
    "Output ONLY the single formula starting with '=', with no explanation, no markdown, and no extra text."
)

SYSTEM_REGENERATE = (
    "You are an expert Excel formula assistant. "
    "Given a spreadsheet table, the user's calculation request, and a target cell, "
    "output ONLY a single valid Excel formula starting with '=' that satisfies the user's request and can be placed "
    "directly into the target cell. "
    "Output ONLY the single formula starting with '=', with no explanation, no markdown, and no extra text."
)

_EXCEL_RUNTIME_ERRORS = {
    "#DIV/0!", "#N/A", "#NAME?", "#NULL!", "#NUM!", "#REF!", "#VALUE!", "#CALC!", "#SPILL!",
}
_RETRY_HINTS = {
    "#NAME?": "Use standard Excel names (AVERAGE instead of AVG/AVE, SUM instead of ADD, PI() instead of PI, * instead of MULTIPLY), quote text literals, use cell ranges instead of header names, and never wrap #NAME? in IFERROR.",
    "#REF!": "Widen the lookup range to cover the return column or replace #REF! with valid cell references, and never wrap #REF! in IFERROR.",
    "#VALUE!": "Check numeric versus [text] operands, use SUMPRODUCT(r1,r2) instead of SUM(r1*r2), and use IF(ISNUMBER(...),...,...) or IFERROR(VALUE(...),0) instead of bare VALUE() on non-numeric text.",
    "#DIV/0!": 'Guard the entire division with IF(denom=0,"",num/denom) or IFERROR(num/denom,"") and never guard only the divisor.',
    "#N/A": 'Verify that the lookup key and range exist in the table and use IFERROR(...,"") only if the match is genuinely absent.',
}
_CELL_REF_RE = re.compile(r"(?<![A-Za-z0-9_])\$?([A-Za-z]{1,3})\$?([1-9]\d{0,6})(?![A-Za-z0-9_(])")
_COL_RANGE_RE = re.compile(r"(?<![A-Za-z0-9_])\$?([A-Za-z]{1,3}):\$?([A-Za-z]{1,3})(?![A-Za-z0-9_(])")


def _escape_md_cell(value) -> str:
    return str(value).replace("\r\n", "\\n").replace("\n", "\\n").replace("|", "\\|")


def _extract_formula_focus(*texts: str | None) -> tuple[set[int], set[int]]:
    rows: set[int] = set()
    cols: set[int] = set()
    for raw in texts:
        if not isinstance(raw, str) or not raw.strip():
            continue
        code = re.sub(r'"(?:[^"]|"")*"', '""', raw)
        for col_s, row_s in _CELL_REF_RE.findall(code):
            try:
                c_idx = column_index_from_string(col_s.upper())
            except ValueError:
                continue
            r_idx = int(row_s)
            if 1 <= c_idx <= 512 and 1 <= r_idx <= 10000:
                cols.add(c_idx)
                rows.add(r_idx)
        for c1_s, c2_s in _COL_RANGE_RE.findall(code):
            try:
                c1, c2 = column_index_from_string(c1_s.upper()), column_index_from_string(c2_s.upper())
            except ValueError:
                continue
            lo, hi = min(c1, c2), max(c1, c2)
            if 1 <= lo and hi <= 512 and (hi - lo) <= 20:
                cols.update(range(lo, hi + 1))
    return rows, cols


def _select_rows(max_r: int, max_rows: int, focus_rows: set[int] | None) -> list[int | None]:
    max_rows = max(2, max_rows)
    if max_r <= max_rows:
        return list(range(1, max_r + 1))
    valid_focus = sorted(r for r in (focus_rows or ()) if 1 <= r <= max_r)
    if not valid_focus:
        tail = min(10, max(1, max_rows // 4))
        head = max(1, max_rows - tail)
        return list(range(1, head + 1)) + [None] + list(range(max_r - tail + 1, max_r + 1))
    kept: set[int] = {1}
    budget = max(1, max_rows // 2)
    for dist in (0, 1, 2):
        for r in valid_focus:
            for nr in ((r,) if dist == 0 else (r - dist, r + dist)):
                if 1 <= nr <= max_r and len(kept) < 1 + budget:
                    kept.add(nr)
    rem = max(0, max_rows - len(kept))
    tail_target = min(10, max(1, rem // 3)) if rem > 0 else 0
    head_target = rem - tail_target
    for r in range(2, max_r + 1):
        if head_target <= 0:
            break
        if r not in kept:
            kept.add(r)
            head_target -= 1
    for r in range(max_r, 1, -1):
        if tail_target <= 0:
            break
        if r not in kept:
            kept.add(r)
            tail_target -= 1
    for r in range(2, max_r + 1):
        if len(kept) >= max_rows:
            break
        kept.add(r)
    ordered = sorted(kept)
    out: list[int | None] = []
    for idx, r in enumerate(ordered):
        if idx > 0 and r > ordered[idx - 1] + 1:
            out.append(None)
        out.append(r)
    return out


def _format_cell(kind: str, value) -> str:
    if kind == "n":
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return repr(value) if isinstance(value, float) else str(value)
    if kind == "b":
        return "TRUE" if value else "FALSE"
    if kind == "f":
        return _escape_md_cell(value)
    if kind == "e":
        return f"<ERROR:{value}>"
    text = _escape_md_cell(value)
    stripped = text.strip()
    ambiguous = (
        text != stripped or stripped == "" or stripped.startswith(("=", "#"))
        or stripped.upper() in {"TRUE", "FALSE"} or bool(NUMERIC.fullmatch(stripped))
    )
    return f'"{text}" [text]' if ambiguous else text


def serialize_table(
    table_context: dict,
    *,
    max_rows: int = 40,
    focus_rows: set[int] | None = None,
    focus_cols: set[int] | None = None,
    sparse_col_threshold: int = 10,
    exclude_target: str | None = None,
) -> str:
    """Serialize a workbook dict into an A1-coordinate Markdown grid, masking any target cell."""
    sheets = load_table(table_context)
    if exclude_target:
        try:
            t_sheet, t_row, t_col = target_parts(exclude_target, sheets)
            sheets[t_sheet].pop(f"{get_column_letter(t_col + 1)}{t_row + 1}", None)
        except InputIssue:
            pass
    blocks: list[str] = []
    for name, cells in sheets.items():
        if not cells:
            blocks.append(f"Sheet: {name}\n(empty)")
            continue
        coords = {a: coordinate_to_tuple(a) for a in cells}
        max_r = max(r for r, _ in coords.values())
        max_c = max(c for _, c in coords.values())
        grid = {coords[a]: _format_cell(k, v) for a, (k, v) in cells.items()}
        col_indices = (
            list(range(1, max_c + 1))
            if max_c <= sparse_col_threshold
            else sorted({c for _, c in coords.values()} | {c for c in (focus_cols or ()) if 1 <= c <= max_c})
        )
        lines = [
            f"Sheet: {name}",
            "| Row | " + " | ".join(get_column_letter(c) for c in col_indices) + " |",
            "|---:|" + "|".join(["---"] * len(col_indices)) + "|",
        ]
        for r in _select_rows(max_r, max_rows, focus_rows):
            if r is None:
                lines.append("| ... | " + " | ".join(["..."] * len(col_indices)) + " |")
            else:
                lines.append(f"| {r} | " + " | ".join(grid.get((r, c), "") for c in col_indices) + " |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _visible_runtime_error(error_label: str | None) -> str | None:
    if not isinstance(error_label, str):
        return None
    cleaned = error_label.strip().upper()
    return cleaned if cleaned in _EXCEL_RUNTIME_ERRORS else None


def build_messages(case: dict, *, mode: str = "repair") -> list[dict[str, str]]:
    """Build leak-free chat messages (masking the target cell and internal benchmark labels)."""
    if mode not in {"repair", "regenerate"}:
        raise ValueError(f"Unsupported mode: {mode!r}")
    target = str(case["target"]).strip()
    focus_src = (case.get("bad"), target) if mode == "repair" else (target,)
    focus_rows, focus_cols = _extract_formula_focus(*focus_src)
    table_md = serialize_table(
        case["table"], focus_rows=focus_rows, focus_cols=focus_cols, exclude_target=target
    )
    parts = [
        f"Table:\n{table_md}",
        f"User request: {str(case['question']).strip()}",
        f"Target cell: {target}",
    ]
    if mode == "repair":
        parts.append(f"Current formula: {excel_formula(case['bad'])}")
        err = _visible_runtime_error(case.get("error"))
        parts.append(
            f"Observed Excel error: {err}"
            if err
            else "Observed Excel error: None (runs without an Excel error, check logic against the user request)"
        )
        parts.append("Corrected Excel formula:")
        system = SYSTEM_REPAIR
    else:
        parts.append("Excel formula:")
        system = SYSTEM_REGENERATE
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def build_retry_messages(case: dict, attempt1_formula: str | None, exec_result: dict) -> list[dict[str, str]]:
    """Build a 2nd-turn sandbox feedback prompt using only observable sandbox execution state."""
    msgs = build_messages(case, mode="repair")
    msgs.append({"role": "assistant", "content": attempt1_formula or "(no valid formula)"})
    status, error_type = exec_result.get("status"), exec_result.get("error_type")
    detail = str(exec_result.get("detail") or "").strip()
    unsupported = [str(f) for f in (exec_result.get("unsupported") or ())]
    if attempt1_formula is None:
        header = "Your previous response did not contain a valid Excel formula starting with '='."
    elif status == "excel_error" and error_type:
        header = f"Your previous formula failed in Excel evaluation with error {error_type}" + (f" ({detail})." if detail else ".")
    elif status == "unsupported":
        header = f"Your previous formula uses unsupported Excel function(s): {', '.join(unsupported) or detail or 'unsupported dialect'}."
    else:
        header = f"Your previous formula failed in Excel evaluation ({status}" + (f": {detail})." if detail else ").")
    hint = (
        "Replace the unsupported operations with standard Excel functions."
        if status == "unsupported"
        else _RETRY_HINTS.get(error_type, "Check the Excel syntax and cell references against the table.")
    )
    msgs.append({"role": "user", "content": f"{header}\n{hint}\nOutput ONLY the corrected single Excel formula starting with '=', with no explanation."})
    return msgs


def render_chat_prompt(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool = True) -> str:
    """Render messages with Ling-3.0-tiny's enable_thinking=False chat template."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
    )


def extract_formula(raw_text: str, *, thinking_in_prompt: bool = False) -> str | None:
    """Extract a single Excel formula starting with '=' from model output."""
    text = raw_text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    elif thinking_in_prompt or text.lstrip().startswith("<think>"):
        return None
    else:
        text = text.strip()
    if not text:
        return None
    fenced = re.findall(r"```(?:excel|formula|text|json)?\s*([\s\S]*?)```", text, flags=re.I)
    if fenced:
        text = fenced[-1].strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and isinstance(obj.get("formula"), str):
                text = obj["formula"].strip()
        except json.JSONDecodeError:
            pass
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        cleaned = ln.strip("`").strip()
        if cleaned.startswith("="):
            return cleaned
    inline = re.findall(r"`(=[^`\n]+)`", text)
    if inline:
        return inline[-1].strip()
    if len(lines) == 1:
        single = lines[0].strip("`").strip()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*\(.*\)$", single):
            return "=" + single
    return None
