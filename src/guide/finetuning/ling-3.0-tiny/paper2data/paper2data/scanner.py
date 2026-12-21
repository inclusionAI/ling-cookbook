"""Standalone LaTeX numeric candidate scanner and evidence indexer.

All spans are 0-based half-open character offsets [start, end) into the exact,
unmodified original `table_code` string.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Candidate:
    evidence_id: str
    value_raw: str
    char_span: Tuple[int, int]
    source: str  # "auto_scan" or "mltables_fixed"

    def to_dict(self) -> Dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "value_raw": self.value_raw,
            "char_span": [self.char_span[0], self.char_span[1]],
            "source": self.source,
        }


def compute_table_hash(table_code: str) -> str:
    return hashlib.sha256(table_code.encode("utf-8")).hexdigest()


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _find_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    """Return index immediately after matching close_ch, or -1 if unbalanced."""
    n = len(text)
    if pos >= n or text[pos] != open_ch:
        return -1
    depth = 0
    i = pos
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _mask_span(chars: List[str], start: int, end: int) -> None:
    """Replace [start, end) with spaces while preserving newlines and length."""
    for i in range(max(0, start), min(len(chars), end)):
        if chars[i] != "\n":
            chars[i] = " "


# Commands whose arguments are purely layout/metadata and should be masked.
# Format: command_name -> list of argument specs to mask:
#   "opt" = optional [...], "req" = required {...}, "paren" = optional (...)
# Arguments NOT listed (e.g., 3rd arg of \multicolumn or 2nd arg of \textcolor)
# remain unmasked so their cell values are still scanned!
_CMD_MASK_SPECS: Dict[str, Tuple[str, ...]] = {
    "multicolumn": ("req", "req"),
    "multirow": ("opt", "req", "req"),
    "cline": ("req",),
    "cmidrule": ("paren", "req"),
    "toprule": ("opt",),
    "midrule": ("opt",),
    "bottomrule": ("opt",),
    "textcolor": ("opt", "req"),
    "color": ("opt", "req"),
    "cellcolor": ("opt", "req"),
    "rowcolor": ("opt", "req"),
    "definecolor": ("req", "req", "req"),
    "hspace": ("req",),
    "vspace": ("req",),
    "setlength": ("req", "req"),
    "addtolength": ("req", "req"),
    "renewcommand": ("req", "req"),
    "resizebox": ("req", "req"),
    "scalebox": ("req", "opt"),
    "rotatebox": ("opt", "req"),
    "raisebox": ("req", "opt", "opt"),
    "fontsize": ("req", "req"),
    "rule": ("opt", "req", "req"),
    "label": ("req",),
    "ref": ("req",),
    "eqref": ("req",),
    "autoref": ("req",),
    "cref": ("req",),
    "Cref": ("req",),
    "cite": ("opt", "req"),
    "citep": ("opt", "opt", "req"),
    "citet": ("opt", "opt", "req"),
    "citeauthor": ("opt", "req"),
    "citeyear": ("opt", "req"),
    "url": ("req",),
    "href": ("req",),
    "caption": ("opt", "req"),
    "footnote": ("opt", "req"),
    "footnotemark": ("opt",),
    "footnotetext": ("opt", "req"),
    "tabcolsep": (),
    "arraystretch": (),
}

_BEGIN_ENV_MASK_ARGS: Dict[str, Tuple[str, ...]] = {
    "tabular": ("opt", "req"),
    "tabular*": ("req", "opt", "req"),
    "tabularx": ("req", "opt", "req"),
    "tabulary": ("req", "opt", "req"),
    "table": ("opt",),
    "table*": ("opt",),
    "subtable": ("opt", "req"),
    "minipage": ("opt", "req"),
    "array": ("opt", "req"),
}

_CMD_RE = re.compile(r"\\([A-Za-z]+)\*?")
# Standard numeric token: optional sign, digits with optional thousands/decimal, optional sci notation.
# Lookbehind prevents matching numbers attached to identifiers/subscripts (ResNet-50, CIFAR-100, AP_50, R@10, \x50).
# Lookahead prevents matching prefixes of alphanumeric tokens (e.g., 345M, 1.3B, 10x, 2nd) unless scientific notation matched.
_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_@\\^])"
    r"(?:[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+)"
    r"(?:[eE][-+]?\d+)?"
    r"(?![A-Za-z0-9_.])"
)
# Also detect inline LaTeX subscript/superscript braces like _{50} or ^{2}
_SUBSUP_NUM_RE = re.compile(r"[_^]\s*\{[^{}]*\}")


def mask_latex_non_data(table_code: str) -> str:
    """Return a same-length string with LaTeX comments and layout params masked out."""
    n = len(table_code)
    chars = list(table_code)

    # 1. Mask unescaped % comments until end of line
    i = 0
    while i < n:
        ch = table_code[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "%":
            end = table_code.find("\n", i)
            if end == -1:
                end = n
            _mask_span(chars, i, end)
            i = end
            continue
        i += 1

    text_no_comments = "".join(chars)

    # 2. Mask \begin{tabular}... alignment specs and environment options
    for m in re.finditer(r"\\begin\s*\{([^}]+)\}", text_no_comments):
        env = m.group(1).strip()
        spec = _BEGIN_ENV_MASK_ARGS.get(env)
        if not spec:
            continue
        pos = m.end()
        _mask_span(chars, m.start(), pos)
        for kind in spec:
            p2 = _skip_ws(text_no_comments, pos)
            if kind == "opt" and p2 < n and text_no_comments[p2] == "[":
                end = _find_balanced(text_no_comments, p2, "[", "]")
                if end != -1:
                    _mask_span(chars, p2, end)
                    pos = end
            elif kind == "req" and p2 < n and text_no_comments[p2] == "{":
                end = _find_balanced(text_no_comments, p2, "{", "}")
                if end != -1:
                    _mask_span(chars, p2, end)
                    pos = end

    # 3. Mask layout/metadata commands and their non-content arguments
    for m in _CMD_RE.finditer(text_no_comments):
        cmd = m.group(1)
        if cmd not in _CMD_MASK_SPECS:
            continue
        spec = _CMD_MASK_SPECS[cmd]
        pos = m.end()
        _mask_span(chars, m.start(), pos)
        for kind in spec:
            p2 = _skip_ws(text_no_comments, pos)
            if p2 >= n:
                break
            if kind == "opt" and text_no_comments[p2] == "[":
                end = _find_balanced(text_no_comments, p2, "[", "]")
                if end != -1:
                    _mask_span(chars, p2, end)
                    pos = end
            elif kind == "paren" and text_no_comments[p2] == "(":
                end = _find_balanced(text_no_comments, p2, "(", ")")
                if end != -1:
                    _mask_span(chars, p2, end)
                    pos = end
            elif kind == "req" and text_no_comments[p2] == "{":
                end = _find_balanced(text_no_comments, p2, "{", "}")
                if end != -1:
                    _mask_span(chars, p2, end)
                    pos = end

    # 4. Mask optional spacing arguments right after \\ such as \\[2pt] or \\[-0.5em]
    for m in re.finditer(r"\\\\\s*\[[^\]]*\]", text_no_comments):
        _mask_span(chars, m.start(), m.end())

    # 5. Mask LaTeX subscript/superscript groups attached to identifiers (e.g. AP_{50}, R^{10}, F_{1})
    # Note: keep scientific notation like 10^{-3} untouched by checking preceding char is a letter
    masked_so_far = "".join(chars)
    for m in _SUBSUP_NUM_RE.finditer(masked_so_far):
        start = m.start()
        # Look back over whitespace/braces/$ to see if attached to an alphabetic symbol (e.g., AP$_{50}$, \text{AP}_{50})
        j = start - 1
        while j >= 0 and masked_so_far[j] in " \t}$":
            j -= 1
        if j >= 0 and masked_so_far[j].isalpha():
            _mask_span(chars, m.start(), m.end())

    return "".join(chars)


def _strip_leading_plus_if_delta(table_code: str, start: int, end: int) -> Tuple[int, int]:
    """Keep signed negatives (-0.32). For '+1.5' keep sign if preceded by '(' or whitespace."""
    return start, end


def scan_latex_numeric_candidates(table_code: str) -> List[Candidate]:
    """Scan raw LaTeX table code and return deterministically ordered numeric candidates.

    Every candidate's `char_span` is verified to slice `table_code[a:b] == value_raw`.
    Duplicate hits at the same span are deduplicated; identical values at different
    positions are preserved with distinct evidence IDs.
    """
    masked = mask_latex_non_data(table_code)
    seen_spans = set()
    raw_spans: List[Tuple[int, int]] = []

    for m in _NUM_RE.finditer(masked):
        a, b = m.start(), m.end()
        val = table_code[a:b]

        # Exclude standalone numbers embedded inside hyphenated/slashed model names
        # e.g. "ViT-B/16", "GPT-3.5", "Llama-2-7B" where left char is '/' or '-' attached to word
        if a > 0 and table_code[a - 1] == "/":
            # Check if preceded by identifier like B/16 (keep ratios like 1/2 if preceded by digit? Actually skip B/16)
            k = a - 2
            while k >= 0 and table_code[k] == " ":
                k -= 1
            if k >= 0 and table_code[k].isalpha():
                continue

        # Exclude bare LaTeX length units right after number (e.g. "12pt", "0.5em", "2cm", "1.5mm", "3ex")
        # (Already mostly excluded by right lookahead (?![A-Za-z0-9_.]), handle "12 pt" just in case? No, avoid hurting units.)

        # Exclude numbers right after a hyphen attached to an identifier (e.g. ResNet-50, CIFAR-100, Top-1, GPT-3)
        if a > 0 and table_code[a - 1] == "-":
            if a >= 2 and (table_code[a - 2].isalnum() or table_code[a - 2] in "})"):
                continue

        # Handle negative numbers vs hyphens:
        # If matched starts with '-' and is immediately preceded by a closing brace, skip (e.g. \textbf{BERT}-12)
        if val.startswith("-") and a > 0 and table_code[a - 1] in "}])":
            if table_code[a - 1] == "}":
                continue

        # Strip leading '+' if it's a pure positive delta? Actually preserve raw sign as written in table_code,
        # except when preceded by \pm (e.g. "21.84 $\pm$ 0.81"): "0.81" has no sign and is scanned as a separate candidate.
        if (a, b) in seen_spans:
            continue
        seen_spans.add((a, b))
        raw_spans.append((a, b))

    raw_spans.sort(key=lambda sp: (sp[0], sp[1]))
    candidates: List[Candidate] = []
    for idx, (a, b) in enumerate(raw_spans, start=1):
        val = table_code[a:b]
        assert val == table_code[a:b]
        candidates.append(
            Candidate(
                evidence_id=f"N{idx:03d}",
                value_raw=val,
                char_span=(a, b),
                source="auto_scan",
            )
        )
    return candidates


def candidates_from_mltables(table_numeric_cells: Sequence[Sequence[object]], table_code: str) -> List[Candidate]:
    """Build ordered Candidate list from MLTables' built-in `table_numeric_cells` (first span pair)."""
    seen_spans = set()
    spans: List[Tuple[int, int]] = []
    for cell in table_numeric_cells:
        a, b = int(cell[2]), int(cell[3])
        if a < 0 or b > len(table_code) or a >= b:
            continue
        if (a, b) in seen_spans:
            continue
        seen_spans.add((a, b))
        spans.append((a, b))
    spans.sort(key=lambda sp: (sp[0], sp[1]))
    out: List[Candidate] = []
    for idx, (a, b) in enumerate(spans, start=1):
        out.append(
            Candidate(
                evidence_id=f"N{idx:03d}",
                value_raw=table_code[a:b],
                char_span=(a, b),
                source="mltables_fixed",
            )
        )
    return out


def annotate_table_with_candidates(
    table_code: str,
    target_candidates: Sequence[Candidate],
    all_candidates: Optional[Sequence[Candidate]] = None,
) -> str:
    """Insert inline markers `[N001]` right after target candidate spans on a copy of `table_code`.

    Only target_candidates receive `<<N001>>` markers so the model knows unambiguously
    which candidates belong to the current group. Original `table_code` is never mutated.
    """
    # Sort descending by end index so insertions do not shift earlier offsets
    targets = sorted(target_candidates, key=lambda c: c.char_span[1], reverse=True)
    annotated = table_code
    for c in targets:
        _, b = c.char_span
        annotated = annotated[:b] + f" [[{c.evidence_id}]]" + annotated[b:]
    return annotated


def group_candidates(candidates: Sequence[Candidate], group_size: int = 4) -> List[List[Candidate]]:
    """Split ordered candidates into consecutive groups of at most `group_size`."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    return [list(candidates[i : i + group_size]) for i in range(0, len(candidates), group_size)]
