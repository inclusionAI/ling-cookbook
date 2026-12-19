#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_v3_dataset.py - Error-Driven v3 TRAIN set for Ling-3.0-tiny (val / held-out test frozen from v2).

What changes vs v2 (each item traced to a v2 failure cluster in EXPERIMENT_LOG [AUDIT-003]):
  1. Over-clarification fix  : When2Call `missing_param` 384 -> 38, and only kept when the assistant
                               asks for a REQUIRED, default-free parameter that the query never mentions.
  2. Rate convention         : real labels are never rewritten; rows whose own label already follows the
                               "N%" -> decimal convention are prioritised during selection.
  3. Math-expression syntax  : string params holding math expressions use Python syntax (`^` -> `**`).
  4. Optional-param & inference: selection prefers positives that fill optional params and positives whose
                               argument values are inferred (not copied verbatim from the query).
  5. Parallel decomposition  : more 3+ call rows (N entities x M attributes).
  6. Wider zero-leakage guard: tool names (full/dot-head/dot-tail) + queries of ALL official BFCL v4 single-turn
                               data (non-live + live + java/js) are excluded, so BFCL Live stays a SEALED test.
                               Names are canonicalized (camelCase <-> snake_case, namespace/suffix stripped) because
                               the same API under another spelling is still the same API.

Post-audit corrections (DeepSeek-harness blind audit 2026-12-12, each verified against the data before changing):
  A1 exact-string tool-name matching let 21 same-API rows through (getExchangeRate vs get_exchange_rate, ...).
  B1 the rate rewriter turned a wage ("hourly rate is 20%") into 0.2 -> real rows are never rewritten now; the
     source label is authoritative and the convention is taught by convention-hit priority over real rows only.
  B3 When2Call clarifications are kept only when exactly ONE required, default-free param is asked for AND the
     query cannot already satisfy it (currency codes / place names / company names).
  B4 `^`->`**` is kept (official gold values use `**` 48x vs `^` 0x for expressions) but never touches
     unit/symbol strings.
  B5 function masking no longer rewrites refusal prose that mentions a tool name (it corrupted the sentence).
  B6 rows whose gold pins a relative date are dropped.

Budget (redesign 2026-12-12, see EXPERIMENT_LOG [AUDIT-005]): 3,200 rows = 2,240 positives (70%) + 960 negatives
(30%), i.e. 800 batches of 4 = exactly 200 optimizer steps/epoch, identical to v2's 400 steps over 2 epochs.
Training data is REAL rows only: the 200 templated synthetic convention rows were removed (they were 25% of the
`simple` category, had no quota, and inflated local simple accuracy without transferring).

Val (250) and Held-Out Test (400) are reused byte-for-byte from v2 so Track-2 numbers stay comparable.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent / 'eval'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import collectors as v2  # noqa: E402
from schema_utils import format_ling3_tool_calls, parse_ling3_tool_calls  # noqa: E402

OFFICIAL_SINGLE_TURN = [
    "simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple",
    "irrelevance", "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance", "live_relevance",
]

RATE_KEY_RE = re.compile(
    r"(^|_)(rate|interest|return|returns|yield|growth|apr|apy|roi|inflation|discount|tax)(_|$)", re.I
)
RATE_KEY_EXCLUDE_RE = re.compile(r"heart|frame|sample|bit|exchange|conversion|refresh|baud|click|rating|limit", re.I)
MONEY_RATE_KEY_RE = re.compile(r"(^|_)(wage|salary|hourly|daily|weekly|monthly|per_hour|per_day|per_week)(_|$)", re.I)
MATH_KEY_RE = re.compile(
    r"(^|_)(function|func|expression|expr|equation|formula|polynomial|integrand)(_|$)", re.I
)
MATH_DESC_RE = re.compile(r"function|expression|equation|formula|polynomial", re.I)
MATH_VALUE_RE = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s=]+$")
UNIT_VALUE_RE = re.compile(r"^[A-Za-z]{1,4}\^\d+$")
REL_DATE_RE = re.compile(
    r"\b(tomorrow|today|yesterday|tonight|next (?:week|month|year|quarter)|last (?:week|month|year|quarter)|"
    r"this (?:week|month|year|quarter))\b", re.I
)
ABS_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _snake(k: str) -> str:
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", k)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()


def _canon_name_variants(name: str) -> Set[str]:
    """Same API under another spelling must collide: lower / snake / separator-free x full / head / tail."""
    raw_name = (name or "").strip()
    out: Set[str] = set()
    for raw in {raw_name, raw_name.lower(), _snake(raw_name)}:
        raw = raw.replace("-", "_").replace("/", "_")
        if not raw:
            continue
        out.add(raw)
        out.add(raw.replace("_", ""))
        if "." in raw:
            parts = [p for p in raw.split(".") if p]
            if parts:
                out.add(parts[-1])
                out.add(parts[0])
    return {x for x in out if x}


# v3-only override: v2's exact-string matcher stays untouched so the frozen v2 artifacts remain reproducible.
v2._tool_name_variants = _canon_name_variants


# ------------------------------------------------------------------------------------------------
# Leakage guard over official BFCL v4 package data
# ------------------------------------------------------------------------------------------------
def load_official_guard(official_data_dir: Path) -> Tuple[Set[str], Set[str]]:
    tools: Set[str] = set()
    queries: Set[str] = set()
    for cat in OFFICIAL_SINGLE_TURN:
        p = official_data_dir / f"BFCL_v4_{cat}.json"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = r["question"]
            turns = q[0] if isinstance(q[0], list) else q
            for t in turns:
                if t.get("role") == "user":
                    queries.add(v2._norm_query(t.get("content", "")))
            for f in r.get("function", []):
                tools |= v2._tool_name_variants(f.get("name", ""))
    return tools, queries


# ------------------------------------------------------------------------------------------------
# Convention normalizers (applied to positives only; schema types are re-validated afterwards)
# ------------------------------------------------------------------------------------------------
def _num_variants(v: float) -> List[str]:
    out = {repr(v), str(v)}
    if float(v).is_integer():
        out.add(str(int(v)))
    else:
        out.add(f"{v:g}")
    return sorted(out, key=len, reverse=True)


def _is_rate_key(sk: str) -> bool:
    return bool(RATE_KEY_RE.search(sk)) and not RATE_KEY_EXCLUDE_RE.search(sk) and not MONEY_RATE_KEY_RE.search(sk)


def convention_hits(row: Dict[str, Any]) -> int:
    """Count arguments that ALREADY follow the target conventions (decimal rates from 'N%', Python `**` math)."""
    q = row["query"]
    hits = 0
    for c in row["calls"]:
        for k, v in c["arguments"].items():
            sk = _snake(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < float(v) < 1 and _is_rate_key(sk):
                pct = f"{float(v) * 100:g}"
                if re.search(rf"(?<![\d.]){re.escape(pct)}\s*(%|percent)", q, re.I):
                    hits += 1
            elif isinstance(v, str) and "**" in v and MATH_KEY_RE.search(sk) and MATH_VALUE_RE.match(v):
                hits += 1
    return hits


def _arg_dates(value: Any) -> List[str]:
    if isinstance(value, str):
        return ABS_DATE_RE.findall(value)
    if isinstance(value, dict):
        return [d for v in value.values() for d in _arg_dates(v)]
    if isinstance(value, (list, tuple)):
        return [d for v in value for d in _arg_dates(v)]
    return []


def has_unresolvable_relative_date(row: Dict[str, Any]) -> bool:
    """Query says 'tomorrow' but the label pins an absolute date the model cannot derive."""
    q = row["query"]
    if not REL_DATE_RE.search(q):
        return False
    return any(
        d not in q
        for c in row["calls"]
        for v in c["arguments"].values()
        for d in _arg_dates(v)
    )


def has_decimal_money_rate(row: Dict[str, Any]) -> bool:
    """A wage / salary / per-period param holding a decimal fraction: the query's unit and the label disagree."""
    for c in row["calls"]:
        for k, v in c["arguments"].items():
            if not MONEY_RATE_KEY_RE.search(_snake(k)):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < float(v) < 1:
                return True
    return False


MATH_KEY_EXCLUDE_RE = re.compile(r"(^|_)(unit|units|symbol|ticker|code|currency|tz|timezone|url|path)(_|$)", re.I)


def normalize_math_syntax(row: Dict[str, Any]) -> int:
    tmap = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
    changed = 0
    for c in row["calls"]:
        props = (tmap.get(c["name"]) or {}).get("properties") or {}
        for k, v in list(c["arguments"].items()):
            if not isinstance(v, str) or "^" not in v:
                continue
            pdef = props.get(k) or {}
            if pdef.get("type") != "string":
                continue
            sk = _snake(k)
            if MATH_KEY_EXCLUDE_RE.search(sk):
                continue
            if not (MATH_KEY_RE.search(sk) or MATH_DESC_RE.search(pdef.get("description") or "")):
                continue
            if not MATH_VALUE_RE.match(v) or UNIT_VALUE_RE.match(v) or v.lstrip().startswith("^"):
                continue
            if not re.search(r"[A-Za-z0-9]\s*[\^]", v) or not re.search(r"[\^]\s*[A-Za-z0-9(]", v):
                continue
            c["arguments"][k] = v.replace("^", "**")
            changed += 1
    return changed


def has_inferred_value(row: Dict[str, Any]) -> bool:
    """True if at least one non-boolean, non-default argument value is NOT copied verbatim from the query."""
    q = row["query"].lower()
    tmap = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
    for c in row["calls"]:
        props = (tmap.get(c["name"]) or {}).get("properties") or {}
        for k, v in c["arguments"].items():
            if isinstance(v, bool) or v is None:
                continue
            if "default" in (props.get(k) or {}) and props[k]["default"] == v:
                continue
            if isinstance(v, (int, float)):
                if not any(s.lower() in q for s in _num_variants(float(v))):
                    return True
            elif isinstance(v, str) and 0 < len(v) <= 40:
                if v.lower() not in q:
                    return True
    return False


CURRENCY_CODES = {
    "usd", "eur", "jpy", "gbp", "aud", "cad", "chf", "cny", "hkd", "nzd", "sek", "nok", "dkk", "pln", "czk",
    "huf", "ron", "bgn", "try", "rub", "inr", "idr", "myr", "sgd", "thb", "php", "vnd", "krw", "twd", "brl",
    "mxn", "ars", "clp", "cop", "pen", "zar", "ngn", "kes", "egp", "aed", "sar", "qar", "ils", "nzd", "pkr",
    "bdt", "lkr", "npr", "uah", "kzt", "uzs", "mnt", "khr", "lak", "mmk", "brl", "dop", "gtq", "hnl", "nio",
    "crc", "pab", "uyu", "bob", "pyg", "ves", "jmd", "ttd", "bsd", "bbd", "xcd", "fjd", "pgk", "wst", "top",
}
CURRENCY_WORDS = {
    "dollar", "dollars", "euro", "euros", "yen", "pound", "pounds", "franc", "francs", "rupee", "rupees",
    "won", "peso", "yuan", "renminbi", "sterling", "lira", "real", "rand", "ringgit", "baht", "rupiah",
}
PLACE_NAMES = {
    "afghanistan", "argentina", "australia", "austria", "belgium", "brazil", "canada", "chile", "china",
    "colombia", "croatia", "czechia", "denmark", "egypt", "finland", "france", "germany", "greece", "hungary",
    "iceland", "india", "indonesia", "iran", "iraq", "ireland", "israel", "italy", "japan", "jordan", "kenya",
    "korea", "malaysia", "mexico", "morocco", "netherlands", "new zealand", "nigeria", "norway", "pakistan",
    "peru", "philippines", "poland", "portugal", "qatar", "romania", "russia", "saudi arabia", "singapore",
    "south africa", "south korea", "spain", "sweden", "switzerland", "taiwan", "thailand", "turkey", "ukraine",
    "united arab emirates", "united kingdom", "united states", "vietnam", "austria", "estonia", "latvia",
    "lithuania", "slovakia", "slovenia", "serbia", "bulgaria", "cyprus", "malta", "luxembourg", "albania",
    "amsterdam", "athens", "atlanta", "auckland", "austin", "bangkok", "barcelona", "beijing", "berlin",
    "boston", "brisbane", "brussels", "budapest", "buenos aires", "cairo", "cape town", "chicago", "copenhagen",
    "dallas", "delhi", "denver", "dubai", "dublin", "frankfurt", "geneva", "hamburg", "hanoi", "havana",
    "helsinki", "hong kong", "houston", "istanbul", "jakarta", "jerusalem", "johannesburg", "kuala lumpur",
    "las vegas", "lisbon", "london", "los angeles", "madrid", "manchester", "manila", "melbourne", "miami",
    "milan", "montreal", "moscow", "mumbai", "munich", "nairobi", "naples", "new york", "osaka", "oslo",
    "ottawa", "paris", "philadelphia", "phoenix", "prague", "rome", "san diego", "san francisco", "san jose",
    "sao paulo", "seattle", "seoul", "shanghai", "singapore", "stockholm", "sydney", "taipei", "tokyo",
    "toronto", "vancouver", "vienna", "warsaw", "washington", "zurich",
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware",
    "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
    "maine", "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri", "montana",
    "nebraska", "nevada", "new hampshire", "new jersey", "new mexico", "north carolina", "north dakota",
    "ohio", "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "west virginia", "wisconsin", "wyoming",
}
COMPANY_SUFFIX_RE = re.compile(
    r"\b[A-Z][A-Za-z&.'-]*(?:\s+[A-Z][A-Za-z&.'-]*)*\s+(?:Inc\.?|Corp\.?|Corporation|Ltd\.?|LLC|PLC|L\.P\.|GmbH|AG|S\.A\.)\b"
)
CURRENCY_PARAM_RE = re.compile(
    r"(^|_)(currency|currencies|valuta|curr|iso_code|base_currency|quote_currency|from_currency|to_currency|"
    r"source_currency|target_currency)(_|$)", re.I
)
LOCATION_PARAM_RE = re.compile(
    r"(^|_)(region|regions|country|countries|country_code|continent|province|state|city|location|locations|"
    r"area|nation|lat|latitude|lon|lng|longitude|coords|coordinates)(_|$)", re.I
)
SYMBOL_PARAM_RE = re.compile(r"(^|_)(symbol|ticker|stock_symbol|stock_ticker|isin|cusip)(_|$)", re.I)
PARAM_ANSWER_SYNONYMS = {
    "valuta": ("currency", "currencies"),
    "currency": ("currencies", "valuta"),
    "symbol": ("ticker", "stock symbol", "stock ticker"),
    "ticker": ("symbol", "stock symbol", "stock ticker"),
    "mlemid": ("mlem image id", "image id"),
    "asin": ("asin number", "product id"),
    "username": ("user name", "user id"),
    "user_id": ("user id", "userid"),
}


def _param_phrase(p: str) -> str:
    return re.sub(r"[_\-]+", " ", re.sub(r"([a-z])([A-Z])", r"\1 \2", p)).lower().strip()


def _asked_params(ans: str, tools: List[Dict[str, Any]]) -> List[str]:
    """Required, default-free, enum-free params whose name (or a synonym) is what the answer asks for."""
    a = ans.lower()
    asked: List[str] = []
    for t in tools:
        params = t["function"].get("parameters") or {}
        props = params.get("properties") or {}
        for p in params.get("required") or []:
            pdef = props.get(p) or {}
            if "default" in pdef or pdef.get("enum"):
                continue
            phrase = _param_phrase(p)
            if len(phrase) < 3 or not any(len(w) >= 3 for w in phrase.split()):
                continue
            surface = (phrase, phrase.replace(" ", "_"), *PARAM_ANSWER_SYNONYMS.get(p.lower(), ()))
            if any(s in a for s in surface) and p not in asked:
                asked.append(p)
    return asked


def _param_answerable_from_query(p: str, query: str) -> bool:
    """True when the query already carries (or lets the model derive) the value this param needs."""
    ql = query.lower()
    sk = _snake(p)
    if _param_phrase(p) in ql or p.lower() in ql:
        return True
    if CURRENCY_PARAM_RE.search(sk):
        if re.search(r"\b(" + "|".join(sorted(CURRENCY_CODES)) + r")\b", query, re.I) or any(w in ql for w in CURRENCY_WORDS):
            return True
    if LOCATION_PARAM_RE.search(sk):
        if any(re.search(rf"\b{re.escape(place)}\b", ql) for place in PLACE_NAMES):
            return True
    if SYMBOL_PARAM_RE.search(sk):
        if COMPANY_SUFFIX_RE.search(query) or re.search(r"\b(nasdaq|nyse|s&p|dow jones)\b", ql):
            return True
    return False


def clarification_is_genuine(ans: str, tools: List[Dict[str, Any]], query: str) -> bool:
    """Keep a When2Call clarification only if it asks for exactly one param the query truly cannot supply."""
    asked = _asked_params(ans, tools)
    if len(asked) != 1:
        return False
    return not _param_answerable_from_query(asked[0], query)


# ------------------------------------------------------------------------------------------------
# Priority selection (keeps v2 caps/disjointness semantics)
# ------------------------------------------------------------------------------------------------
def _row_tool_variants(row: Dict[str, Any]) -> Set[str]:
    """Canonical variants of a row's tool names, so a forbidden tool is caught under any spelling.

    Read from `row["tools"]`, never from `row["tool_names"]`: that field is lower-cased, which destroys the
    camelCase boundaries the snake_case canonical form is built from.
    """
    return {v for t in row["tools"] for v in v2._tool_name_variants(t["function"]["name"])}


def select_priority(
    pool: List[Dict[str, Any]],
    target_n: int,
    forbidden_tools: Set[str],
    used_queries: Set[str],
    tool_cap: int,
    rng: random.Random,
    single_tool_ratio: Optional[float] = None,
    key_fn=None,
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    elig = [
        r for r in pool
        if not (_row_tool_variants(r) & forbidden_tools) and v2._norm_query(r["query"]) not in used_queries
    ]
    rng.shuffle(elig)
    if key_fn is not None:
        elig.sort(key=key_fn, reverse=True)
    chosen: List[Dict[str, Any]] = []
    used_tools: Set[str] = set()
    cnt: Dict[str, int] = collections.Counter()

    def _pick(cands, limit):
        for r in cands:
            if len(chosen) >= limit:
                break
            nq = v2._norm_query(r["query"])
            if nq in used_queries or (_row_tool_variants(r) & forbidden_tools):
                continue
            if any(cnt[tn] >= tool_cap for tn in r["tool_names"]):
                continue
            chosen.append(r)
            used_queries.add(nq)
            for tn in r["tool_names"]:
                cnt[tn] += 1
                used_tools.add(tn)

    if single_tool_ratio is not None:
        n1 = int(round(target_n * single_tool_ratio))
        _pick([r for r in elig if len(r["tools"]) == 1], n1)
        _pick([r for r in elig if len(r["tools"]) > 1], target_n)
        if len(chosen) < target_n:
            _pick([r for r in elig if len(r["tools"]) == 1], target_n)
    else:
        _pick(elig, target_n)
    return chosen, used_tools


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _name_tokens(name: str) -> List[str]:
    return [t for t in re.split(r"[^A-Za-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)) if t]


def _name_patterns(name: str) -> List[str]:
    """Loose regexes for every way the prose may refer to a tool: full name, namespace head/tail, and any
    contiguous run of >=2 name tokens (prose often drops a `get`/`fetch` prefix)."""
    toks = _name_tokens(name)
    pats: List[str] = []
    for i in range(len(toks)):
        for j in range(i + 1, len(toks) + 1):
            sub = toks[i:j]
            if j - i == len(toks) or len(sub) >= 2 or (len(sub) == 1 and len(sub[0]) >= 6):
                pats.append(r"[_ \-.]?".join(re.escape(tok) for tok in sub))
    return pats


def prose_mentions_tool(text: str, tools: List[Dict[str, Any]]) -> bool:
    """True when the prose names a tool, under any spelling (camelCase / snake_case / kebab / namespace tail).

    Masking renames the schema, so any prose mention left behind would point at a tool that no longer exists.
    """
    for t in tools:
        name = t["function"]["name"]
        candidates = [name]
        if "." in name:
            parts = [p for p in name.split(".") if p]
            candidates += [parts[0], parts[-1]]
        for cand in candidates:
            for pat in _name_patterns(cand):
                if re.search(rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])", text, re.I):
                    return True
    return False


def apply_masking(row: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Hammer function masking, except when renaming would rewrite prose that mentions the tool by name."""
    if row["is_positive"] or row.get("source") == "hammer_xlam_irr":
        return v2._apply_function_masking(row, rng)
    if prose_mentions_tool(row["assistant_text"], row["tools"]):
        return row
    return v2._apply_function_masking(row, rng)


def _resolve_official_data_dir(explicit_dir: str | None, bfcl_root: str | None) -> Path:
    """Resolve `bfcl_eval/data` from CLI flags, env vars, or installed `bfcl_eval` package."""
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser())
    if bfcl_root:
        candidates.append(Path(bfcl_root).expanduser())
    for env_key in ("BFCL_OFFICIAL_DATA_DIR", "BFCL_ROOT"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val).expanduser())
    legacy_dir = SCRIPT_DIR.parent / "third_party" / "bfcl_eval_pkg" / "extracted" / "bfcl_eval" / "data"
    if legacy_dir.exists():
        candidates.append(legacy_dir)

    for cand in candidates:
        for probe in (cand, cand / "bfcl_eval" / "data", cand / "data"):
            if (probe / "BFCL_v4_simple_python.json").is_file():
                return probe

    spec = importlib.util.find_spec("bfcl_eval")
    if spec is not None and spec.origin:
        pkg_data = Path(spec.origin).resolve().parent / "data"
        if (pkg_data / "BFCL_v4_simple_python.json").is_file():
            return pkg_data

    raise SystemExit(
        "Official BFCL v4 data directory not found. Third-party BFCL files are not bundled in this repository.\n"
        "Install `bfcl-eval==2026.3.23` (`pip install --no-deps bfcl-eval==2026.3.23`) or download Gorilla BFCL "
        "from https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard and pass "
        "`--bfcl-root <dir>` / `--official-data-dir <dir>` (or set `BFCL_ROOT=<dir>`)."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-cache-dir", default=str(SCRIPT_DIR / "raw_datasets_cache"))
    ap.add_argument(
        "--bfcl-root",
        default=None,
        help="Path to extracted bfcl_eval package or Gorilla BFCL directory (defaults to BFCL_ROOT or installed bfcl_eval)",
    )
    ap.add_argument(
        "--official-data-dir",
        default=None,
        help="Path to bfcl_eval/data directory containing BFCL_v4_*.json (overrides --bfcl-root)",
    )
    ap.add_argument("--v2-data-dir", default=str(SCRIPT_DIR))
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask-ratio", type=float, default=0.20)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    raw_dir = Path(args.raw_cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_dir = Path(args.v2_data_dir)

    # 1. Guards: official BFCL v4 (non-live + live + java/js) + frozen v2 val/test
    official_data_dir = _resolve_official_data_dir(args.official_data_dir, args.bfcl_root)
    bfcl_tools, bfcl_queries = load_official_guard(official_data_dir)
    print(f"[Guard] Official BFCL v4 single-turn: {len(bfcl_tools)} tool variants, {len(bfcl_queries)} queries")

    val_sft = _read_jsonl(v2_dir / "val.jsonl")
    test_eval = _read_jsonl(v2_dir / "heldout_test_eval.jsonl")
    frozen_tools: Set[str] = set()
    used_queries: Set[str] = set()
    for r in val_sft + test_eval:
        for t in r["tools"]:
            frozen_tools |= v2._tool_name_variants(t["function"]["name"])
        used_queries.add(v2._norm_query(next(m["content"] for m in r["messages"] if m["role"] == "user")))
    print(f"[Guard] Frozen v2 val+test: {len(frozen_tools)} tool variants, {len(used_queries)} queries")

    # 2. Collect pools with the wider guard (reuse audited v2 collectors)
    ta_pos, _ = v2._collect_toolace_rows(raw_dir / "toolace_data.json", bfcl_tools, bfcl_queries)
    xl_pos = v2._collect_xlam_positives(bfcl_tools, bfcl_queries, set())
    w2c_neg = v2._collect_when2call_negatives(raw_dir / "when2call_train_sft.jsonl", bfcl_tools, bfcl_queries)
    ham_neg = v2._collect_hammer_negatives(raw_dir / "xlam-7.5k-irrelevancek.json", bfcl_tools, bfcl_queries, rng)
    print(f"[Pools] toolace_pos={len(ta_pos)} xlam_pos={len(xl_pos)} w2c_neg={len(w2c_neg)} hammer_neg={len(ham_neg)}")

    # 3. Convention handling on ALL positive candidates.
    #    Rates are NOT rewritten on real rows: the source label is authoritative and the only row the old
    #    rewriter ever touched was a wage ("hourly rate is 20%" -> 0.2). The convention is taught only by
    #    selection priority for real rows that already follow it.
    conv_stats = collections.Counter()
    def _normalize_pool(pool):
        out = []
        for r in pool:
            if has_unresolvable_relative_date(r):
                conv_stats["dropped_relative_date"] += 1
                continue
            if has_decimal_money_rate(r):
                conv_stats["dropped_decimal_money_rate"] += 1
                continue
            r_math = normalize_math_syntax(r)
            if r_math:
                calls = v2._validate_positive_calls(r["calls"], r["tools"])
                if not calls:
                    conv_stats["dropped_after_normalize"] += 1
                    continue
                r["calls"] = calls
                r["assistant_text"] = format_ling3_tool_calls(calls)
            r["conv_rate"] = 0
            r["conv_math"] = r_math
            r["conv_hits"] = convention_hits(r)
            r["inferred"] = has_inferred_value(r)
            conv_stats["math_rows"] += int(r_math > 0)
            conv_stats["convention_rows"] += int(r["conv_hits"] > 0)
            conv_stats["inferred_rows"] += int(r["inferred"])
            out.append(r)
        return out
    ta_pos = _normalize_pool(ta_pos)
    xl_pos = _normalize_pool(xl_pos)
    print(f"[Normalize] {dict(conv_stats)}")

    # 4. Strict When2Call clarification filter
    mp_all = [r for r in w2c_neg if r["sub_type"] == "when2call_missing_param"]
    mp_strict = [r for r in mp_all if clarification_is_genuine(r["assistant_text"], r["tools"], r["query"])]
    print(f"[When2Call] missing_param: {len(mp_all)} -> strict {len(mp_strict)}")

    # 5. Near-duplicate guard, applied to the POOLS so the quotas below are filled with clean rows and the
    #    budget stays exact (dropping near-duplicates after selection would silently shrink the train set).
    bfcl_wsets = [w for w in (set(re.findall(r"[a-z0-9]+", q)) for q in bfcl_queries) if len(w) >= 4]
    def _near_dup(q: str) -> bool:
        w = set(re.findall(r"[a-z0-9]+", q.lower()))
        if len(w) < 4:
            return False
        for bw in bfcl_wsets:
            if abs(len(bw) - len(w)) > max(len(w), len(bw)) * 0.6:
                continue
            if len(w & bw) / len(w | bw) >= 0.6:
                return True
        return False
    near_dup_excluded = 0

    pos_pools = {}
    for src_name, pool in (("toolace", ta_pos), ("xlam", xl_pos)):
        for cat in ("simple", "multiple", "parallel", "parallel_hard_3plus", "parallel_multiple"):
            rows_cat = [r for r in pool if r["category"] == cat]
            keep = [r for r in rows_cat if not _near_dup(r["query"])]
            near_dup_excluded += len(rows_cat) - len(keep)
            pos_pools[(src_name, cat)] = keep
    neg_pools = {}
    for name, pool in (("missing_param", mp_strict), ("hammer_near", ham_neg),
                       ("w2c_refusal", [r for r in w2c_neg if r["sub_type"] == "when2call_refusal"])):
        keep = [r for r in pool if not _near_dup(r["query"])]
        near_dup_excluded += len(pool) - len(keep)
        neg_pools[name] = keep
    print(f"[NearDup] pool rows excluded (Jaccard>=0.6 vs BFCL v4): {near_dup_excluded}")

    pos_key = lambda r: (  # noqa: E731
        2 if r.get("conv_hits", 0) > 0 else 0,
        1 if r.get("opt_filled", 0) > 0 else 0,
        1 if r.get("inferred") else 0,
    )
    neg_key_hammer = lambda r: min(2, r.get("lexical_overlap", 0))  # noqa: E731

    # Budget is locked so v3 is comparable to v2: 3,200 rows = 800 batches of 4 = exactly 200 optimizer steps
    # per epoch (v2: ceil(3197/4)=800 -> 200), i.e. 400 steps over 2 epochs with an identical LR schedule.
    # 2,240 positives (70%) + 960 negatives (30%); the negative count is exactly v2's 960.
    train_pos_q = {
        ("toolace", "simple"): 320, ("xlam", "simple"): 320,
        ("toolace", "multiple"): 280, ("xlam", "multiple"): 280,
        ("toolace", "parallel"): 180, ("xlam", "parallel"): 180,
        ("toolace", "parallel_hard_3plus"): 200, ("xlam", "parallel_hard_3plus"): 200,
        ("toolace", "parallel_multiple"): 140, ("xlam", "parallel_multiple"): 140,
    }
    # `missing_param` is capped at 38: that is every genuine clarification left after the zero-leakage guard
    # (201 semantically genuine rows, 163 blocked because their tool names exist in BFCL / frozen v2 val+test).
    # The freed budget goes to the two refusal sources, which is what BFCL irrelevance actually rewards.
    train_neg_q = {"missing_param": (38, 0.65), "hammer_near": (600, 0.70), "w2c_refusal": (322, 0.65)}

    rows: List[Dict[str, Any]] = []
    train_tools: Set[str] = set()
    forbidden = set(frozen_tools)
    for key, quota in train_pos_q.items():
        picked, pt = select_priority(pos_pools[key], quota, forbidden, used_queries, 5, rng, key_fn=pos_key)
        rows += picked
        train_tools |= pt
        if len(picked) < quota:
            print(f"  [WARN] POS {key} {len(picked)}/{quota}")
    for key, (quota, s1) in train_neg_q.items():
        picked, nt = select_priority(
            neg_pools[key], quota, forbidden, used_queries, 5, rng, single_tool_ratio=s1,
            key_fn=neg_key_hammer if key == "hammer_near" else None,
        )
        rows += picked
        train_tools |= nt
        if len(picked) < quota:
            print(f"  [WARN] NEG {key} {len(picked)}/{quota}")
    rng.shuffle(rows)
    assert not [r["id"] for r in rows if _near_dup(r["query"])], "near-duplicate of a BFCL query survived"

    final_rows = []
    masked = 0
    mask_skipped = 0
    for r in rows:
        if rng.random() < args.mask_ratio:
            out_r = apply_masking(r, rng)
            masked += int(out_r.get("masked", False))
            mask_skipped += int(not out_r.get("masked", False))
            final_rows.append(out_r)
        else:
            final_rows.append(r)

    # 5. Invariants
    # Budget is a contract, not a target: 3,200 rows = 200 optimizer steps/epoch, identical to v2.
    assert len(final_rows) == 3200, f"budget broken: {len(final_rows)} rows (expected 3200)"
    assert sum(1 for r in final_rows if r["is_positive"]) == 2240, "positive budget broken (expected 2240)"
    assert sum(1 for r in final_rows if not r["is_positive"]) == 960, "negative budget broken (expected 960)"
    pre_mask_variants = {
        v for r in rows for t in r["tools"] for v in v2._tool_name_variants(t["function"]["name"])
    }
    assert not (pre_mask_variants & frozen_tools), "LEAK: train tools overlap frozen val/test tools"
    assert not (pre_mask_variants & bfcl_tools), "LEAK: train tools overlap official BFCL v4 tools"
    for r in final_rows:
        assert v2._norm_query(r["query"]) not in bfcl_queries, f"BFCL query leak: {r['id']}"
        for t in r["tools"]:
            assert not (v2._tool_name_variants(t["function"]["name"]) & bfcl_tools), f"BFCL tool leak: {r['id']}"
        if r["is_positive"]:
            p = parse_ling3_tool_calls(r["assistant_text"], tools=r["tools"], enable_thinking=False)
            assert p["format_valid"] and len(p["calls"]) == len(r["calls"]), f"Round-trip failed: {r['id']}"
        else:
            assert "<tool_call>" not in r["assistant_text"], f"Negative has tool_call: {r['id']}"

    # 6. Write
    train_path = out_dir / "train.jsonl"
    train_path.write_text("\n".join(json.dumps(v2._to_sft_record(r), ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")
    for fn in ("val.jsonl", "heldout_test_eval.jsonl"):
        (out_dir / fn).write_bytes((v2_dir / fn).read_bytes())

    pos = [r for r in final_rows if r["is_positive"]]
    neg = [r for r in final_rows if not r["is_positive"]]
    heldout_rate_rows = 0
    for r in test_eval:
        q = next(m["content"] for m in r["messages"] if m["role"] == "user")
        for g in r.get("ground_truth") or []:
            for fn_name, params in g.items():
                for k, vals in params.items():
                    v = vals[0] if isinstance(vals, list) and vals else vals
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and _is_rate_key(_snake(k)) and 1 < float(v) <= 100 and "%" in q:
                        heldout_rate_rows += 1
    stats = {
        "version": "v3_error_driven_real_only_budget_locked_3200",
        "seed": args.seed,
        "train_total": len(final_rows),
        "positive": len(pos),
        "irrelevance": len(neg),
        "irrelevance_pct": round(100 * len(neg) / len(final_rows), 1),
        "masked": masked,
        "masking_skipped_prose_mentions_tool": mask_skipped,
        "pos_3plus_calls": sum(1 for r in pos if len(r["calls"]) >= 3),
        "pos_opt_filled": sum(1 for r in pos if r.get("opt_filled", 0) > 0),
        "pos_inferred_value": sum(1 for r in pos if r.get("inferred")),
        "pos_rate_normalized": sum(1 for r in pos if r.get("conv_rate")),
        "pos_math_normalized": sum(1 for r in pos if r.get("conv_math")),
        "pos_convention_rows": sum(1 for r in pos if r.get("conv_hits", 0) > 0),
        "pos_convention_rate_args": sum(
            1 for r in pos for c in r["calls"] for k, v in c["arguments"].items()
            if isinstance(v, float) and 0 < v < 1 and _is_rate_key(_snake(k))
        ),
        "pos_convention_math_args": sum(
            1 for r in pos for c in r["calls"] for v in c["arguments"].values() if isinstance(v, str) and "**" in v
        ),
        "pos_caret_math_args_remaining": sum(
            1 for r in pos for c in r["calls"] for k, v in c["arguments"].items()
            if isinstance(v, str) and "^" in v and MATH_KEY_RE.search(_snake(k))
        ),
        "by_sub_type": dict(collections.Counter(r["sub_type"] for r in final_rows)),
        "unique_train_tools": len(train_tools),
        "pool_normalization": dict(conv_stats),
        "when2call_missing_param_pool": {"all": len(mp_all), "strict": len(mp_strict)},
        "heldout_test_rate_percent_gold_args": heldout_rate_rows,
        "zero_leakage_verified": {
            "tool_name_match": "canonical (lower / snake_case / separator-free x full / namespace head / tail)",
            "near_duplicate_pool_rows_excluded_jaccard_ge_0.6": near_dup_excluded,
            "official_bfcl_v4_single_turn_tool_overlap": 0,
            "official_bfcl_v4_single_turn_query_overlap": 0,
            "train_vs_frozen_val_test_tool_overlap": 0,
        },
        "sha256": {fn: v2._sha256_file(out_dir / fn) for fn in ("train.jsonl", "val.jsonl", "heldout_test_eval.jsonl")},
    }
    (out_dir / "dataset_v3_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
