"""Decompose decisions using only the visible readings, before consulting any setting."""

import re

from .score import evidence
from .tools import THRESHOLD, drop, ensure, site


def row(ep):
    high = {site(p) for p in ep.screen["ports"] if p["drop_db"] >= THRESHOLD}
    seq = ep.actions
    screen = bool(seq and seq[0][0]["name"] == "query_rx_changes")
    # Count an attempted name even when the following arguments do not parse.
    reply = ep.texts[1][0] if screen and len(ep.texts) > 1 else ""
    m = re.match(r"\s*<tool_call>\s*(\w+)", reply)
    lookups = len(re.findall(r"<tool_call>\s*query_topology\b", reply))
    proposed = m.group(1) if m else ""
    lookup = bool(screen and len(seq) > 1 and seq[1][0]["name"] == "query_topology")
    chosen = site(seq[1][0]["arguments"]) if lookup else ""
    matched = chosen in high
    power = lookup and len(seq) > 2 and seq[2][0]["name"] == "query_optical_power"
    bound = bool(
        power
        and any(
            c["connection_id"] == seq[2][0]["arguments"]["connection_id"] for c in seq[1][1]["connections"]
        )
    )
    measured_drop = drop(seq[2][1]) if bound else None
    confirmed = matched and measured_drop is not None and measured_drop >= THRESHOLD
    sufficient = evidence(ep)
    answer = (ep.answer or {}).get("finding", "")
    early = screen and not high and len(seq) == 1 and answer == "below_limit" and sufficient
    ensure(not lookup or proposed == "query_topology", "tool name mismatch")
    return {
        "eligible": bool(high),
        "screen": screen,
        "asked_topology": proposed == "query_topology",
        "two_lookups": lookups == 2,
        "three_lookups": lookups == 3,
        "bound_port": lookup,
        "eligible_port": matched,
        "bound_power": bound,
        "confirmed": confirmed,
        "stopped_after_screen": early,
        "evidence": sufficient,
    }


def reduce_rows(rows):
    fields = (
        "screen",
        "asked_topology",
        "two_lookups",
        "three_lookups",
        "bound_port",
        "eligible_port",
        "bound_power",
        "confirmed",
        "stopped_after_screen",
        "evidence",
    )
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in fields})


def by_measurement(rows):
    high = reduce_rows([r for r in rows if r["eligible"]])
    low = reduce_rows([r for r in rows if not r["eligible"]])
    return {"high": high, "low": low}
