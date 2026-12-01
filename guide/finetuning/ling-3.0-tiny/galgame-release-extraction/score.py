"""Dataset checks and replayable CPU-only scoring for release extraction."""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
import unicodedata

FIELDS = ("game", "platform", "region", "language", "edition",
          "state", "old_date", "date", "precision")
ENUM = {
    "platform": {None, "Steam", "Switch", "PS5", "DLsite", "Windows"},
    "region": {None, "JP", "CN", "TW", "GLOBAL"},
    "language": {None, "ja", "zh-Hans", "zh-Hant", "en"},
    "edition": {None, "physical", "digital"},
    "state": {"announced", "delayed", "unchanged", "tbd"},
    "precision": {"day", "month", "season", "unknown"},
}
STATUS = {"extracted", "no_release_event", "needs_review"}
SYS = """从公告正文抽取正式发售事件，只输出 JSON 对象 {"status":...,"events":[...]}。
status 取 extracted、no_release_event（PV、预约、体验版、周边等）、needs_review（仅图中有发售信息等）。后二者 events 为空。
同一作品分别记录每个平台、地域、语言版本的发售安排。每个事件字段固定为
game（作品名），platform（Steam/Switch/PS5/DLsite/Windows），region（JP/CN/TW/GLOBAL），language（ja/zh-Hans/zh-Hant/en），edition（physical/digital），state（announced/delayed/unchanged/tbd），old_date，date，precision（day/month/season/unknown），evidence。
无明示的平台、地域、语言、版型用 null，Steam 不能推断为全球或数字版。年月日 YYYY-MM-DD，月份 YYYY-MM，季节 YYYY-spring/summer/autumn/winter。未知日期用 null 和 unknown。只有明确的原日程填 old_date。待定是 tbd，明确延期但新日期未定是 delayed。evidence 必须是支撑该事件的正文连续引句。忽略预告片、预约和试玩的日期。"""


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: expected nonempty rows with unique IDs")
    return rows


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize(value):
    return unicodedata.normalize("NFKC", value).strip()


def evidence_text(value):
    return "".join(normalize(value).split())


def version_key(event):
    game = normalize(event.get("game") or "").strip("《》『』「」")
    return (game, *(event.get(key) for key in FIELDS[1:5]))


def check_date(value, precision):
    if value is None:
        return precision == "unknown"
    if not isinstance(value, str):
        return False
    if precision == "day":
        try:
            return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)) and bool(date.fromisoformat(value))
        except ValueError:
            return False
    if precision == "month":
        return bool(re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value))
    if precision == "season":
        return bool(re.fullmatch(r"\d{4}-(spring|summer|autumn|winter)", value))
    return False


def parse_gold(answer, text, *, require_evidence=True):
    if not isinstance(answer, dict) or set(answer) != {"status", "events"}:
        raise ValueError("Expected status and events")
    status, events = answer["status"], answer["events"]
    if not isinstance(status, str) or status not in STATUS or not isinstance(events, list):
        raise ValueError("Unknown status or non-list events")
    if (status == "extracted") != bool(events):
        raise ValueError("Status and event count disagree")
    keys = []
    present = 0
    for event in events:
        if not isinstance(event, dict) or set(event) != {*FIELDS, "evidence"}:
            raise ValueError("Invalid event fields")
        name = event["game"]
        if not isinstance(name, str) or not normalize(name).strip("《》『』「」"):
            raise ValueError("Invalid game name")
        for key, choices in ENUM.items():
            if event[key] is not None and not isinstance(event[key], str):
                raise ValueError(f"Invalid {key}")
            if event[key] not in choices:
                raise ValueError(f"Invalid {key}")
        if not check_date(event["date"], event["precision"]):
            raise ValueError("Date and precision disagree")
        old = event["old_date"]
        if old is not None and not check_date(old, "day"):
            raise ValueError("Invalid old_date")
        if event["state"] == "tbd" and event["date"] is not None:
            raise ValueError("Pending version has an invented date")
        quote = event["evidence"]
        if not isinstance(quote, str) or not evidence_text(quote):
            raise ValueError("Missing evidence")
        grounded = evidence_text(quote) in evidence_text(text)
        if require_evidence and not grounded:
            raise ValueError("Evidence absent from source")
        present += grounded
        keys.append((*version_key(event), *(event[key] for key in FIELDS[5:])))
    return status, Counter(keys), present


def validate(rows):
    for row in rows:
        try:
            date.fromisoformat(row["published_at"])
            parse_gold(row["expected"], row["text"])
        except (TypeError, ValueError, KeyError) as err:
            raise ValueError(f"{row['id']}: {err}") from err


def evaluate(rows, predictions):
    validate(rows)
    by_id = {r["id"]: r["output"] for r in predictions}
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("Gold and prediction IDs differ")
    stats = Counter()
    details = []
    for row in rows:
        ref_status, ref, _ = parse_gold(row["expected"], row["text"])
        row_id = row["id"]
        undated_scopes = {event[:5] for event in ref
                          if event[5] in {"tbd", "delayed"} and event[7] is None}
        stats["gold_events"] += ref.total()
        stats["gold_undated_scopes"] += len(undated_scopes)
        stats["gold_negative"] += int(ref_status == "no_release_event")
        try:
            answer = json.loads(by_id[row_id])
            stats["valid_json"] += 1
            if isinstance(answer, dict) and isinstance(answer.get("events"), list):
                for e in answer["events"]:
                    if not isinstance(e, dict) or e.get("date") is None:
                        continue
                    if e.get("state") == "tbd":
                        stats["tbd_dates"] += 1
                    if all(isinstance(e.get(key), str) or e.get(key) is None for key in FIELDS[:5]):
                        if version_key(e) in undated_scopes:
                            stats["dates_on_undated_scopes"] += 1
            actual_status, events, present = parse_gold(answer, row["text"], require_evidence=False)
        except (TypeError, ValueError, KeyError) as err:
            stats["invalid_outputs"] += 1
            details.append({"id": row_id, "valid": False, "reason": str(err)})
            continue
        hit = (ref & events).total()
        exact = int(actual_status == ref_status and ref == events)
        mis_scoped = sum(
            n for e, n in (events - ref).items()
            if any(e[0] == gold[0] and e[1:5] != gold[1:5] and e[7] == gold[7]
                   and e[7] is not None for gold in ref)
        )
        stats.update(predicted_events=events.total(), matched_events=hit,
                     status_correct=int(actual_status == ref_status), exact_cases=exact,
                     evidence_found=present, negative_false_positive=int(
                         ref_status == "no_release_event" and bool(events)), mis_scoped=mis_scoped)
        details.append({"id": row_id, "valid": True, "exact": bool(exact), "matched_events": hit})
    denom = stats["gold_events"] + stats["predicted_events"]
    return {
        "cases": len(rows), "event_f1": 2 * stats["matched_events"] / denom if denom else None,
        **{key: stats[key] for key in (
            "gold_events", "predicted_events", "matched_events", "valid_json",
            "invalid_outputs", "status_correct", "exact_cases", "evidence_found",
            "gold_negative", "negative_false_positive", "mis_scoped", "tbd_dates",
            "gold_undated_scopes", "dates_on_undated_scopes")},
        "details": details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("predictions", type=Path, nargs="?")
    args = parser.parse_args()
    gold = read_rows(args.gold)
    if args.predictions:
        print(json.dumps(evaluate(gold, read_rows(args.predictions)), indent=2, ensure_ascii=False))
    else:
        validate(gold)
        print(f"Validated {len(gold)} records")
