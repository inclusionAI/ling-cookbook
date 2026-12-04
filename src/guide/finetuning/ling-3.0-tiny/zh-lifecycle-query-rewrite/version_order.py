# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Conservatively resolve an explicitly numbered software version in dialogue."""
from __future__ import annotations

import re

VERSION = re.compile(
    r"(?<![A-Za-z0-9.])(?P<project>PostgreSQL|\.NET(?:\s+Core)?|Node\.js|Python)"
    r"\s*v?(?P<version>\d+(?:\.\d+)*)(?![A-Za-z0-9_]|\.\d)",
    re.IGNORECASE,
)
ORDINAL = re.compile(
    r"第(?P<number>[一二三123])[个项条行]|前者|后者"
)
REFERENCE_END = re.compile(r"^(?:$|[\s，,。；;？?！!、：:]|的)")
REFERENCE_START = re.compile(
    r"(?:^|[，,。；;？?！!])\s*(?:请|那就)?\s*$"
    r"|(?:回到|切回|改成|改查|改看|说|查|看|用|按|填|选|处理|核对)\s*$"
)
NEGATION = re.compile(r"别|不要|不必|不用|不再|排除|跳过|而非|不是")
CLAUSE_BOUNDARY = re.compile(r"[，,。；;？?！!]")
POSITION = {"一": 0, "1": 0, "二": 1, "2": 1, "三": 2, "3": 2, "前者": 0, "后者": 1}


def version_key(match: re.Match[str]) -> tuple[str, str]:
    project = match["project"].casefold()
    if project.startswith(".net"):
        project = ".net"
    return project, match["version"]


def named_versions(text: str) -> tuple[tuple[str, str], ...]:
    """Return the distinct version identifiers in their order of mention."""
    return tuple(dict.fromkeys(version_key(match) for match in VERSION.finditer(text)))


def correct_version_order(history: list[dict[str, str]], follow_up: str, rewrite: str) -> str:
    """Correct one wrong in-list version when the latest user has a clear ordinal."""
    if VERSION.search(follow_up):
        return rewrite
    references = [
        match for match in ORDINAL.finditer(follow_up)
        if REFERENCE_END.match(follow_up[match.end():])
    ]
    if len(references) != 1:
        return rewrite
    reference = references[0]
    prefix = follow_up[:reference.start()]
    if not REFERENCE_START.search(prefix) or NEGATION.search(CLAUSE_BOUNDARY.split(prefix)[-1]):
        return rewrite

    intervening_mentions = set()
    for message in reversed(history):
        if message["role"] != "user":
            continue
        content = message["content"]
        entities = {}
        for match in VERSION.finditer(content):
            entities.setdefault(version_key(match), match)
        if len(entities) >= 2:
            last_version = list(entities.values())[-1]
            if ORDINAL.search(content, 0, last_version.start()):
                return rewrite
            break
        intervening_mentions.update(entities)
    else:
        return rewrite
    if len(entities) > 3 or len({project for project, _ in entities}) != 1:
        return rewrite
    if intervening_mentions - entities.keys():
        return rewrite

    reference_word = reference["number"] or reference.group()
    if reference_word in ("前者", "后者") and len(entities) != 2:
        return rewrite
    position = POSITION[reference_word]
    if position >= len(entities):
        return rewrite
    target_key, target = list(entities.items())[position]
    mentions = list(VERSION.finditer(rewrite))
    if len(mentions) != 1:
        return rewrite
    mention = mentions[0]
    actual_key = version_key(mention)
    if actual_key not in entities or actual_key == target_key:
        return rewrite
    return rewrite[:mention.start()] + target.group() + rewrite[mention.end():]
