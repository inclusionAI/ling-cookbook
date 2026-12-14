"""Independent user evidence for optional, conservative lifecycle answers."""

import re

from evidence_search import constraints


NUMBER = re.compile(r'(?<![\d.])\d+(?:\.\d+)*(?![\d.])')
SWITCH = re.compile(r'从[^，。；！？\d]{0,28}(\d+(?:\.\d+)*)(?:\s*直接)?\s*'
                    r'(?:升级|跳|迁移|切换|升)(?:到|至)了?\s*[vV]?(\d+(?:\.\d+)*)')
BEFORE = re.compile(r'(?:升级|迁移|跳|切换)(?:之)?前|原版本')
AFTER = re.compile(r'(?:升级|迁移|跳|切换)(?:之)?后|目标版本')
BLOCK = re.compile(r'同时|各自|分别|对比|比较|哪个|哪些|二者|都要|还是|或者|排除|不是|并非|不查|不要')
CONTRACT = re.compile(r'商业|付费|延保|合同|厂商|长期支持|LTS|维护模式|最新补丁', re.I)
CORRECTION = re.compile(r'(?:实际(?:用|运行|跑)?|实测|查到|核实|确认为|更正为|应为)(?:的)?(?:是)?\s*[vV]?(\d+(?:\.\d+)*)')
SUPPORT_END = re.compile(r'结束(?:官方|社区|上游)?(?:支持|维护)|不再(?:提供|给它做)?(?:维护|支持)|不再受上游支持')
STABLE = re.compile(r'首次(?:上|进入)稳定|第一(?:次|个).*稳定|正式出|首个正式')


def decision(search, dialogue):
    """Extract one supported date request using user turns only. Ignore all rewrites."""
    question = dialogue['follow_up']
    if BLOCK.search(question) or CONTRACT.search(question):
        return None
    event, period = constraints(question)
    if event is None:
        end, start = bool(SUPPORT_END.search(question)), bool(STABLE.search(question))
        if end != start:
            event = 'eol' if end else 'release'
    if not event or period or re.search(r'\d{4}\s*年|之前.*之后|不晚于|不早于', question):
        return None
    turns = [turn['content'] for turn in dialogue['history'] if turn['role'] == 'user']
    visible = ' '.join(turns + [question])
    options, _ = search.options(visible)
    if not options:
        return None
    entities = {tuple(option.rsplit(' ', 1)) for option in options}
    projects = {name for name, version in entities}
    direct = search.engine.mentions(question)
    if direct:
        if len(direct) != 1 or not direct <= entities:
            return None
        return (*next(iter(direct)), event, 'direct')
    if NUMBER.search(question) or len(projects) != 1:
        return None
    project = next(iter(projects))
    candidates = set()
    anchor = search.engine.anchor(dialogue['history'], question)
    if anchor and anchor in entities:
        candidates.add((*anchor, 'scope'))
    before, after = bool(BEFORE.search(question)), bool(AFTER.search(question))
    if before != after:
        changes = SWITCH.findall(' '.join(turns))
        if len(changes) != 1:
            return None
        version = changes[0][int(after)]
        if (project, version) not in entities:
            return None
        candidates.add((project, version, 'direction'))
    if turns and not (before or after) and not re.search(r'旧版|前者|后者|另一|原来|之前|以前|此前|升级前', question):
        corrections = CORRECTION.findall(turns[-1])
        if (len(corrections) == 1 and len(set(NUMBER.findall(turns[-1]))) == 1
                and (project, corrections[0]) in entities):
            candidates.add((project, corrections[0], 'correction'))
    if len(entities) == 1 and len(set(NUMBER.findall(visible))) == 1:
        entity = next(iter(entities))
        if entity in search.engine.mentions(visible):
            candidates.add((*entity, 'single'))
    if len({item[:2] for item in candidates}) != 1:
        return None
    name, version, evidence = sorted(candidates)[0]
    return name, version, event, evidence


def check(search, dialogue, query, *, evidence=None, rule_only=False):
    """For ranked methods require the raw first hit to independently match the same fact."""
    evidence = evidence or decision(search, dialogue)
    if not evidence:
        return None
    project, version, event, signal = evidence
    doc = search.index.get((project, version, event))
    if not doc:
        return None
    if not rule_only:
        if not query.strip() or search.engine.rank(query, depth=1) != [doc['doc_id']]:
            return None
        entities = search.engine.mentions(query)
        if len(entities) == 1 and (project, version) not in entities:
            return None
        proposed = constraints(query)[0]
        if proposed and proposed != event:
            return None
    source = search.sources[project]
    return {'record': doc, 'source': source['snapshot'], 'policy': source['policy'], 'evidence': signal,
            'reason': 'rule_only' if rule_only else 'independent_agreement'}


def prompted(search, dialogue, query, *, rule_only=False):
    answer = check(search, dialogue, query, rule_only=rule_only)
    if answer:
        return answer
    user = ' '.join(turn['content'] for turn in dialogue['history'] if turn['role'] == 'user')
    all_turns = ' '.join(turn['content'] for turn in dialogue['history'])
    choices, _ = search.options(user + ' ' + dialogue['follow_up'])
    context, _ = search.options(all_turns + ' ' + dialogue['follow_up'])
    return {'reason': 'confirm_version_and_event', 'choices': choices,
            'unverified_context_choices': sorted(set(context) - set(choices))}
