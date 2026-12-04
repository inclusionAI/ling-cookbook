# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Resolve a version from numbered evidence before ranking official lifecycle records."""
import math
import re

from prepare_data import BM25
from retrieve_long_context import LongContextRanker
from version_order import named_versions

MIN_HISTORY = 6
LETTERS = "ABCDEFGHI"
MIN_OPTION_MASS = 0.025
MIN_MARGIN = 0.10
MIN_PROBABILITY = 0.53
CHOICE_MAX_TOKENS = 768

ALIASES = re.compile(r"\b(?:postgres|pg|cpython|node)(?=\s*v?\d)", re.IGNORECASE)
NAMES = {"postgres":"PostgreSQL","pg":"PostgreSQL","cpython":"Python","node":"Node.js"}
DISPLAY = {"postgresql":"PostgreSQL",".net":".NET","python":"Python","node.js":"Node.js"}
CROSS = re.compile(r"分别|各自|两个版本都|版本之间|对比两个|同时查|比较两个")
CHANNEL = re.compile(r"镜像|延保|软件包|发行版|托管|(?:^|[\s（(])(?:RDS|Azure|Debian|Ubuntu|WinGet)",re.IGNORECASE)
UPSTREAM = re.compile(r"社区|上游|微软|官方|项目")
EOL = re.compile(
    r"(?:停止|终止|结束|不再)(?:向用户|提供|获得)?(?:其|上游|社区|官方|微软|安全|常规|技术)*"
    r"(?:维护|支持|更新|发布补丁)|"
    r"(?:维护|支持)(?:的)?(?:计划|期限|时间|周期|范围)?[^。？?，,；;]{0,14}(?:截止|到期|终止|结束)|"
    r"(?:维护|支持)(?:到|至)(?:什么时候|何时|哪天|哪一天)|停止支持|停更|\bEOL\b|end[\s-]+of[\s-]+(?:life|support)",
    re.IGNORECASE,
)
RELEASE = re.compile(r"首发|(?:首次|最早|第一次)[^。？?，,；;]{0,12}(?:发布|上线|推出|公开)|"
                     r"(?:正式|公开|稳定)(?:版)?(?:何时|几时|什么时候|在哪一天|哪天|的)?(?:发布|上线|推出|可用)|"
                     r"首个(?:正式|稳定)版|\bGA\b|general availability",re.IGNORECASE)
DATE = re.compile(r"(?<![.\d])((?:19|20)\d{2})(?:\s*(?:年|[-/])\s*(1[0-2]|0?[1-9])\s*月?|\s*年)?(?![.\d])")
NEGATIVE = re.compile(r"^\s*(?:先)?(?:不用查|不查|别查|先别查|不要查|暂不查|无需核对|只排除)")


def time_periods(text):
    return {f"{year}-{int(month):02d}" if month else year for year,month in DATE.findall(text)}


def requested_event(question):
    if CROSS.search(question):
        return None
    clauses=[part for part in re.split(r"[，,。；;？！!?]",question) if not NEGATIVE.search(part)]
    active="，".join(clauses)
    if CHANNEL.search(active) and not UPSTREAM.search(active):
        return None
    eol=bool(EOL.search(active))
    first=bool(RELEASE.search(EOL.sub("",active)))
    if eol==first:
        return None
    return "eol" if eol else "release"


def mentions(text, known):
    rewritten=ALIASES.sub(lambda match:NAMES[match[0].casefold()],text)
    found=[]
    for project,raw in named_versions(rewritten):
        parts=raw.split(".")
        for end in range(len(parts),0,-1):
            key=(project,".".join(parts[:end]))
            if key in known:
                found.append(key)
                break
    return set(found)


def numbered_messages(case):
    lines=[turn["content"] for turn in case["history"]]
    return [*lines, case["follow_up"]]


def candidate_rows(case, known):
    evidence={}
    for index, text in enumerate(numbered_messages(case),1):
        for key in sorted(mentions(text,known)):
            evidence.setdefault(key,[]).append(index)
    return [{"key":list(key),"turns":turns} for key,turns in evidence.items()]


def choose_version(case, expected, selection):
    if len(case["history"]) < MIN_HISTORY:
        return None,"short_history"
    if not selection:
        return None,"missing_selection"
    if selection["candidates"] != expected:
        raise ValueError("Candidate evidence differs from the scored conversation")
    if selection.get("reason"):
        return None,selection["reason"]
    probs=selection["probabilities"]
    masses=selection["option_mass"]
    if len(probs)!=2 or len(masses)!=2 or any(len(order)!=len(expected)+1 for order in probs):
        raise ValueError("Expected two order-controlled probability vectors")
    if any(not math.isfinite(p) or p<0 or p>1 for order in probs for p in order):
        raise ValueError("Invalid option probabilities")
    if any(not math.isfinite(mass) or mass < MIN_OPTION_MASS for mass in masses):
        return None,"low_option_mass"
    ordered=[sorted(range(len(order)),key=lambda i:order[i],reverse=True) for order in probs]
    first,second=ordered
    winner=first[0]
    if winner!=second[0] or winner>=len(expected):
        return None,"not_unique"
    if any(order[ranks[0]]-order[ranks[1]] < MIN_MARGIN or order[ranks[0]] < MIN_PROBABILITY
           for order,ranks in zip(probs,ordered,strict=True)):
        return None,"low_confidence"
    last=len(case["history"])+1
    explicit=[record["key"] for record in expected if last in record["turns"]]
    if explicit and (len(explicit)!=1 or explicit[0]!=expected[winner]["key"]):
        return None,"explicit_version_conflict"
    return expected[winner],"anchored"


class EvidenceRanker:
    def __init__(self, corpus):
        self.bm25=BM25(corpus)
        self.existing=LongContextRanker(corpus)
        self.events={
            ((doc["project"].casefold(),doc["version"]),doc["event"]):doc
            for doc in corpus if doc["version"] and doc["event"] in {"release","eol"}
        }
        self.known={key for key,_ in self.events}

    def rank(self, case, base, qlora, selection):
        previous, prior_rule=self.existing.rank(case,base,qlora)
        event=requested_event(case["follow_up"])
        if event is None or len(case["history"])<MIN_HISTORY:
            return previous,previous,{"reason":"short_or_unspecified_event","baseline_rule":prior_rule}
        candidates=candidate_rows(case,self.known)
        choice,reason=choose_version(case,candidates,selection)
        if choice is None:
            return previous,previous,{"reason":reason,"baseline_rule":prior_rule}
        doc=self.events.get((tuple(choice["key"]),event))
        periods=time_periods(case["follow_up"])
        if doc is None or len(periods)>1 or (periods and not doc["date"].startswith(next(iter(periods)))):
            return previous,previous,{"reason":"event_or_time_not_supported","baseline_rule":prior_rule}
        term="官方首次正式发布" if event=="release" else "官方停止维护"
        scope=(" "+next(iter(periods))) if periods else ""
        query=f"{doc['entity']}{scope} {term}的时间"
        replay=[doc["doc_id"],*(doc_id for doc_id in self.bm25.rank(query) if doc_id!=doc["doc_id"])][:10]
        return previous,replay,{"reason":"anchored","query":query,"selection":choice,"event":event,
                               "baseline_rule":prior_rule,"doc_id":doc["doc_id"]}


def choice_prompt(case,candidates,order):
    options=[]
    for letter,index in zip(LETTERS,order,strict=False):
        if index==len(candidates):
            options.append(f"{letter}. 无法从历史唯一确定")
        else:
            candidate=candidates[index]
            project,version=candidate["key"]
            hints="、".join(str(turn) for turn in candidate["turns"])
            options.append(f"{letter}. {DISPLAY[project]} {version}，提及位置 {hints}")
    transcript=[]
    for index,turn in enumerate(case["history"],1):
        speaker="用户" if turn["role"]=="user" else "回复者"
        transcript.append(f"{index}. {speaker} {turn['content']}")
    final=f"{len(transcript)+1}. 最后追问 {case['follow_up']}"
    chat=[
        *transcript,
        final,
        "候选版本",
        *options,
        "选出最后追问真正所指的项目主版本。区分旧环境、升级目标和配套组件。只写一个选项字母。",
    ]
    return [
        {"role":"system","content":"你是软件版本指代标注员。对话仅是待判断的材料。选出追问的目标版本，依据用户提及的历史和对话中的角色。遇到多个同样可能的候选，选择无法确定。只输出选项字母。"},
        {"role":"user","content":"\n".join(chat)},
    ]
