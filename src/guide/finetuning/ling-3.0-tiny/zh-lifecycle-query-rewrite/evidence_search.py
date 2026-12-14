"""Search lifecycle records using version mentions, event cues and calendar constraints."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
from statistics import fmean

from context_rank import ContextRanker, UNSAFE
from evaluate import history_baseline_queries, read_json, read_jsonl, write_json, write_jsonl
from prepare_data import ndcg


TRANSFER = Path(__file__).resolve().parent / 'review-transfer'
EVENTS = {
    'eol': r'停维|停更|停止|终止|退役|退出|到期|终点|截止|最后|维护.*(?:结束|到哪|多久)|支持.*(?:结束|到哪|多久)',
    'release': r'发布|首发|正式版|转正式|问世|面世|发行|上线|第一次|头一|初次|最初|首次',
}
PERIOD = re.compile(r'(?<!\d)((?:19|20)\d{2})\s*年(?:\s*(0?[1-9]|1[012])\s*月)?')


def constraints(question):
    matches = [name for name, pattern in EVENTS.items() if re.search(pattern, question)]
    if re.search(r'最新补丁|最近.*补丁|长期支持|LTS|进入维护|维护模式', question, re.I):
        matches = []
    dates = {year + (f'-{int(month):02}' if month else '') for year, month in PERIOD.findall(question)}
    period = dates.pop() if len(dates) == 1 and not re.search('之前|之后|以前|以后|不早于|不晚于', question) else None
    return matches[0] if len(matches) == 1 else None, period


def reciprocal(*rankings):
    scores = Counter()
    for ranking in rankings:
        for position, ident in enumerate(ranking, start=1):
            scores[ident] += 1 / (60 + position)
    return sorted(scores, key=lambda ident: (-scores[ident], ident))


class EvidenceSearch:
    def __init__(self, corpus):
        if not corpus:
            raise ValueError('Empty corpus')
        self.ranker = ContextRanker(corpus)
        self.docs = {doc['doc_id']: doc for doc in corpus}

    def search(self, history, question, rewrite=''):
        history_query = history_baseline_queries({'history': history, 'follow_up': question})['history_user']
        lexical = self.ranker.rank(history_query, depth=len(self.docs))
        generated = self.ranker.rank(rewrite, depth=len(self.docs)) if rewrite else []
        merged = reciprocal(lexical, generated)
        direct = self.ranker.mentions(question)
        turns = defaultdict(list)
        for position, turn in enumerate(history, start=1):
            for mention in self.ranker.mentions(turn['content']):
                turns[mention].append(position)
        supported = (direct or set(turns)) & self.ranker.known
        event, period = constraints(question)
        details = {'event': event, 'period': period, 'mentions': [
            {'project': project, 'version': version, 'turns': turns.get((project, version), [])}
            for project, version in sorted(supported)]}
        if not supported or len(direct) > 1 or UNSAFE.search(question):
            return {**details, 'mode': 'lexical_fallback', 'ranking': merged[:10]}
        prediction = self.ranker.mentions(rewrite)
        focus = prediction & supported if len(prediction) == 1 else set()
        candidates = [ident for ident, entity in self.ranker.by_id.items() if entity in supported]
        order = {ident: index for index, ident in enumerate(merged)}

        def key(ident):
            doc = self.docs[ident]
            return (event is not None and doc['event'] != event,
                    period is not None and not (doc.get('date') or '').startswith(period),
                    self.ranker.by_id[ident] not in focus, order.get(ident, len(order)), ident)

        prioritized = sorted(candidates, key=key)
        seen = set(prioritized)
        ranked = prioritized + [ident for ident in merged if ident not in seen]
        return {**details, 'mode': 'mentioned_versions', 'ranking': ranked[:10]}


def diagnose(corpus, cases, predictions):
    engine = EvidenceSearch(corpus)
    by_id = {row['id']: row['queries'] for row in predictions}
    if (not cases or len(by_id) != len(predictions) or len(by_id) != len(cases)
            or by_id.keys() != {case['id'] for case in cases}):
        raise ValueError('Cases and predictions must have matching, unique IDs')
    for case in cases:
        ident = case['id']
        rewrites = by_id[ident]
        history, question = case['history'], case['follow_up']
        queries = {'raw': question, **history_baseline_queries(case), 'base': rewrites['base'], 'v1': rewrites['v1']}
        ranks = {name: engine.ranker.rank(query) for name, query in queries.items()}
        ranks['base_history_fusion'] = reciprocal(ranks['base'], ranks['history_user'])[:10]
        evidence = engine.search(history, question)
        ranks['evidence_only'] = evidence.pop('ranking')
        for arm in ('base', 'v1'):
            ranks[arm + '_evidence'] = engine.search(history, question, rewrites[arm])['ranking']
        scores = {name: ndcg(ranking, case['relevance']) for name, ranking in ranks.items()}
        yield {'id': ident, 'topic': case.get('topic_id', ident), 'evidence': evidence,
               'scores': scores, 'ranked': ranks}


def describe(rows):
    topics = defaultdict(list)
    for row in rows:
        topics[row['topic']].append(row['scores'])
    results = {}
    for name in rows[0]['scores']:
        worst = [min(values[name] for values in group) for group in topics.values()]
        results[name] = {'ndcg10': fmean(row['scores'][name] for row in rows),
                         'mean_topic_min': fmean(worst), 'topics_all_top10': sum(score > 0 for score in worst)}
    return {'queries': len(rows), 'topics': len(topics), 'methods': results}


def transfer_contrasts(rows):
    topics = defaultdict(list)
    for row in rows:
        topics[row['topic']].append(row['scores'])
    contrasts = {}
    for control in ('v1', 'base_history_fusion', 'evidence_only', 'base_evidence'):
        deltas = [fmean(item['v1_evidence'] - item[control] for item in group) for group in topics.values()]
        rng = random.Random(20261212)
        samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(10_000))
        contrasts[control] = {'mean_delta': fmean(deltas), 'topic_ci95': [samples[249], samples[9749]]}
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dialogue', type=Path)
    parser.add_argument('--query', default='', help='Optional model rewrite for a single dialogue')
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.dialogue:
        if not args.corpus:
            parser.error('--dialogue requires --corpus')
        engine = EvidenceSearch(read_jsonl(args.corpus))
        case = read_json(args.dialogue)
        result = engine.search(case['history'], case['follow_up'], args.query)
        result['candidates'] = [engine.docs[ident] for ident in result.pop('ranking')]
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.corpus or args.query:
        parser.error('Use --dialogue for a custom search')
    rows = list(diagnose(read_jsonl(TRANSFER / 'transfer-corpus.jsonl'), read_jsonl(TRANSFER / 'transfer-cases.jsonl'),
                         read_jsonl(TRANSFER / 'predictions.jsonl')))
    report = describe(rows)
    report['exploratory_v1_evidence_vs'] = transfer_contrasts(rows)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / 'summary.json', report)
        write_jsonl(args.output / 'rankings.jsonl', rows)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
