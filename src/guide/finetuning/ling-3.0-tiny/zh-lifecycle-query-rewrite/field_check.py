"""Replay two frozen panels, with a full error ledger and paired intervals."""

from collections import Counter
from pathlib import Path
import random
from statistics import fmean

from evaluate import DECODE, history_baseline_queries, read_json, read_jsonl
from lifecycle_answer import Lifecycle, PAIRED, last_version
from prepare_data import BM25, ndcg
from release_lookup import DATA, lookup
from release_window import DIRECTORY as FIELD
from verify_pairs import check_hash, indexed


EXAM = Path(__file__).resolve().parent / 'reviewer-cases'
LOCKS = {
    FIELD: 'd5c7b531c24ab907dbcef27738e9cb9b5935f37e421decef0748a8b3943fe180',
    DATA: '65e906c962f2683cfc4b3adb1291d0ac6e1ee77fc1cb06d76a9bb37aa244ae98',
    EXAM: '1171c617314ec161f62237e5c0ac85f26655e03f42823219d7a20c1ebbcfbc29',
}


def dataset(folder):
    check_hash(folder / 'freeze.json', LOCKS[folder])
    for name, expected in read_json(folder / 'freeze.json').items():
        location = folder.parent if name.endswith('.py') else folder
        check_hash(location / ('protocol.txt' if name == 'protocol.md' else name), expected)
    rows = indexed(folder / 'inputs.jsonl')
    if any(set(row) != {'history', 'follow_up', 'id'} for row in rows.values()):
        raise ValueError('Unrecognized field in generation input')
    run = read_json(folder / 'run.json')
    reference = read_json(PAIRED / 'run.json')
    check_hash(folder / 'inputs.jsonl', run['inputs_sha256'])
    if (run['n'] != len(rows) or run['decode'] != DECODE or
            any(run[key] != reference[key] for key in ('model_revision', 'model_index_sha256', 'adapter_sha256'))):
        raise ValueError('Generation settings mismatch')
    outputs = {}
    for arm in ('base', 'v1'):
        check_hash(folder / f'{arm}.jsonl', run['arms'][arm]['sha256'])
        outputs[arm] = indexed(folder / f'{arm}.jsonl', rows)
    for ident, row in rows.items():
        queries = {'raw': row['follow_up'], **history_baseline_queries(row),
                   **{arm: records[ident]['rewrite'] for arm, records in outputs.items()}}
        yield ident, row, queries


def verdict(candidate, gold):
    if candidate is None:
        return 'empty'
    if candidate['project'] != gold['project']:
        return 'wrong_project'
    if candidate.get('tag', candidate.get('version')) != gold.get('tag', gold.get('version')):
        return 'wrong_version'
    if candidate.get('event') != gold.get('event'):
        return 'wrong_event'
    if candidate.get('date', candidate.get('published', '')[:10]) != gold.get('date', gold.get('published', '')[:10]):
        return 'wrong_date'
    return 'correct'


def grade(ranked, docs, gold, confirmed=None):
    outcome = verdict(docs[ranked[0]] if ranked else None, gold)
    result = {'ranked': ranked, 'outcome': outcome, 'ndcg10': ndcg(ranked, {gold['doc_id']: 1})}
    if confirmed is not None:
        result['answer'] = outcome if confirmed else 'abstain'
    return result


def releases():
    corpus = read_jsonl(DATA / 'corpus.jsonl')
    engine = BM25(corpus)
    docs = {doc['doc_id']: doc for doc in corpus}
    cases = indexed(DATA / 'cases.jsonl')
    labels = indexed(DATA / 'labels.jsonl', cases)
    if len(corpus) != len(docs) or len(corpus) != 1254:
        raise ValueError('Release index changed')
    for ident, row, queries in dataset(DATA):
        case, label = cases[ident], labels[ident]
        gold = docs[label['target']]
        if (gold['project'], gold['tag'], gold['published'][:10]) != (case['project'], label['tag'], label['date']):
            raise ValueError(f'Inconsistent release evidence for {ident}')
        values = {arm: grade(engine.rank(query), docs, gold) for arm, query in queries.items()}
        for arm, query in [('calendar', ''), ('lookup', ''), ('history_lookup', queries['history_all']),
                           ('base_lookup', queries['base']), ('v1_lookup', queries['v1'])]:
            result = lookup(corpus, case, row, query, calendar=arm == 'calendar')
            hits = [result['record']['doc_id']] if result['record'] else []
            values[arm] = {**grade(hits, docs, gold, result['confirmed']), 'reason': result['reason']}
            then = lookup(corpus, case, row, query, calendar=arm == 'calendar', as_of=case['asked'])
            if then['record'] and then['record']['published'] > case['asked']:
                raise ValueError('Future evidence leaked into the as-of answer')
            values[arm]['at_question'] = verdict(then['record'], gold) if then['confirmed'] else 'abstain'
        yield {'id': ident, 'project': case['project'], 'source': case['source'], 'basis': label['basis'],
               'target': label['target'], 'queries': queries, 'methods': values}


def challenge():
    search = Lifecycle()
    labels = indexed(EXAM / 'labels.jsonl')
    for ident, row, queries in dataset(EXAM):
        gold = search.docs[labels[ident]['target']]
        queries['last'] = last_version(search.engine, row)
        values = {}
        for arm, query in queries.items():
            result = search.answer(row, query)
            values[arm] = {**grade(result['ranked'], search.docs, gold, 'record' in result),
                           'reason': result['reason']}
            safe = search.resolve(row, query)
            values[arm]['after_review'] = verdict(safe['record'], gold) if 'record' in safe else 'abstain'
            target = f"{gold['project']} {gold['version']}"
            route = 'automatic' if 'record' in safe else 'missing'
            for key in ('choices', 'unverified_context_choices'):
                if target in safe.get(key, []):
                    route = key
                    confirmed = search.resolve(row, query, target, gold['event'])
                    if confirmed['record'] != gold:
                        raise ValueError('Confirmed record mismatch')
            values[arm]['target_available'] = route
        yield {'id': ident, 'project': gold['project'], 'target': gold['doc_id'], 'queries': queries, 'methods': values}


def paired(rows, control, key):
    def score(record):
        return float(record['outcome'] == 'correct') if key == 'top1' else record[key]
    deltas = [score(row['methods']['v1']) - score(row['methods'][control]) for row in rows]
    rng = random.Random(1213)
    draws = sorted(fmean(rng.choices(deltas, k=len(rows))) for _ in range(10_000))
    return {'delta': fmean(deltas), 'ci95': [draws[249], draws[9749]], 'wins': sum(diff > 0 for diff in deltas),
            'ties': deltas.count(0), 'losses': sum(diff < 0 for diff in deltas)}


def summarize(rows):
    if len({row['project'] for row in rows}) != len(rows):
        raise ValueError('Paired analysis expects one observation per project')
    results = {}
    for arm in rows[0]['methods']:
        values = [row['methods'][arm] for row in rows]
        results[arm] = {'ndcg10': fmean(item['ndcg10'] for item in values),
                        **{key: dict(Counter(item[key] for item in values))
                           for key in ('outcome', 'answer', 'at_question', 'after_review', 'target_available')
                           if key in values[0]}}
    controls = ['base', 'history_user', 'history_all'] + (['last'] if 'last' in results else [])
    return {'n': len(rows), 'methods': results,
            'v1_minus': {control: {key: paired(rows, control, key) for key in ('top1', 'ndcg10')}
                         for control in controls}}


def panels():
    public = list(releases())
    yield 'linked', [row for row in public if row['basis'] != 'inferred']
    yield 'all_issues', public
    yield 'reviewer', list(challenge())
