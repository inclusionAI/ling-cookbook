"""Measure selective answering separately from ungated ranking quality."""

from collections import Counter
from statistics import fmean

from confirmation import check, decision
from evaluate import history_baseline_queries, read_jsonl, write_jsonl
from field_check import EXAM, FIELD, dataset, grade, indexed
from lifecycle_answer import Lifecycle, PAIRED, last_version
from prepare_data import BM25
from release_lookup import lookup
from release_window import lookup_line


def count(rows, key):
    counts = Counter(rows)
    return {name: counts[name] for name in key}


def rate(rows, methods):
    return {arm: count((row[arm] for row in rows), ('correct', 'wrong', 'confirm', 'unavailable'))
            for arm in methods}


def answer_status(record, gold):
    if not record:
        return 'confirm'
    return 'correct' if gold and record['doc_id'] == gold['doc_id'] else 'wrong'


def lifecycle_panel(folder, output):
    search = Lifecycle()
    inputs = indexed(folder / 'inputs.jsonl')
    labels = indexed(folder / 'labels.jsonl', inputs)
    rewrites = {arm: indexed(folder / f'{arm}.jsonl', inputs) for arm in ('base', 'v1')}
    records = []
    for ident, row in inputs.items():
        gold = search.docs[labels[ident]['target']]
        queries = {**history_baseline_queries(row), 'last': last_version(search.engine, row),
                   **{arm: data[ident]['rewrite'] for arm, data in rewrites.items()}}
        evidence = decision(search, row)
        evidence_only = check(search, row, '', evidence=evidence, rule_only=True) if evidence else None
        values = {'rule': answer_status((evidence_only or {}).get('record'), gold)}
        for arm, query in queries.items():
            if arm == 'v1':
                previous = search.resolve(row, query)
                values['strict_v1'] = answer_status(previous.get('record'), gold)
            answer = check(search, row, query, evidence=evidence) if evidence else None
            values[arm] = answer_status((answer or {}).get('record'), gold)
        records.append({'id': ident, 'evidence': evidence, 'target': gold['doc_id'], 'values': values})
    write_jsonl(output / (folder.name + '-coverage.jsonl'), records)
    return {'n': len(records), 'answers': rate([row['values'] for row in records], records[0]['values'])}


def public_panel(output):
    corpus = read_jsonl(FIELD / 'corpus.jsonl')
    docs = {doc['doc_id']: doc for doc in corpus}
    cases = indexed(FIELD / 'cases.jsonl')
    labels = indexed(FIELD / 'labels.jsonl', cases)
    if len(docs) != len(corpus) or len({item['project'] for item in cases.values()}) != len(cases):
        raise ValueError('Need unique records and one question per repository')
    engine = BM25(corpus)
    rows = []
    for ident, dialogue, queries in dataset(FIELD):
        case, label = cases[ident], labels[ident]
        gold = docs[label['target']] if label['target'] is not None else None
        if gold and (gold['project'] != case['project'] or gold['tag'] != label['tag']):
            raise ValueError('Release tag does not match the source')
        ranked = {name: grade(engine.rank(query), docs, gold) for name, query in queries.items()} if gold else {}
        methods = {'strict': '', 'no_model': '', 'history_all': queries['history_all'],
                   'base': queries['base'], 'v1': queries['v1']}
        outcomes, details = {}, {}
        for arm, query in methods.items():
            choose = lookup if arm == 'strict' else lookup_line
            result = choose(corpus, case, dialogue, query)
            then = choose(corpus, case, dialogue, query, as_of=case['asked'])
            if then.get('record') and then['record']['published'] > case['asked']:
                raise ValueError(f'Future record at question time: {ident}')
            rec = result.get('record') if result['confirmed'] else None
            outcomes[arm] = ('unavailable' if result['reason'] == 'not_in_snapshot'
                             else answer_status(rec, gold))
            details[arm] = {'reason': result['reason'], 'returned': rec['doc_id'] if rec else None,
                            'at_question': answer_status(then.get('record') if then['confirmed'] else None, gold)}
        rows.append({'id': ident, 'project': case['project'], 'source': case['source'], 'target': label['target'],
                     'queries': queries, 'ranking': ranked, 'answers': outcomes, 'details': details})
    positive = [row for row in rows if row['target']]
    negative = [row for row in rows if not row['target']]
    if (len(positive), len(negative)) != (13, 6):
        raise ValueError('Expected 13 documented and six missing release tags')
    write_jsonl(output / 'field.jsonl', rows)
    return {'n': len(rows), 'available': len(positive), 'missing': len(negative), 'documents': len(corpus),
            'answers': rate([row['answers'] for row in rows], methods),
            'available_answers': rate([row['answers'] for row in positive], methods),
            'missing_answers': rate([row['answers'] for row in negative], methods),
            'at_question': rate([{arm: row['details'][arm]['at_question'] for arm in methods} for row in rows], methods),
            'ranking': {arm: {'top1': sum(row['ranking'][arm]['outcome'] == 'correct' for row in positive),
                              'ndcg10': fmean(row['ranking'][arm]['ndcg10'] for row in positive)}
                        for arm in positive[0]['ranking']}}


def coverage(output):
    return {'public': public_panel(output), 'simulated': lifecycle_panel(EXAM, output),
            'pairs': lifecycle_panel(PAIRED, output)}
