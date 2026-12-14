"""One CPU replay for this recipe. Only saved generations and data are needed."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from coverage_check import coverage
from evaluate import read_json, read_jsonl, write_json, write_jsonl
from evidence_search import describe, diagnose, transfer_contrasts
from field_check import DATA, EXAM, panels, summarize
from verify_pairs import check_hash, replay


ROOT = Path(__file__).resolve().parent
BUNDLE = 'ling-issue11-evaluation.zip'
URL = 'https://github.com/cai-56/ling-cookbook/releases/download/ling-issue11-zh-lifecycle-v1/' + BUNDLE
BUNDLE_HASH = '0dd9c7c62441c676666caf6571d6afbef5cabd06d443c2719685a1eca833dd22'
FORMAL = ('data/corpus.jsonl', 'data/train.jsonl', 'data/test.jsonl', 'results/test/predictions.jsonl')


def formal_data(archive, fetch):
    if fetch:
        with urlopen(URL, timeout=45) as response:
            blob = response.read(8 * 1024 * 1024)
    elif archive or (ROOT / BUNDLE).is_file():
        blob = (archive or ROOT / BUNDLE).read_bytes()
    else:
        if not all((ROOT / name).is_file() for name in FORMAL):
            raise SystemExit('Missing formal data. Use --fetch or --archive PATH/' + BUNDLE)
        return {name: (ROOT / name).read_bytes() for name in FORMAL}
    if sha256(blob).hexdigest() != BUNDLE_HASH:
        raise ValueError('Unexpected release archive SHA-256')
    with ZipFile(BytesIO(blob)) as bundle:
        return {name: bundle.read(name) for name in FORMAL}


def fixed_panels(data):
    def lines(name):
        return [json.loads(line) for line in data[name].splitlines()]
    docs = lines(FORMAL[0])
    yield 'formal', docs, lines(FORMAL[2]), lines(FORMAL[3])
    for name in ('diagnostic', 'version-order', 'event-contrast', 'public-scenarios', 'long-threads', 'paraphrase-pairs'):
        suffix = '-cases' if name in ('diagnostic', 'version-order', 'event-contrast') else ''
        cases = read_jsonl(ROOT / f'{name}{suffix}.jsonl')
        outputs = read_jsonl(ROOT / f'{name}-predictions.jsonl')
        if name == 'long-threads':
            outputs = [dict(row, id=row['id'].removesuffix(':full')) for row in outputs if row['id'].endswith(':full')]
        if name == 'paraphrase-pairs':
            cases = [dict(row, id=f"{row['id']}:{side}", topic_id=row['id'], follow_up=question)
                     for row in cases for side, question in zip(('a', 'b'), row['follow_ups'], strict=True)]
        yield name, docs, cases, outputs
    study = ROOT / 'evidence-first'
    yield 'long-validation', docs, read_jsonl(study / 'independent-long-dialogues.jsonl'), read_jsonl(
        study / 'validation/predictions.jsonl')
    study = ROOT / 'review-transfer'
    yield 'transfer', read_jsonl(study / 'transfer-corpus.jsonl'), read_jsonl(
        study / 'transfer-cases.jsonl'), read_jsonl(study / 'predictions.jsonl')


def rescore(corpus, cases, outputs):
    docs = {row['doc_id'] for row in corpus}
    if len(docs) != len(corpus) or any(not case['relevance'] or not set(case['relevance']) <= docs for case in cases):
        raise ValueError('Invalid index or relevance')
    questions = {row['id']: row['follow_up'] for row in cases}
    models = []
    for row in outputs:
        queries = row['queries'].get('full', row['queries'])
        if 'raw' in queries and queries['raw'] != questions[row['id']]:
            raise ValueError(f"Question changed: {row['id']}")
        models.append({'id': row['id'], 'queries': {'base': queries['base'], 'v1': queries.get('qlora', queries.get('v1'))}})
    return list(diagnose(corpus, cases, models))


def verify(summary, expected, location='summary'):
    if isinstance(expected, dict):
        if not isinstance(summary, dict) or summary.keys() != expected.keys():
            raise ValueError(f'Unexpected keys at {location}')
        for name, value in expected.items():
            verify(summary[name], value, location + '/' + name)
    elif isinstance(expected, list):
        for index, (actual, value) in enumerate(zip(summary, expected, strict=True)):
            verify(actual, value, f'{location}/{index}')
    elif isinstance(expected, float):
        if not abs(summary - expected) <= 1e-8:
            raise ValueError(f'{location}: expected {expected}, got {summary}')
    elif summary != expected:
        raise ValueError(f'{location}: expected {expected}, got {summary}')


def compute(data, output):
    output.mkdir(parents=True, exist_ok=True)
    prompts = {json.loads(line)['follow_up'] for line in data[FORMAL[1]].splitlines()}
    report = {}
    for name, corpus, cases, outputs in fixed_panels(data):
        rows = rescore(corpus, cases, outputs)
        write_jsonl(output / f'{name}.jsonl', rows)
        stats = describe(rows)
        stats['train_question_matches'] = sum(case['follow_up'] in prompts for case in cases)
        if name == 'transfer':
            stats['exploratory'] = transfer_contrasts(rows)
        report[name] = stats
    swaps, rows = replay()
    write_jsonl(output / 'swapped.jsonl', rows)
    report['swapped'] = {key: value for key, value in swaps.items() if key != 'projects'}
    report['swapped']['train_question_matches'] = sum(
        row['follow_up'] in prompts for row in read_jsonl(ROOT / 'paired/inputs.jsonl'))
    for name, rows in panels():
        write_jsonl(output / f'{name}.jsonl', rows)
        report[name] = summarize(rows)
        directory = EXAM if name == 'reviewer' else DATA
        questions = {row['id']: row['follow_up'] for row in read_jsonl(directory / 'inputs.jsonl')}
        report[name]['train_question_matches'] = sum(questions[row['id']] in prompts for row in rows)
    report['coverage'] = coverage(output)
    from focus_check import compute as focus_compute
    report['focus'] = focus_compute(output)
    from ticket_check import compute as ticket_compute
    report['tickets'] = ticket_compute(output)
    from dialogue_check import compute as dialogue_compute
    report['dialogue'] = dialogue_compute(output)
    from order_check import compute as order_compute
    report['dialogue']['order_check'] = order_compute()
    from dialogue_source import replay as check_sources
    report['dialogue']['comment_receipts'] = check_sources()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--archive', type=Path, help='Path to the original v1 evaluation ZIP')
    source.add_argument('--fetch', action='store_true', help='Read four data files from the hash-locked v1 release')
    parser.add_argument('--output', type=Path, default=ROOT / 'replay')
    args = parser.parse_args()
    data = formal_data(args.archive, args.fetch)
    reference = read_json(ROOT / 'replay-checks.json')
    for name, expected in reference['files'].items():
        if name in data:
            if sha256(data[name].replace(b'\r\n', b'\n')).hexdigest() != expected:
                raise ValueError('Changed formal file: ' + name)
        else:
            check_hash(ROOT / name, expected)
    output = args.output.resolve()
    sources = {parent for name in reference['files'] for parent in (ROOT / name).resolve().parents}
    if output in sources and output.is_relative_to(ROOT):
        parser.error('Choose a separate results directory')
    report = compute(data, output)
    verify(report, reference['expected'])
    write_json(output / 'summary.json', report)
    print('panel                     n     user     base       v1  train matches')
    for name, stats in report.items():
        if name in ('coverage', 'focus', 'tickets', 'dialogue'):
            continue
        group = stats.get('all', stats)
        metrics = group['methods']
        count = group.get('queries', group.get('n'))
        values = [metrics[arm]['ndcg10'] for arm in ('history_user', 'base', 'v1')]
        print(f"{name:22} {count:4d}", *(f'{value:8.4f}' for value in values), f"{stats['train_question_matches']:6d}")
    print('panel           method        correct  wrong  confirm  unavailable')
    for panel, result in report['coverage'].items():
        for method, counts in result['answers'].items():
            print(f"{panel:15} {method:14} {counts['correct']:6} {counts['wrong']:6}"
                  f" {counts['confirm']:8} {counts['unavailable']:12}")
    from focus_check import show
    show(report['focus']['panels']['all'])
    print('Real-trained follow-up | external repositories')
    show(report['tickets']['external']['panels']['all'])
    from dialogue_check import show as show_dialogue
    show_dialogue(report['dialogue'])
    print('Original batch composition:', report['dialogue']['order_check']['exact'])
    print('PASS | All input checks and expected metrics matched. Results:', output)


if __name__ == '__main__':
    main()
