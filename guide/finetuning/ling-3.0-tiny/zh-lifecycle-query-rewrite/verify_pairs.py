"""Offline replay: fixed final questions, swapped versions, paired project intervals."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random
from statistics import fmean

from context_rank import ContextRanker
from evaluate import DECODE, history_baseline_queries, read_json, read_jsonl, write_json, write_jsonl
from prepare_data import ndcg


PACKET = Path(__file__).resolve().parent / 'paired'
MANIFEST_SHA256 = '21f8f4c3a435adf8652e2c6fbeda7b3242d941683ff19cdbe9cf299aad2e853d'
RUN_SHA256 = '0a50179a7b4474e34d061baf9529855632c604664858adbf121f83d4c5c9dc06'
SEED = 20261212
DRAWS = 10_000


def check_hash(path, expected):
    data = path.read_bytes()
    if expected not in {sha256(data).hexdigest(), sha256(data.replace(b'\r\n', b'\n')).hexdigest()}:
        raise ValueError(f'Checksum mismatch: {path}')


def indexed(path, expected=None):
    rows = read_jsonl(path)
    records = {row['id']: row for row in rows}
    if len(records) != len(rows) or (expected is not None and records.keys() != expected.keys()):
        raise ValueError(f'Duplicate, missing or unexpected IDs in {path}')
    return records


def load_packet(folder):
    check_hash(PACKET / 'manifest.json', MANIFEST_SHA256)
    check_hash(PACKET.parent / 'context_rank.py', '34d44064b362d5b7ad27e0daa54e602e8fa74de9b54eab1957d4bf8e0765f407')
    manifest = read_json(PACKET / 'manifest.json')
    for name, checksum in manifest['files'].items():
        check_hash(PACKET / name, checksum)
    inputs = indexed(PACKET / 'inputs.jsonl')
    if len(inputs) != 192 or any(set(row) != {'id', 'history', 'follow_up'} for row in inputs.values()):
        raise ValueError('Dialogue-only input required')
    check_hash(PACKET / 'run.json', RUN_SHA256)
    reference = read_json(PACKET / 'run.json')
    run = read_json(folder / 'run.json')
    check_hash(PACKET / 'inputs.jsonl', run['inputs_sha256'])
    if (run['adapter_sha256'] != manifest['published_adapter_sha256'] or run['decode'] != DECODE
            or run['n'] != len(inputs) or run['model_revision'] != reference['model_revision']
            or run['model_index_sha256'] != reference['model_index_sha256']):
        raise ValueError('Wrong model, generation protocol or sample count')
    predictions = {}
    for arm in ('base', 'v1'):
        path = folder / f'{arm}.jsonl'
        check_hash(path, run['arms'][arm]['sha256'])
        predictions[arm] = indexed(path, inputs)
    return inputs, read_jsonl(PACKET / 'corpus.jsonl'), predictions


def retrieve(inputs, corpus, predictions):
    engine = ContextRanker(corpus)
    for ident, row in inputs.items():
        question = row['follow_up']
        anchor = engine.anchor(row['history'], question)
        queries = {'raw': question, **history_baseline_queries(row),
                   **{arm: outputs[ident]['rewrite'] for arm, outputs in predictions.items()}}
        ranked = {arm: engine.rank(query) for arm, query in queries.items()}
        for arm in ('raw', 'history_user', 'base', 'v1'):
            name = 'anchor_only' if arm == 'raw' else arm + '_anchor'
            ranked[name] = engine.rank(queries[arm], anchor) if anchor else ranked[arm]
        yield {'id': ident, 'anchor': anchor, 'queries': queries, 'ranked': ranked}


def score(inputs, corpus, results):
    labels = indexed(PACKET / 'labels.jsonl', inputs)
    docs = {doc['doc_id']: doc for doc in corpus}
    pairs = defaultdict(list)
    for result in results:
        label = labels[result['id']]
        target = label['target']
        result.update(label)
        result['scores'] = {arm: ndcg(hits, {target: 1}) for arm, hits in result['ranked'].items()}
        pairs[label['pair']].append(result)
    counts = Counter()
    for sides in pairs.values():
        left, right = sorted(sides, key=lambda row: row['side'])
        first, second = inputs[left['id']], inputs[right['id']]
        start, end = docs[left['target']], docs[right['target']]
        if (left['side'] != 0 or right['side'] != 1 or left['group'] != right['group']
                or left['explicit'] != right['explicit'] or first['follow_up'] != second['follow_up']
                or start['project'] != end['project'] or start['event'] != end['event']
                or start['version'] == end['version']):
            raise ValueError(f"Inconsistent pair: {left['pair']}")
        versions = [f"{doc['project']} {doc['version']}。" for doc in (start, end)]
        for before, after in zip(first['history'], second['history'], strict=True):
            text = before['content']
            for old, new in zip(versions, reversed(versions)):
                if old in text:
                    text = text.replace(old, new)
                    break
            if before['role'] != after['role'] or text != after['content']:
                raise ValueError('Non-version change in history')
        counts[left['group']] += 1
    if len(counts) != 24 or set(counts.values()) != {4}:
        raise ValueError('Expected four pairs per project')
    return pairs


def metrics(pairs):
    rows = [row for sides in pairs for row in sides]
    table = {}
    for arm in rows[0]['scores']:
        scores = [row['scores'][arm] for row in rows]
        worse = [min(row['scores'][arm] for row in sides) for sides in pairs]
        table[arm] = {'ndcg10': fmean(scores), 'top1': scores.count(1.0),
                      'both_top1': worse.count(1.0), 'both_top10': sum(value > 0 for value in worse),
                      'mean_worse_side': fmean(worse)}
    return {'n': len(rows), 'pairs': len(pairs), 'anchored': sum(bool(row['anchor']) for row in rows),
            'methods': table}


def compare(projects, treatment, control):
    values = [project['methods'][treatment]['ndcg10'] - project['methods'][control]['ndcg10']
              for project in projects.values()]
    rng = random.Random(SEED)
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    return {'delta': fmean(values), 'ci95': [samples[249], samples[9749]],
            'better': sum(value > 0 for value in values), 'worse': sum(value < 0 for value in values)}


def replay(folder=PACKET):
    inputs, corpus, predictions = load_packet(folder)
    results = list(retrieve(inputs, corpus, predictions))
    pairs = list(score(inputs, corpus, results).values())
    groups = sorted({row['group'] for row in results})
    projects = {group: metrics([pair for pair in pairs if pair[0]['group'] == group]) for group in groups}
    contrasts = [('v1', 'base'), ('v1', 'history_user'), ('v1_anchor', 'v1'), ('v1_anchor', 'anchor_only'),
                 ('v1_anchor', 'base_anchor'), ('v1_anchor', 'history_user_anchor')]
    summary = {'all': metrics(pairs), 'explicit': metrics([pair for pair in pairs if pair[0]['explicit']]),
               'indirect': metrics([pair for pair in pairs if not pair[0]['explicit']]), 'projects': projects,
               'bootstrap': {'unit': 'project', 'n': len(groups), 'draws': DRAWS, 'seed': SEED},
               'differences': {f'{arm} - {control}': compare(projects, arm, control) for arm, control in contrasts}}
    return summary, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=PACKET)
    parser.add_argument('--train', type=Path, help='Check exact question overlap against the released train.jsonl')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    summary, results = replay(args.predictions)
    if args.train:
        check_hash(args.train, read_json(PACKET / 'manifest.json')['train_sha256'])
        train = {row['follow_up'] for row in read_jsonl(args.train)}
        summary['exact_train_matches'] = sum(row['queries']['raw'] in train for row in results)
        print('Exact train follow-up matches:', summary['exact_train_matches'])
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / 'summary.json', summary)
        write_jsonl(args.output / 'rankings.jsonl', results)
    total = summary['all']
    print(f"{total['n']} inputs, {total['pairs']} pairs, {total['anchored']} version anchors")
    print('method                 nDCG@10    top1    both@1   both@10')
    for arm, row in total['methods'].items():
        print(f"{arm:<22} {row['ndcg10']:.6f} {row['top1']:7} {row['both_top1']:9} {row['both_top10']:9}")
    for contrast, row in summary['differences'].items():
        lower, upper = row['ci95']
        print(f"{contrast}: {row['delta']:+.4f} [{lower:+.4f}, {upper:+.4f}]")


if __name__ == '__main__':
    main()
