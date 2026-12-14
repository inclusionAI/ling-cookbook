"""Rebuild per-thread decisions from both frozen A/B logits. Requires no GPU or packages."""
from collections import Counter, defaultdict
import argparse
from math import isfinite
import json
from random import Random
from urllib.parse import quote

from focus_data import ROOT, digest, dump, lines, mask, train, versions
from focus_rules import classifier, controls, newer

PRIMARY = 'focus'
COMPARE = ('newer', 'cues', 'ngram', 'ngram_prior', 'base', 'v1', 'v1_focus')
PRIOR = 1.38629436112  # log(4), for the secondary 4:1 regression prior only


def scores(pair):
    if len(pair) != 2 or not all(isfinite(x) for x in pair):
        raise ValueError('Need two finite A/B logit differences')
    return (pair[0]-pair[1])/2


def decisions(row, arms, weights):
    text = row['text']
    choices = controls(text, weights)
    margins = {}
    for arm, tuned in (('base', 'focus'), ('v1', 'v1_focus')):
        for field, method in (('raw', arm), ('tuned', tuned)):
            score = scores(arms[arm][field])
            margins[method] = round(score, 6)
            choices[method] = int(score < 0)
            choices[method+'_prior'] = int(score + (1-2*choices['newer'])*PRIOR < 0)
    return choices, margins


def query(project, version):
    # Return a search suggestion. Existence of results and root cause are not inferred.
    text = f'repo:{project} is:issue "{version}"'
    return dict(query=text, url='https://github.com/search?type=issues&q='+quote(text, safe=''))


def example(row, info, arms, weights):
    pair = versions(row['text'])
    choices, margins = decisions(row, arms, weights)
    target = info['target']
    if target not in pair:
        raise ValueError('Label absent from observed text')
    correct = pair.index(target)
    project = info['urls'][0].split('github.com/')[1].split('/issues/')[0]
    selected = pair[choices[PRIMARY]]
    return dict(row, **info, repo=project, selected=selected, newer_fault=correct == newer(row['text']),
                margins=margins, choices={k:pair[v] for k, v in choices.items()},
                hit={k:int(v == correct) for k, v in choices.items()}, **query(project, selected))


def rebuild():
    for name, sha in json.loads((ROOT/'freeze.json').read_bytes()).items():
        if digest(ROOT.parent/name) != sha:
            raise ValueError(f'Pre-inference lock mismatch for {name}')
    training = lines(ROOT/'train.jsonl')
    if training != list(train()):
        raise ValueError('Training examples changed')
    seen = {mask(t['text']) for t in training}
    weights = classifier(training)
    inputs, labels = [lines(ROOT/f'{n}.jsonl') for n in ('inputs', 'labels')]
    if len({r['id'] for r in inputs}) != len(inputs) or any(mask(r['text']) in seen for r in inputs):
        raise ValueError('Duplicate ID or overlap with a masked training example')
    fit, report = [json.loads((ROOT/f'{n}.json').read_bytes()) for n in ('fit', 'run')]
    if (report['inputs'] != digest(ROOT/'inputs.jsonl') or fit['inputs'] != digest(ROOT/'train.jsonl')
            or any(fit[k] != report[k] for k in ('adapter', 'index', 'revision', 'code', 'common'))
            or report['code'] != digest(ROOT.parent/'tune_focus.py') or
            report['common'] != digest(ROOT.parent/'focus_data.py')):
        raise ValueError('Mismatched train and prediction runs')
    arms = {}
    for arm in ('base', 'v1'):
        path = ROOT/f'{arm}-scores.jsonl'
        head = ROOT/f'{arm}-delta.json'
        if (report['runs'][arm]['scores'] != digest(path) or
                not fit['runs'][arm]['weights'] == report['runs'][arm]['weights'] == digest(head)
                or json.loads(head.read_bytes())['train'] != fit['inputs']):
            raise ValueError('Invalid scores or head')
        arms[arm] = lines(path)
    rows = []
    for row, label, base, v1 in zip(inputs, labels, arms['base'], arms['v1'], strict=True):
        if not row['id'] == label['id'] == base['id'] == v1['id']:
            raise ValueError('Unaligned scores')
        rows.append(example(row, label, dict(base=base, v1=v1), weights))
    if len({r['urls'][0].split('#')[0] for r in rows}) != len(rows):
        raise ValueError('Multiple observations from one issue')
    return rows


def summarize(rows):
    result = {}
    for key in rows[0]['hit']:
        good = sum(r['hit'][key] for r in rows)
        counts = [[sum(r['hit'][key] for r in rows if r['newer_fault'] == side),
                   sum(r['newer_fault'] == side for r in rows)] for side in (False, True)]
        balanced = sum(x/n for x, n in counts)/2 if all(n for x, n in counts) else None
        result[key] = dict(correct=good, total=len(rows), accuracy=good/len(rows), balanced=balanced,
                           older=counts[0], newer=counts[1])
    return result


def paired(rows):
    # Resample entire repositories. Use identical draws for all paired comparisons.
    groups = defaultdict(list)
    for r in rows:
        groups[r['repo'].lower()].append(r)
    rng = Random(251214)
    n = len(groups)
    simulations = [Counter(rng.choices(range(n), k=n)) for _ in range(3000)]
    report = {}
    for method in COMPARE:
        cells = []
        for group in groups.values():
            cells.append(tuple((sum(r['hit'][PRIMARY]-r['hit'][method] for r in group if r['newer_fault'] == side),
                                sum(r['newer_fault'] == side for r in group)) for side in (False, True)))
        raw, balanced = [], []
        for draw in simulations:
            a = b = c = d = 0
            for i, count in draw.items():
                (x, u), (y, v) = cells[i]
                a += count*x
                b += count*u
                c += count*y
                d += count*v
            raw.append((a+c)/(b+d))
            if b and d:
                balanced.append((a/b+c/d)/2)
        def interval(sample):
            ordered = sorted(sample)
            return [ordered[int(p*(len(ordered)-1))] for p in (0.025, 0.975)]
        diff = [r['hit'][PRIMARY]-r['hit'][method] for r in rows]
        report[method] = dict(won=diff.count(1), lost=diff.count(-1), tied=diff.count(0),
                              accuracy_ci=interval(raw), balanced_ci=interval(balanced))
    return report


def compute(output):
    rows = rebuild()
    dump(output/'focus.jsonl', rows)
    panels = {'all':summarize(rows)}
    for label in ('thread', 'comment', 'opening'):
        group = [r for r in rows if r['source'] == label]
        if group:
            panels[label] = summarize(group)
    return dict(repositories=len({r['repo'].lower() for r in rows}), panels=panels, paired=paired(rows))


def show(panel):
    print('version binding    correct    older fault   newer fault   balanced')
    for method, info in panel.items():
        a, b = info['older'], info['newer']
        print(f"{method:17} {info['correct']:3}/{info['total']:<4}    {a[0]:3}/{a[1]:<4}     "
              f"{b[0]:3}/{b[1]:<4}       {info['balanced']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id')
    args = parser.parse_args()
    rows = rebuild()
    if args.id:
        row = next((r for r in rows if r['id'] == args.id), None)
        if not row:
            parser.error('Unknown issue ID')
        print(json.dumps(row, ensure_ascii=False, indent=2))
    else:
        show(summarize(rows))
