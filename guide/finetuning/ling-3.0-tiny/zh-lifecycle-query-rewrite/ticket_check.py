"""Real-trained version selection. Cross-fitted diagnostics and a separate repository holdout."""
import json
import math
from pathlib import Path

from fit_tickets import DATA, fold
from focus_data import ROOT, digest, dump, lines, versions, mask
from focus_rules import classifier, controls, features, dot, newer, cue_choice
from focus_check import summarize, query, show


def repo(y):
    return y['urls'][0].split('github.com/')[1].split('/issues/')[0]


def train_set():
    rows = []
    for r, y in zip(lines(ROOT/'inputs.jsonl'), lines(ROOT/'labels.jsonl'), strict=True):
        if r['id'] != y['id']:
            raise ValueError('Unaligned training examples')
        rows.append(dict(r, **y, fold=fold(repo(y))))
    return rows


def lexical(train):
    return classifier([dict(text=r['text'], target=r['target']) for r in train])


def features_for_meta(text, lexical_score, record):
    age = 1-2*newer(text)
    cue = 1-2*cue_choice(text)
    basic = [age, cue, lexical_score]
    return {'local':basic, 'with_v1':basic+[record['raw']], 'with_tune':basic+[record['tuned']]}


def combine(train, cross, scores):
    # Regularized stacking with no holdout access. Fit on out-of-fold development predictions.
    design = [features_for_meta(r['text'], lexical_score, pred) for r, pred, lexical_score in
              zip(train, cross, scores, strict=True)]
    labels = [1 if versions(r['text'])[0] == r['target'] else -1 for r in train]
    weights = {}
    for k in design[0]:
        x = [d[k] for d in design]
        w = [0.]*len(x[0])
        for _ in range(500):
            step = [-v for v in w]
            for row, y in zip(x, labels, strict=True):
                fac = y/(1+math.exp(y*sum(a*b for a, b in zip(row, w))))
                for i, value in enumerate(row):
                    step[i] += value*fac
            w = [a+0.001*b for a, b in zip(w, step)]
        weights[k] = w
    return weights


def meta_fit():
    train = train_set()
    records = lines(DATA/'cross.jsonl')
    scores = [None]*len(train)
    for i in range(5):
        lex = lexical([r for r in train if r['fold'] != i])
        for j, r in enumerate(train):
            if r['fold'] == i:
                scores[j] = dot(features(r['text']), lex)
    weights = combine(train, records, scores)
    dump(DATA/'fusion.json', [weights])
    dump(DATA/'lexical.jsonl', [dict(id=r['id'], value=v) for r, v in zip(train, scores, strict=True)])


def decide(text, pred, lexical_score, weights=None):
    pair = versions(text)
    raw = dict(v1_dual=pred['raw'], v1_bias=pred['prior'], semantic=pred['semantic'],
               ticket=pred['tuned'], char_real=lexical_score,
               char_prior=lexical_score+(1-2*newer(text))*math.log(4))
    if weights:
        for k, xs in features_for_meta(text, lexical_score, pred).items():
            raw[k] = sum(a*b for a, b in zip(xs, weights[k], strict=True))
    selected = {k:pair[int(x < 0)] for k, x in raw.items()}
    selected.update(cues=pair[cue_choice(text)], newer=pair[newer(text)], first=pair[0], last=pair[1])
    if not all(math.isfinite(x) for x in raw.values()):
        raise ValueError('Nonfinite margin')
    return selected


def read_panel(cross):
    directory = ROOT if cross else DATA
    inputs, labels = [lines(directory/f'{name}.jsonl') for name in ('inputs', 'labels')]
    name = 'cross' if cross else 'external'
    scorefile = DATA/f'{name}.jsonl'
    meta, = lines(DATA/f'{name}-run.json')
    if (meta['scores'] != digest(scorefile) or meta['inputs'] != digest(directory/'inputs.jsonl') or
            meta['code'] != digest(DATA.parent/'fit_tickets.py') or meta['head'] != digest(DATA/'ticket-head.json')
            or (cross and meta['labels'] != digest(ROOT/'labels.jsonl'))):
        raise ValueError('Run artifacts do not match')
    if cross:
        values = lines(DATA/'lexical.jsonl')
        weights = None
    else:
        trained = train_set()
        if ({repo(r).lower() for r in trained} & {repo(r).lower() for r in labels} or
                {mask(r['text']) for r in trained} & {mask(r['text']) for r in inputs}):
            raise ValueError('Overlap across training and external test')
        for key, sha in json.loads((DATA/'locked.json').read_bytes()).items():
            if sha != digest(DATA.parent/key):
                raise ValueError(f'Changed pre-test input: {key}')
        lex = lexical(trained)
        values = [dict(id=r['id'], value=dot(features(r['text']), lex)) for r in inputs]
        weights, = lines(DATA/'fusion.json')
    original = DATA/'untuned.jsonl'
    provenance, = lines(DATA/'untuned-run.json')
    if (digest(original) != provenance['scores'] or provenance['prompts'] != meta['code'] or
            provenance['code'] != digest(DATA.parent/'untuned_tickets.py') or
            provenance['inputs'] != [digest(base/'inputs.jsonl') for base in (ROOT, DATA)]):
        raise ValueError('Unexpected raw Ling run')
    base = {r['id']: r['margin'] for r in lines(original)}
    rows = []
    for r, y, rec, ls in zip(inputs, labels, lines(scorefile), values, strict=True):
        if not (r['id'] == y['id'] == rec['id'] == ls['id']):
            raise ValueError('Unaligned input')
        choices = decide(r['text'], rec, ls['value'], weights)
        choices['ling'] = versions(r['text'])[int(base[r['id']] < 0)]
        target = y['target']
        if target not in versions(r['text']):
            raise ValueError('Invalid label')
        hits = {k:int(v == target) for k, v in choices.items()}
        rows.append(dict(r, **y, choices=choices, hit=hits, repo=repo(y),
                         newer_fault=choices['newer']==target, **query(repo(y), choices['ticket'])))
    if len({row['urls'][0].split('#')[0] for row in rows}) != len(rows):
        raise ValueError('Multiple records per issue')
    return rows


def comparisons(rows, pairs):
    from random import Random
    from collections import defaultdict
    result = {}
    for main, other in pairs:
        rng = Random(251215)
        diff = defaultdict(int)
        outcomes = []
        for row in rows:
            value = row['hit'][main]-row['hit'][other]
            outcomes.append(value)
            diff[row['repo'].lower()] += value
        values = list(diff.values())
        samples = sorted(sum(rng.choices(values, k=len(values)))/len(rows) for _ in range(3000))
        # The statistic is a paired count change per fixed test size under cluster sampling.
        result[main+'-'+other] = dict(won=outcomes.count(1), lost=outcomes.count(-1),
                                     tied=outcomes.count(0), net_count_ci=[round(samples[i]*len(rows)) for i in (75, 2924)])
    return result


def compute(output):
    result = {}
    for cross in (True, False):
        name = 'cross' if cross else 'external'
        rows = read_panel(cross)
        dump(output/f'tickets-{name}.jsonl', rows)
        panels = {k:summarize([r for r in rows if r['source']==k]) for k in sorted({r['source'] for r in rows})}
        panels['all'] = summarize(rows)
        pairs = [('ticket', k) for k in ('ling','cues','newer','v1_dual','v1_bias','char_real','char_prior')]
        if not cross:
            pairs.extend([('with_tune', k) for k in ('local','with_v1','cues')])
        result[name] = dict(repositories=len({r['repo'].lower() for r in rows}), panels=panels,
                            paired=comparisons(rows, pairs))
    return result


if __name__ == '__main__':
    import sys
    if '--fit-fusion' in sys.argv:
        meta_fit()
    else:
        show(summarize(read_panel('--cross' in sys.argv)))
