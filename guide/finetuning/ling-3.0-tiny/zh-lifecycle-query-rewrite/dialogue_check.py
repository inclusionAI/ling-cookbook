"""Replay issue-level version selection, auditing every input and comparing on identical issues."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import random
import re

from dialogue_rules import controls, fit
from fit_dialogue import pair
from focus_data import digest, dump, lines, versions
from focus_rules import cue_choice

HERE = Path(__file__).resolve().parent
D = HERE/'dialogue'
METHODS = ('neither', 'both', 'first', 'last', 'rule', 'svm', 'hybrid', 'direct', 'inverse',
           'native', 'calibrated', 'tuned')
KEYS = ('native', 'direct', 'inverse', 'calibrated', 'rule', 'svm', 'hybrid')


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def repo(url):
    m = re.fullmatch(r'https://github\.com/([\w.-]+/[\w.-]+)/issues/\d+#issuecomment-\d+', url, re.ASCII)
    if not m:
        raise ValueError('Malformed issue comment URL')
    return m[1].lower()


def majority(votes):
    check(len(votes) == 3 and all(re.fullmatch('[01]{2}', v) for v in votes), 'Invalid blind review')
    return ''.join('1' if col.count('1') >= 2 else '0' for col in zip(*votes))


def statuses(labels):
    return ''.join('1' if s == 'f' else '0' for s in labels)


def decide(scores):
    check(len(scores) == 2 and all(math.isfinite(v) for v in scores), 'Expected two finite logits')
    return ''.join('1' if v > 0 else '0' for v in scores)


def forced(scores):
    return '10' if scores[0] >= scores[1] else '01'


def verify():
    for filename in ('data-lock.json', 'locked.json', 'contrast-lock.json'):
        for name, value in lines(D/filename)[0].items():
            check(digest(HERE/name) == value, 'Changed since lock: '+name)
    for name, head, script, inputs in [
            ('train', 'dialogue', 'fit_dialogue', 'dialogue/train-inputs'),
            ('external', 'dialogue', 'fit_dialogue', 'dialogue/inputs'),
            ('contrast-train', 'contrast', 'contrast_transfer', 'focus/inputs'),
            ('contrast', 'contrast', 'contrast_transfer', 'dialogue/both')]:
        meta, = lines(D/(name+'-run.json'))
        for path, field in [(D/(name+'.jsonl'), 'scores'), (D/(head+'-head.json'), 'head'),
                            (HERE/(script+'.py'), 'code'), (HERE/(inputs+'.jsonl'), 'inputs')]:
            check(digest(path) == meta[field], 'Run mismatch for '+str(path.name))
        if 'train' in name:
            check(digest(HERE/(inputs.replace('inputs','labels')+'.jsonl')) == meta['labels'], 'Train labels')
        else:
            check('labels' not in meta, 'Unexpected test labels')
    old = lines(HERE/'tickets/inputs.jsonl')
    combined = old+[dict(id=r['id'], text=' / '.join(r['turns'])) for r in lines(D/'inputs.jsonl')]
    check(combined == lines(D/'both.jsonl'), 'Invalid contrast transfer input')
    return len(old)


def validate(row, label, test):
    check(row['id'] == label['id'] and set(row) == {'id', 'turns'}, 'Alignment or leaked fields')
    pair(row['turns'])
    check(re.fullmatch('[fuw]{2}', label['status']), 'Unknown annotation')
    a, b = label['urls']
    check(repo(a) == repo(b) and a != b and a.split('#')[0] == b.split('#')[0], 'Thread mismatch')
    if test:
        first, second = label['offset']
        check(0 <= first < second < 100 and second-first <= 22 and
              label['created'][0] < label['created'][1], 'Not chronological')
    return repo(a)


def panel():
    n = verify()
    train, targets = lines(D/'train-inputs.jsonl'), lines(D/'train-labels.jsonl')
    seen = {validate(x, y, False) for x, y in zip(train, targets, strict=True)}
    dev = set(seen)
    for folder in ('focus', 'tickets'):
        seen.update(l['urls'][0].split('github.com/')[1].split('/issues/')[0].lower()
                    for l in lines(HERE/folder/'labels.jsonl'))
    from focus_data import VERSION
    blocked = {VERSION.sub('#', t).lower().strip() for r in train for t in r['turns']}
    w = fit(train, targets)
    rows, urls = [], set()
    for row, label, votes, pred, two in zip(lines(D/'inputs.jsonl'), lines(D/'labels.jsonl'),
                                          lines(D/'blind.jsonl'), lines(D/'external.jsonl'),
                                          lines(D/'contrast.jsonl')[n:], strict=True):
        project = validate(row, label, True)
        url = label['urls'][0].split('#')[0].lower()
        check(url not in urls and project not in seen, 'Repository leak or repeated issue')
        urls.add(url)
        check(all(VERSION.sub('#', t).lower().strip() not in blocked for t in row['turns']), 'Repeated input')
        check(row['id'] == votes['id'] == pred['id'] == two['id'], 'Prediction order')
        scores = dict(neither=[-1,-1], both=[1,1], first=[1,-1], last=[-1,1],
                      **controls(row['turns'], w), **{k:pred[k] for k in METHODS if k in pred})
        choices = {k:decide(scores[k]) for k in METHODS}
        ab = {k:forced(scores[k]) for k in METHODS if k not in ('both', 'neither')}
        text = ' / '.join(row['turns'])
        ab.update(distance='01' if cue_choice(text) else '10',
                  original_native='10' if two['native'] > 0 else '01',
                  original_tuned='10' if two['tuned'] > 0 else '01')
        rows.append(dict(**row, repo=project, source=label['urls'], gap=label['offset'][1]-label['offset'][0],
                         status=label['status'], gold=statuses(label['status']), blind=majority(votes['votes']),
                         unanimous=len(set(votes['votes'])) == 1, versions=pair(row['turns']),
                         choices=choices, forced=ab, margins=scores))
    return rows, dict(issues=len(train), repositories=len(dev))


def rates(rows, target='gold', key='choices'):
    methods = tuple(rows[0][key]) if rows else ()
    return dict(n=len(rows), repositories=len(set(x['repo'] for x in rows)),
                exact={k:sum(r[key][k] == r[target] for r in rows) for k in methods})


def turns(rows, k):
    c = Counter((a,b) for r in rows for a,b in zip(r['gold'], r['choices'][k]))
    tp, fp, fn = c['1','1'], c['0','1'], c['1','0']
    return dict(correct_queries=tp, wrong_queries=fp, missed=fn,
                precision=round(tp/max(1,tp+fp), 4), recall=round(tp/max(1,tp+fn), 4),
                clarify=sum(r['choices'][k] == '00' for r in rows),
                false_clarify=sum(r['choices'][k] == '00' and r['gold'] != '00' for r in rows))


def review_budget(rows):
    """Reserve the least certain issues for manual reading. Never credit those as correct."""
    out = {}
    for key in ('native', 'calibrated', 'tuned', 'svm', 'hybrid', 'rule'):
        order = sorted(rows, key=lambda r:(min(map(abs,r['margins'][key])), r['id']))
        out[key] = []
        for count in (0, len(rows)//10, len(rows)//5):
            keep = order[count:]
            correct = sum(r['choices'][key] == r['gold'] for r in keep)
            out[key].append(dict(manual=count, correct=correct, wrong=len(keep)-correct))
    return out


def compare(rows, method, target='gold', key='choices'):
    groups = defaultdict(lambda: [0, 0])
    diff = []
    for r in rows:
        value = int(r[key]['tuned'] == r[target])-int(r[key][method] == r[target])
        diff.append(value)
        g = groups[r['repo']]
        g[0] += value
        g[1] += 1
    rng = random.Random(20261214)
    samples, pair = [], list(groups.values())
    for _ in range(5000):
        group = rng.choices(pair, k=len(pair))
        samples.append(100*sum(x for x,_ in group)/sum(n for _,n in group))
    samples.sort()
    return dict(win=diff.count(1), loss=diff.count(-1), tied=diff.count(0),
                net_pp=round(100*sum(diff)/len(diff), 2),
                cluster95_pp=[round(samples[i],2) for i in (124,4874)])


def subgroups(rows, target):
    single = [r for r in rows if r[target].count('1') == 1]
    out = dict(all=rates(rows,target), paired={k:compare(rows,k,target) for k in KEYS},
               single=rates(single,target), forced=rates(single,target,'forced'),
               forced_paired={k:compare(single,k,target,'forced') for k in ('native','original_native','hybrid','rule')},
               adjacent=rates([r for r in rows if r['gap']==1],target))
    for s in ('10','01','11','00'):
        out[s] = rates([r for r in rows if r[target] == s],target)
    return out


def historical():
    counts = Counter()
    for x, l, p in zip(lines(HERE/'tickets/inputs.jsonl'), lines(HERE/'tickets/labels.jsonl'),
                        lines(D/'contrast.jsonl')[:len(lines(HERE/'tickets/inputs.jsonl'))], strict=True):
        check(x['id'] == l['id'] == p['id'], 'Historical panel mismatch')
        counts['n'] += 1
        for k in ('native', 'tuned'):
            counts[k] += versions(x['text'])[int(p[k] <= 0)] == l['target']
    return dict(counts)


def search(rows):
    sample = sorted(rows, key=lambda r:sha256(r['id'].encode()).digest())[:60]
    panel = lines(D/'search.jsonl')
    counts = Counter()
    for r, q in zip(sample, panel, strict=True):
        check(r['id'] == q['id'] and r['versions'] == [p['version'] for p in q['hits']], 'Search alignment')
        issue = int(r['source'][0].split('#')[0].rsplit('/',1)[-1])
        for y,p in zip(r['gold'], q['hits']):
            label = 'reported' if y=='1' else 'other'
            counts[label+'_queries'] += 1
            counts[label+'_top5'] += issue in p['top']
            counts[label+'_top1'] += [issue] == p['top'][:1]
        if r['gold'].count('1') == 1:
            counts['single'] += 1
            for k in METHODS:
                bits = r['choices'][k]
                counts[k] += bits==r['gold'] and issue in q['hits'][r['gold'].index('1')]['top']
    return dict(counts)


def compute(output):
    rows, training = panel()
    output.mkdir(exist_ok=True, parents=True)
    dump(output/'dialogue.jsonl', rows)
    dev = lines(D/'train.jsonl')
    labels = lines(D/'train-labels.jsonl')
    check(all(x['id']==l['id'] for x,l in zip(dev,labels,strict=True)), 'Training score order')
    training['exact'] = {k:sum(decide(x[k]) == statuses(l['status']) for x,l in zip(dev,labels))
                         for k in ('direct','inverse','native','calibrated','tuned')}
    clear = [r for r in rows if r['status'] in ('fw','wf')]
    same = [r for r in rows if r['unanimous']]
    return dict(training=training, original=subgroups(rows,'gold'), majority=subgroups(rows,'blind'),
                unanimous=rates(same,'blind'), agreement=sum(r['gold']==r['blind'] for r in rows),
                turn_agreement=sum(a==b for r in rows for a,b in zip(r['gold'],r['blind'])),
                query_counts={k:turns(rows,k) for k in METHODS}, explicit_recovery=rates(clear),
                recovery_forced=rates(clear,'gold','forced'), historical=historical(), search=search(rows),
                review_budget=review_budget(rows))


def show(result):
    for name in ('original','majority'):
        p = result[name]['all']
        print('Two comments |', name, '| issues', p['n'], '| repos', p['repositories'], '|', p['exact'])
    print('Prior forced-choice replay:', result['historical'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'replay')
    args = parser.parse_args()
    summary = compute(args.output)
    dump(args.output/'dialogue-summary.json', [summary])
    show(summary)
