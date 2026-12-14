"""Run the paired version-selection and recorded GitHub search checks on CPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import random
from pathlib import Path

from dialogue_check import (D, HERE, METHODS, check, decide, majority, rates,
                            statuses, turns, validate)
from dialogue_rules import controls, fit
from dialogue_source import replay as receipts
from fit_dialogue import INDEX, PENALTIES, pair
from focus_data import VERSION, digest, dump, lines

MODELS = ('native', 'direct', 'inverse', 'calibrated', 'tuned')
BASELINES = ('native', 'inverse', 'calibrated', 'rule', 'svm', 'hybrid')


def verify():
    for name, expected in json.loads((D/'checksums.json').read_bytes()).items():
        check(digest(HERE/name) == expected, 'Digest mismatch: '+name)
    config = json.loads((D/'training.json').read_bytes())
    head, = lines(D/'dialogue-head.json')
    check(config['penalties'] == list(PENALTIES) and config['selected'] == head['tuned']['penalty']
          and len(head['tuned']['delta'])+3 == config['parameters'], 'Training configuration')
    for mode, inputs in [('train', 'train-inputs'), ('external', 'inputs')]:
        meta, = lines(D/(mode+'-run.json'))
        check(meta['index'] == INDEX and meta['code'] == digest(HERE/'fit_dialogue.py')
              and meta['inputs'] == digest(D/(inputs+'.jsonl'))
              and meta['head'] == digest(D/'dialogue-head.json')
              and meta['scores'] == digest(D/(mode+'.jsonl')), 'Run mismatch: '+mode)
        if mode == 'train':
            check(meta['labels'] == digest(D/'train-labels.jsonl'), 'Training labels')
        else:
            check('labels' not in meta, 'Test labels in prediction metadata')
    return receipts()


def rank(hit, version, issue):
    check(hit['version'] == version, 'Version mismatch')
    top = hit['top']
    check(len(top) == len(set(top)) <= 5 and hit['total'] >= len(top)
          and all(type(i) is int and i > 0 for i in top), 'Invalid search snapshot')
    return top.index(issue)+1 if issue in top else 0  # 0 denotes an observed miss


def attach_search(rows):
    archive = lines(D/'search.jsonl')
    expected = sorted(rows, key=lambda r:sha256(r['id'].encode()).digest())[:60]
    check([r['id'] for r in expected] == [x['id'] for x in archive], 'Original sample changed')
    previous = {x['id']:x['hits'] for x in archive}
    extra = lines(D/'search-extra.jsonl')
    pending = [(r['id'], i) for r in rows if r['id'] not in previous for i in range(2)
               if '1' in (r['gold'][i], r['blind'][i])]
    check(pending == [(x['id'], x['i']) for x in extra], 'Missing or extra query')
    index = dict(zip(pending, extra, strict=True))
    other = lines(D/'search-other.jsonl')
    remaining = [(r['id'], i) for r in rows if r['id'] not in previous for i in range(2)
                 if (r['id'], i) not in index]
    check(remaining == [(x['id'], x['i']) for x in other], 'Incomplete query matrix')
    index.update(zip(remaining, other, strict=True))
    for r in rows:
        key = r['id']
        issue = int(r['source'][0].split('#')[0].rsplit('/', 1)[-1])
        r['prior'] = key in previous
        hits = previous[key] if r['prior'] else [index[key, i] for i in range(2)]
        r['ranks'] = [rank(h, v, issue)
                      for h, v in zip(hits, r['versions'], strict=True)]
    return dict(prior=2*len(archive), extra=len(extra), remaining=len(other))


def predictions(pred, row_id):
    check(row_id == pred['id'], 'Prediction order')
    result = {k:decide(pred[k]) for k in MODELS}
    check(all(abs((a+b)/2-c) < 1e-9 for a,b,c in zip(
        pred['direct'], pred['inverse'], pred['native'], strict=True)), 'Native margin mismatch')
    return result


def panel(scores):
    comments = verify()
    train, targets = lines(D/'train-inputs.jsonl'), lines(D/'train-labels.jsonl')
    dev = {validate(x, y, False) for x,y in zip(train, targets, strict=True)}
    blocked = {VERSION.sub('#', t).lower().strip() for r in train for t in r['turns']}
    w = fit(train, targets)
    rows, urls = [], set()
    for row, label, votes, pred in zip(lines(D/'inputs.jsonl'), lines(D/'labels.jsonl'),
                                       lines(D/'blind.jsonl'), lines(scores), strict=True):
        project = validate(row, label, True)
        url = label['urls'][0].split('#')[0].lower()
        check(url not in urls and project not in dev, 'Repeated issue or repository leakage')
        urls.add(url)
        check(all(VERSION.sub('#', t).lower().strip() not in blocked for t in row['turns']),
              'Repeated training comment')
        check(row['id'] == votes['id'], 'Vote order')
        choices = dict(neither='00', both='11', first='10', last='01')
        choices.update({k:decide(v) for k,v in controls(row['turns'], w).items()})
        choices.update(predictions(pred, row['id']))
        rows.append(dict(**row, repo=project, source=label['urls'], gap=label['offset'][1]-label['offset'][0],
                         status=label['status'], gold=statuses(label['status']), blind=majority(votes['votes']),
                         unanimous=len(set(votes['votes'])) == 1, versions=pair(row['turns']), choices=choices))
    check(len(rows) == len(set(r['id'] for r in rows)), 'Duplicate ID')
    snapshot = attach_search(rows)
    return rows, dict(comments=comments, training=len(train), train_repos=len(dev), queries=snapshot,
                      score_sha256=digest(scores), saved=scores.resolve() == (D/'external.jsonl').resolve())


def reachable(bits, ranks, k):
    """A negative is never a successful retrieval. Missing data is distinct from a miss."""
    selected = [v for b,v in zip(bits, ranks, strict=True) if b == '1']
    check(None not in selected, 'Missing required query')
    return bool(selected) and all(1 <= v <= k for v in selected)


def bootstrap(rows, target):
    """Use the same 5,000 draws of complete repositories for every paired contrast."""
    groups, diff = {}, {k:[] for k in BASELINES}
    for r in rows:
        cluster = groups.setdefault(r['repo'], [0]*(1+len(BASELINES)))
        cluster[0] += 1
        for i,method in enumerate(BASELINES,1):
            d = int(r['choices']['tuned'] == r[target])-int(r['choices'][method] == r[target])
            diff[method].append(d)
            cluster[i] += d
    rng = random.Random(20261214)
    samples, pool = {m:[] for m in BASELINES}, list(groups.values())
    for _ in range(5000):
        draws = rng.choices(pool, k=len(pool))
        n, *net = map(sum, zip(*draws))
        for m,delta in zip(BASELINES, net):
            samples[m].append(100*delta/n)
    result = {}
    for m,values in diff.items():
        samples[m].sort()
        result[m] = dict(win=values.count(1), loss=values.count(-1), tied=values.count(0),
                         net_pp=round(100*sum(values)/len(values),2),
                         cluster95_pp=[round(samples[m][i],2) for i in (124,4874)])
    return result


def action_counts(rows, method):
    counts = turns(rows, method)
    queries = counts['correct_queries'] + counts['wrong_queries']
    useful = sum(y == chosen == '1' and 1 <= rank <= 5
                 for r in rows for y, chosen, rank in zip(r['gold'], r['choices'][method], r['ranks']))
    return dict(**counts, queries=queries, useful_top5=useful)


def retrieve(rows, target, k, paired=False):
    positive = [r for r in rows if '1' in r[target]]
    scored = []
    ceiling = 0
    for r in positive:
        accessible = reachable(r[target], r['ranks'], k)
        ceiling += accessible
        scored.append(dict(repo=r['repo'], gold=True, choices={
            m:accessible and r['choices'][m] == r[target] for m in METHODS}))
    result = dict(ceiling=ceiling, **rates(scored))
    if paired and scored:
        result['paired'] = bootstrap(scored, 'gold')
    return result


def summary(rows, target):
    n = lambda r:r[target].count('1')
    groups = {'all':rows, 'single':[r for r in rows if n(r) == 1],
              'double':[r for r in rows if n(r) == 2], 'negative':[r for r in rows if not n(r)],
              'adjacent':[r for r in rows if r['gap'] == 1],
              'unanimous':[r for r in rows if r['unanimous']]}
    for prefix, old in [('prior', True), ('added', False)]:
        groups[prefix] = [r for r in rows if r['prior'] == old]
        groups[prefix+'_single'] = [r for r in groups[prefix] if n(r) == 1]
    selection = {g:rates(data,target) for g,data in groups.items()}
    selection['all']['paired'] = bootstrap(rows, target)
    result = dict(selection=selection)
    for k in (1, 5):
        result['top'+str(k)] = {g:retrieve(data,target,k,g == 'all' and k == 5)
                                for g,data in groups.items() if g != 'negative'}
    return result


def run(args):
    rows, meta = panel(args.predictions)
    result = dict(meta=meta, gold=summary(rows,'gold'), blind=summary(rows,'blind'),
                  agreement=sum(r['gold'] == r['blind'] for r in rows),
                  actions={m:action_counts(rows,m) for m in METHODS},
                  search_matrix={y:dict(Counter(rank for r in rows for bit,rank in zip(r['gold'],r['ranks'])
                                                if bit == y)) for y in '01'},
                  distribution=dict(Counter(r['gold'] for r in rows)))
    print('Score source:', 'published run' if meta['saved'] else 'external file')
    for target in ('gold', 'blind'):
        for metric in ('selection', 'top1', 'top5'):
            x = result[target][metric]['all']
            print(target, metric, 'n =', x['n'], 'ceiling =', x.get('ceiling',x['n']), x['exact'])
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        dump(args.output/'cases.jsonl',rows)
        (args.output/'results.json').write_bytes((json.dumps(result, indent=2)+'\n').encode())
    if args.html:
        from dialogue_report import render
        args.html.write_bytes((render(rows)+'\n').encode())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, default=D/'external.jsonl')
    p.add_argument('--output', type=Path, help='New directory for results.json and cases.jsonl')
    p.add_argument('--html', type=Path, help='Optional offline case viewer')
    run(p.parse_args())
