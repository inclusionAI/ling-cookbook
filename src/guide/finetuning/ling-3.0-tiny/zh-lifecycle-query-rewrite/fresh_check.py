"""Recompute the independent-repository extension from scores, labels and training files."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re

from dialogue_check import D, check, decide, majority, repo, turns, validate
from dialogue_rules import controls, fit
from fit_dialogue import pair
from focus_data import VERSION, digest, dump, lines
from refit import F, development

LEARNED = ('direct','inverse','native','calibrated','previous','tuned')
CONTROLS = ('rule','svm','hybrid')
ALTERNATE = ('hybrid90','tuned90')
METHODS = ('none','both') + CONTROLS + LEARNED + ALTERNATE
BASELINES = ('native','inverse','calibrated','previous','rule','svm','hybrid')


def masked(text):
    return re.sub(r'\s+','',VERSION.sub('#',text)).casefold()


def verify():
    manifest = json.loads((F/'checksums.json').read_bytes())
    for name,sha in manifest.items():
        check(digest(D.parent/name)==sha, 'Unexpected change: '+name)
    dev, test = [lines(F/(name+'-run.json'))[0] for name in ('dev','test')]
    check(test['inputs']==digest(F/'inputs.jsonl'), 'Wrong external inputs')
    for meta in (dev,test):
        check(meta['encoder']==digest(D.parent/'fit_dialogue.py')
              and meta['exporter']==digest(D.parent/'cache_ling.py'), 'Wrong encoder')
    head, = lines(F/'head.json')
    check(head['training']['states']==dev['states'] and head['training']['inputs']==dev['inputs']
          and head['training']['labels']==[digest(D/k) for k in ('train-labels.jsonl','labels.jsonl')],
          'Unmatched training inputs')
    check(all(math.isfinite(head['review'][k]['cutoff']) and head['review'][k]['cutoff']<=0
              for k in ('tuned','hybrid')), 'Invalid threshold')


def validate_issue(x,y):
    check(set(x)=={'id','turns'} and x['id']==y['id'], 'Leaked label or wrong ID')
    versions=pair(x['turns'])
    a,b=y['urls']
    check(repo(a)==repo(b) and a!=b and a.split('#')[0]==b.split('#')[0], 'Wrong source')
    i,j=y['offset']
    check(0<=i<j<100 and j-i<=25 and y['created'][0]<y['created'][1]
          and y['receipts'][0]['updated']<=y['created'][1], 'Wrong chronology')
    check(len(y['receipts'])==2 and all(re.fullmatch('[0-9a-f]{64}',r['sha256']) for r in y['receipts']),
          'Invalid source digest')
    check(y['pool'] in ('fresh','candidate') and max(map(len,x['turns']))<=130
          and sum(map(len,x['turns']))<=195, 'Out of scope')
    return versions


def decisions(x,p,w,head):
    check(x['id']==p['id'] and set(p)==set(LEARNED)|{'id'}, 'Unexpected prediction fields')
    scores={**controls(x['turns'],w),**{m:p[m] for m in LEARNED}}
    choices={'none':'00','both':'11',**{k:decide(v) for k,v in scores.items()}}
    check(all(abs((a+b)/2-n)<1e-8 for a,b,n in zip(
          p['direct'],p['inverse'],p['native'],strict=True)), 'Inconsistent native score')
    for k in ('tuned','hybrid'):
        cutoff=head['review'][k]['cutoff']
        choices[k+'90']=''.join('1' if z>cutoff else '0' for z in scores[k])
    return choices


def evaluate(path,weights):
    train, labels=development()
    projects={validate(x,l,False) for x,l in zip(train,labels,strict=True)}
    blocked={masked(t) for x in train for t in x['turns']}
    seen, ids, rows=set(),set(),[]
    w=fit(train,labels)
    head,=lines(weights)
    for x,y,p in zip(lines(F/'inputs.jsonl'),lines(F/'labels.jsonl'),lines(path),strict=True):
        versions=validate_issue(x,y)
        project=repo(y['urls'][0])
        check(project not in seen|projects and x['id'] not in ids,'Duplicate issue or repository leakage')
        seen.add(project)
        ids.add(x['id'])
        for s in x['turns']:
            check(masked(s) not in blocked,'Repeated masked text')
            blocked.add(masked(s))
        gold=majority(y['votes'])
        rows.append(dict(**x,repo=project,source=y['urls'],gap=y['offset'][1]-y['offset'][0],
                         pool=y['pool'],versions=versions,gold=gold,unanimous=len(set(y['votes']))==1,
                         longer=max(map(len,x['turns']))>76 or sum(map(len,x['turns']))>114,
                         choices=decisions(x,p,w,head)))
    return rows


def paired(rows,method,baseline):
    # Exactly one issue per test repository. A paired bootstrap over rows resamples repositories.
    check(len(rows)==len({r['repo'] for r in rows})>0,'Expected distinct repositories')
    diff=[int(r['choices'][method]==r['gold'])-int(r['choices'][baseline]==r['gold']) for r in rows]
    rng=random.Random(20261215)
    n=len(rows)
    values=sorted(sum(rng.choices(diff,k=n)) for _ in range(5000))
    return dict(win=diff.count(1),loss=diff.count(-1),tie=diff.count(0),pp=round(100*sum(diff)/n,2),
                ci95=[round(100*values[i]/n,2) for i in (124,4874)])


def stats(rows):
    exact=lambda r,k:r['choices'][k]==r['gold']
    def group(part):
        return dict(n=len(part),exact={k:sum(exact(r,k) for r in part) for k in METHODS})
    slices=dict(all=rows,adjacent=[r for r in rows if r['gap']==1],
                unanimous=[r for r in rows if r['unanimous']],
                longer=[r for r in rows if r['longer']])
    for name in ('fresh','candidate'):
        slices[name]=[r for r in rows if r['pool']==name]
    for bits in ('00','10','01','11'):
        slices[bits]=[r for r in rows if r['gold']==bits]
    changes={k:paired(rows,'tuned',k) for k in BASELINES}
    changes['tuned90_vs_hybrid90']=paired(rows,'tuned90','hybrid90')
    changes['tuned90_vs_tuned']=paired(rows,'tuned90','tuned')
    return dict(slices={g:group(part) for g,part in slices.items()},paired=changes,
                actions={k:turns(rows,k) for k in METHODS},
                positive=sum(r['gold'].count('1') for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,default=F/'scores.jsonl')
    p.add_argument('--weights',type=Path,default=F/'head.json')
    p.add_argument('--output',type=Path,default=Path('fresh-replay'))
    args=p.parse_args()
    verify()
    rows=evaluate(args.predictions,args.weights)
    report=stats(rows)
    args.output.mkdir(exist_ok=True,parents=True)
    dump(args.output/'cases.jsonl',rows)
    (args.output/'results.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print('Exact sets',report['slices']['all'])
    for name in ('native','previous','rule','hybrid','tuned','hybrid90','tuned90'):
        v=report['actions'][name]
        print(name, 'extra',v['wrong_queries'],'missed',v['missed'],'recall',v['recall'])
    print('Tuned vs blend',report['paired']['hybrid'])


if __name__=='__main__':
    main()
