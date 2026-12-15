"""Exploratory control and source-search replay. Added after the main 202-issue result."""
import argparse
import json
from pathlib import Path

from dialogue_check import check, decide, turns, validate
from dialogue_rules import fit, controls
from fit_tickets import fold
from focus_data import lines, digest
from fresh_check import F, development, evaluate, verify, paired
from search_replay import rank, reachable

ARMS = ('native','inverse','calibrated','previous','rule','svm','hybrid','grid','tuned','tuned90','hybrid90')


def choose(train,labels):
    """Tune the non-Ling control using out-of-fold decisions in the training pool only."""
    groups=[fold(validate(x,y,False)) for x,y in zip(train,labels,strict=True)]
    sample=[]
    for k in range(5):
        w=fit([x for x,g in zip(train,groups) if g!=k],[y for y,g in zip(labels,groups) if g!=k])
        for x,y,g in zip(train,labels,groups):
            if g!=k:
                continue
            scores=controls(x['turns'],w)
            sample.append((*scores['svm'],*scores['rule'],*(c=='f' for c in y['status'])))
    candidates=[]
    for multiplier in (0,.125,.25,.5,1.):
        combined=[(a+multiplier*c,b+multiplier*d,p,q) for a,b,c,d,p,q in sample]
        for i in range(-20,21):
            threshold=i/20
            n=sum((a>threshold)==p and (b>threshold)==q for a,b,p,q in combined)
            candidates.append((-n,abs(threshold),abs(multiplier-.5),threshold,multiplier))
    neg,_,_,cutoff,weight=min(candidates)
    return dict(choices=len(candidates),oof_exact=-neg,weight=weight,cutoff=cutoff)


def read_ranks(rows,hits):
    needed=[(r['id'],i) for r in rows for i,bit in enumerate(r['gold']) if bit=='1']
    check(needed==[(q['id'],q['i']) for q in hits],'Wrong search panel')
    index=dict(zip(needed,hits,strict=True))
    for r in rows:
        no=int(r['source'][0].split('#')[0].split('/')[-1])
        r['ranks']=[rank(index[r['id'],i],v,no) if r['gold'][i]=='1' else None
                    for i,v in enumerate(r['versions'])]


def scope(rows, k=None):
    scored=[]
    possible=0
    for r in rows:
        hit=True if k is None else reachable(r['gold'],r['ranks'],k)
        possible+=hit
        scored.append(dict(repo=r['repo'],gold=True,choices={
            method:hit and r['choices'][method]==r['gold'] for method in ARMS}))
    return dict(n=len(scored),ceiling=possible,exact={m:sum(r['choices'][m] for r in scored) for m in ARMS},
                paired={m:paired(scored,'tuned',m) for m in ('native','hybrid','grid')})


def run(output,skip_search):
    verify()
    train,labels=development()
    grid=choose(train,labels)
    w=fit(train,labels)
    rows=evaluate(F/'scores.jsonl',F/'head.json')
    for r in rows:
        scores=controls(r['turns'],w)
        r['choices']['grid']=decide([s+grid['weight']*c-grid['cutoff']
                                     for s,c in zip(scores['svm'],scores['rule'])])
    affected=[r for r in rows if '1' in r['gold']]
    report=dict(selection=grid,grid_actions=turns(rows,'grid'),all=scope(rows),
                positive=scope(affected),negative=scope([r for r in rows if r['gold']=='00']))
    if not skip_search:
        expected = (F/'search.sha256').read_text(encoding='ascii').strip()
        check(expected==digest(F/'search.jsonl'),'Search digest mismatch')
        read_ranks(rows,lines(F/'search.jsonl'))
        report['top5']=scope(affected,5)
        print('All selected and found in top five:',report['top5']['exact'],'of',len(affected))
    output.mkdir(exist_ok=True,parents=True)
    (output/'challenge.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(grid, 'held-out exact',report['all']['exact']['grid'])
    print('Tuned vs grid',report['all']['paired']['grid'])
    print('Exact selection on positive issues',report['positive']['exact'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('fresh-replay'))
    p.add_argument('--skip-search',action='store_true')
    args=p.parse_args()
    run(args.output,args.skip_search)
