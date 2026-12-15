"""Offline comparison of strict per-issue retrieval and complete batch curves. Python 3.10+."""
from argparse import ArgumentParser
from pathlib import Path
import json,math,random,re
from collections import Counter
from pair_policy import (lines,check,coverage,ties,ordering,can_recover,useful,raw_digest,repo,bits,discount)
from focus_data import VERSION
from fit_dialogue import pair
from dialogue_check import majority
from search_replay import rank

COMPARE=('old230','old451','hybrid451','hybrid','control','controlRaw','native','native3','old230Policy','old451Policy','raw')
SEED=20261215
DRAWS=5000


def normalize(s):
    return re.sub(r'\s+','',VERSION.sub('#',s)).casefold()


def datasets(data,predictions):
    dev=lines(data/'development.jsonl')
    used={repo(r['urls'][0]) for r in dev}
    forbidden={normalize(t) for x in lines(data/'dev-inputs.jsonl') for t in x['turns']}
    rows=lines(data/'test-inputs.jsonl')
    check(len(dev)==653 and len(used)==591 and len(rows)>100,'Unexpected development or test panel')
    labs=lines(data/'labels.jsonl')
    searches=lines(data/'search.jsonl')
    pred=lines(predictions)
    check(len(searches)==len(rows)*2 and len(set(p['id'] for p in pred))==len(rows),'Incomplete data')
    for j,(row,l,q) in enumerate(zip(rows,labs,pred,strict=True)):
        check(row['id']==l['id']==q['id'] and set(row)=={'id','turns'},'Unaligned input')
        r=repo(l['urls'][0])
        check(r not in used and r==repo(l['urls'][1]),'Shared repository')
        check(l['urls'][0].split('#')[0]==l['urls'][1].split('#')[0],'Wrong source')
        check(l['created'][0]<l['created'][1] and l['receipts'][0]['updated']<=l['created'][1],'Chronology')
        used.add(r)
        for t in row['turns']:
            a=normalize(t)
            check(a not in forbidden,'Repeated masked text')
            forbidden.add(a)
        source=int(l['urls'][0].split('#')[0].rsplit('/',1)[1])
        ranks=[]
        for i,version in enumerate(pair(row['turns'])):
            hit=searches[2*j+i]
            check((hit['id'],hit['i'])==(row['id'],i),'Mismatched rank')
            ranks.append(rank(hit,version,source))
        check(all(len(v)==2 and all(math.isfinite(z) for z in v) for v in q['scores'].values()),'Scores')
        check(set(q['scores'])==set(q['choices']) and all(re.fullmatch('[01]{2}',v) for v in q['choices'].values()),'Decisions')
        row.update(repo=r,urls=l['urls'],gap=l['offset'][1]-l['offset'][0],gold=majority(l['votes']),
                   votes=l['votes'],ranks=ranks,choices=q['choices'],scores=q['scores'])
    return rows


def decisions(rows,key):
    chosen=[r['choices'][key] for r in rows]
    hit=[int(z==r['gold']) for r,z in zip(rows,chosen)]
    strict=[int(bool(m) and can_recover(r)) for r,m in zip(rows,hit)]
    pos=sum(m for m,r in zip(hit,rows) if r['gold']!='00')
    needed=sum(r['gold'].count('1') for r in rows)
    correct=sum(x==y=='1' for z,r in zip(chosen,rows) for x,y in zip(z,r['gold']))
    queries=sum(x.count('1') for x in chosen)
    out=dict(exact=sum(hit),positive=pos,negative=sum(hit)-pos,strict=sum(strict),
             queries=queries,extra=queries-correct,missed=needed-correct)
    return out,strict,hit


def budget_curve(order,rows,good,key):
    masks=[0]*len(rows)
    covered=set()
    count=strict=0
    curve={'issues':[0],'versions':[0],'strict':[0]}
    targets=[int(r['gold'],2) if can_recover(r) else -1 for r in rows]
    for slot in order:
        j,i=divmod(slot,2)
        if good[slot]:
            covered.add(j)
            count+=1
        strict-=masks[j]==targets[j]
        masks[j]|=2>>i
        strict+=masks[j]==targets[j]
        curve['issues'].append(len(covered))
        curve['versions'].append(count)
        curve['strict'].append(strict)
    check(coverage(order,good,[1]*len(rows))==sum(curve['issues'])/len(order),'Inconsistent coverage '+key)
    return curve


def interval(samples):
    v=sorted(samples)
    return [round(v[i],4) for i in (124,4874)]


def summary(rows,bootstrap=False):
    methods=list(rows[0]['scores'])
    keys=ties(rows)
    weights=[1]*len(rows)
    good=useful(rows)
    pos=[j for j,r in enumerate(rows) if '1' in r['gold']]
    check(len(pos)>0,'No reports')
    n=len(rows)
    arms={};curves={};orders={};events={};correct={}
    for k in methods:
        scores=[s for r in rows for s in r['scores'][k]]
        order=ordering(scores,keys)
        orders[k]=order
        curve=budget_curve(order,rows,good,k)
        curves[k]=curve
        a,events[k],correct[k]=decisions(rows,k)
        a['avg']=round(coverage(order,good,weights),5)
        a['avg_strict']=round(sum(curve['strict'])/(2*n),5)
        a['at']={str(b):curve['issues'][b] for b in [50,100,150,200,300,400,2*n] if b<=2*n}
        arms[k]=a
    for k in methods:
        a=curves['tuned']['issues'][1:];b=curves[k]['issues'][1:]
        arms[k]['comparison']=[sum(x>y for x,y in zip(a,b)),sum(x==y for x,y in zip(a,b)),sum(x<y for x,y in zip(a,b))]
    out=dict(n=n,positive=len(pos),versions=sum(r['gold'].count('1') for r in rows),
             reachable=sum(map(can_recover,rows)),unanimous=sum(len(set(r['votes']))==1 for r in rows),
             adjacent=sum(r['gap']==1 for r in rows),methods=arms)
    if bootstrap:
        rng=random.Random(SEED)
        # The second panel uses only the original two prompts. Never impute a third.
        compare=tuple(k for k in COMPARE if k!='native3' or k in orders)
        gt={k:[] for k in compare}
        raw={k:[] for k in ('old230','old451','hybrid','controlRaw')}
        strict={k:[] for k in compare}
        ids=list(range(n))
        for _ in range(DRAWS):
            w=[0]*n
            for j in rng.choices(ids,k=n):w[j]+=1
            score={k:coverage(orders[k],good,w) for k in (*compare,'tuned')}
            positives=rng.choices(pos,k=len(pos))
            for k in compare:
                gt[k].append(score['tuned']-score[k])
                strict[k].append(sum(events['tuned'][j]-events[k][j] for j in positives)*100/len(pos))
            for k in raw:raw[k].append(score['raw']-score[k])
        out['paired']={}
        for k in compare:
            delta=[events['tuned'][j]-events[k][j] for j in pos]
            out['paired'][k]=dict(coverage=round(arms['tuned']['avg']-arms[k]['avg'],4),
                                  coverage95=interval(gt[k]),strict_wins=delta.count(1),strict_losses=delta.count(-1),
                                  strict_pp=round(sum(delta)*100/len(pos),4),strict95=interval(strict[k]))
        out['raw_vs']={k:dict(gain=round(arms['raw']['avg']-arms[k]['avg'],4),ci95=interval(raw[k])) for k in raw}
    return out,curves


def run(data,predictions,output):
    rows=datasets(data,predictions)
    out,curves=summary(rows,True)
    out['sensitivity']={}
    for name in ('reader1','reader2','reader3','unanimous','adjacent'):
        if name.startswith('reader'):
            batch=[dict(r,gold=r['votes'][int(name[-1])-1]) for r in rows]
        else:
            batch=[r for r in rows if (len(set(r['votes']))==1 if name=='unanimous' else r['gap']==1)]
        if batch and any(x['gold']!='00' for x in batch):
            extra,_=summary(batch)
            out['sensitivity'][name]=extra
    output.mkdir(exist_ok=True,parents=True)
    for name,record in [('results',out),('curves',curves)]:
        (output/(name+'.json')).write_bytes((json.dumps(record,indent=2,sort_keys=True)+'\n').encode())
    (output/'cases.jsonl').write_bytes(b''.join((json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n').encode() for x in rows))
    print('Repositories',len(rows),'reported',out['positive'],'reachable',out['reachable'],'unanimous',out['unanimous'])
    for k,s in out['methods'].items():
        print(k,'average',s['avg'],'strict',s['strict'],'selection',s['exact'],'missed',s['missed'],'extra',s['extra'])
    print('vs hybrid',out['paired']['hybrid'],'raw vs old heads',out['raw_vs'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('experiment'))
    p.add_argument('--predictions',type=Path,default=Path('predictions.jsonl'))
    p.add_argument('--output',type=Path,default=Path('report'))
    a=p.parse_args()
    run(a.data,a.predictions,a.output)
