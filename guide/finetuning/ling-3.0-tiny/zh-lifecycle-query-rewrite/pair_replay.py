"""Recompute the table from compact query orders and binary choices on a CPU."""
from argparse import ArgumentParser
from pathlib import Path
import json,random
from budget_check import summary,datasets,interval,SEED,DRAWS
from pair_policy import check,ties,ordering,can_recover
from dialogue_check import majority,repo
HERE=Path(__file__).resolve().parent


def compact(rows):
    keys=ties(rows)
    orders={k:ordering([v for r in rows for v in r['scores'][k]],keys) for k in rows[0]['scores']}
    flags={k:''.join(r['choices'][k] for r in rows) for k in orders}
    issues=[[r['id'],r['urls'][0],r['gap'],r['ranks'],r['votes']] for r in rows]
    return dict(issues=issues,orders=orders,choices=flags)


def restore(bundle):
    issues=bundle['issues']
    n=len(issues)
    size=2*n
    orders=bundle['orders']
    choices=bundle['choices']
    check(len({a[0] for a in issues})==n and len({repo(a[1]) for a in issues})==n,'Issue or repository repeated')
    check(set(orders)==set(choices),'Missing decisions')
    scores={}
    for k,order in orders.items():
        check(sorted(order)==list(range(size)),'Orders must permute all version positions')
        check(len(choices[k])==size and not set(choices[k])-set('01'),'Expected a bit per position')
        scores[k]=[0]*size
        for i,x in enumerate(order):
            scores[k][x]=size-i
    rows=[]
    for j,(ident,url,gap,ranks,votes) in enumerate(issues):
        check(len(ranks)==2 and all(type(r) is int and 0<=r<=5 for r in ranks),'Invalid source ranks')
        lo,hi=2*j,2*j+2
        rows.append(dict(id=ident,repo=repo(url),gap=gap,gold=majority(votes),votes=votes,ranks=ranks,
                         choices={k:choices[k][lo:hi] for k in choices},scores={k:scores[k][lo:hi] for k in scores}))
    return rows


def replay(path,uncertainty=False):
    return summary(restore(json.loads(path.read_bytes())),uncertainty)


def strict_area(order,targets,weights):
    """Mean number of exact recoveries across all budget prefixes with whole-issue copies."""
    n=2*sum(weights)
    seen=[0]*len(targets)
    position=total=0
    for slot in order:
        j,i=divmod(slot,2)
        weight=weights[j]
        before=seen[j]==targets[j]
        seen[j]|=2>>i
        change=int(seen[j]==targets[j])-int(before)
        # The copies make the same transition on consecutive requests.
        total+=change*(weight*(n-position)-weight*(weight-1)//2)
        position+=weight
    return total/n


def strict_prefix_intervals(bundle,report):
    """Supplementary analysis. No choice of a budget, threshold or weights here."""
    rows=restore(bundle)
    targets=[int(r['gold'],2) if can_recover(r) else -1 for r in rows]
    names=('old230','old451','old230Policy','old451Policy','control','raw')
    orders=bundle['orders']
    n=len(rows)
    rng=random.Random(SEED)
    samples={k:[] for k in names}
    for k in (*names,'tuned'):
        check(round(strict_area(orders[k],targets,[1]*n),5)==report['methods'][k]['avg_strict'],'Area mismatch')
    for _ in range(DRAWS):
        w=[0]*n
        for j in rng.choices(range(n),k=n):w[j]+=1
        candidate=strict_area(orders['tuned'],targets,w)
        for k in names:samples[k].append(candidate-strict_area(orders[k],targets,w))
    return {k:interval(samples[k]) for k in names}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,default=HERE/'pair_snapshot.json')
    p.add_argument('--bootstrap',action='store_true')
    p.add_argument('--budget',type=int,default=100)
    p.add_argument('--rebuild',action='store_true',help='Read local experiment and predictions, then check the snapshot')
    a=p.parse_args()
    if a.rebuild:
        reserve=a.snapshot.name=='priority_snapshot.json'
        original=datasets(Path('reserve' if reserve else 'experiment'),
                          Path('reserve-report/predictions.jsonl' if reserve else 'predictions.jsonl'))
        rebuilt=compact(original)
        check(rebuilt==json.loads(a.snapshot.read_bytes()),'The published snapshot differs')
    report,curves=replay(a.snapshot,a.bootstrap)
    check(1<=a.budget<=report['n']*2,'Budget must be 1 through twice the test size')
    print(f"Strict denominator {report['positive']} | exact denominator {report['n']} | lookup budget {a.budget}")
    print('method           average  covered  strict@B  mean@all-B   individual-strict  exact  requests  missed')
    for k in ('native','native3','hybrid451','hybrid','control','old230','old451','old230Policy',
              'old451Policy','raw','rankerOnly','tuned'):
        if k not in report['methods']:
            continue
        v=report['methods'][k]
        print(f"{k:<17}{v['avg']:>7.3f}{curves[k]['issues'][a.budget]:>9}"
              f"{curves[k]['strict'][a.budget]:>10}{v['avg_strict']:>12.3f}{v['strict']:>20}"
              f"{v['exact']:>7}{v['queries']:>10}{v['missed']:>8}")
    if a.bootstrap:
        for m in ('old230','old451','old230Policy','old451Policy','hybrid451','hybrid','control'):
            print('policy vs', m, report['paired'][m])
        for m in ('old230','old451','hybrid','controlRaw'):
            print('raw ranking vs', m, report['raw_vs'][m])
        print('Supplementary mean strict prefix differences, 95% intervals',
              strict_prefix_intervals(json.loads(a.snapshot.read_bytes()),report))


if __name__=='__main__':
    main()
