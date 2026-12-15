"""Use two Ling views for strict queries and pairwise ranking. Offline, no labels."""
import argparse,json,re
from pathlib import Path
from pair_policy import (lines,dump,check,bits,ties,ordering,discount)
from predict_pair import project
from fit_dialogue import pair
from focus_check import query
from reserve_check import independent


def plan(data,projects,selection,ranking,budget=None,order_by='tuned'):
    allowed=('tuned','raw','old230','old451','old230Policy','old451Policy')
    check(order_by in allowed and (budget is not None or order_by=='tuned'),'Ranking requires a budget')
    earlier=None
    if order_by.startswith('old'):
        name=order_by.removesuffix('Policy')+'.json'
        earlier=lines(Path(__file__).resolve().parent/'experiment'/name)[0]['tuned']
    rows=lines(data/'test-inputs.jsonl')
    check(len({r['id'] for r in rows})==len(rows)>0,'Duplicate or empty input')
    check(set(projects)=={r['id'] for r in rows},'Mismatched repositories')
    check(all(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',v) and '..' not in v for v in projects.values()),
          'Expected owner/repository')
    results=[];items=[];order=[]
    for r,(pairs,sv,z,priority) in zip(rows,independent(rows,data/'cache/test',selection,ranking),strict=True):
        # Optional compatibility mode. This never changes the new strict decisions.
        if earlier:
            z=project(pairs,earlier)
            priority=discount(z,ranking['selection']['alpha']) if order_by.endswith('Policy') else z
        elif order_by=='raw':
            priority=z
        answers=bits(sv,selection['cutoff'])
        keep=[]
        for pos,ver in enumerate(pair(r['turns'])):
            task=dict(id=r['id'],position=pos+1,version=ver,**query(projects[r['id']],ver))
            if answers[pos]=='1':keep.append(task)
            items.append(dict(**task,order_by=order_by,raw=z[pos],priority=priority[pos],strict_selected=answers[pos]=='1'))
            order.append(priority[pos])
        results.append(dict(id=r['id'],choice=answers,clarify=not keep,requests=keep))
    if budget is None:return results
    check(0<=budget<=len(items),'Out of range')
    return [items[i] for i in ordering(order,ties(rows))[:budget]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('reserve'))
    p.add_argument('--strict',type=Path,default=Path('chosen.json'))
    p.add_argument('--ranking',type=Path,default=Path('ranker.json'))
    p.add_argument('--budget',type=int)
    p.add_argument('--order-by',choices=('tuned','raw','old230','old451','old230Policy','old451Policy'),
                   default='tuned',help='Reproduce earlier schedules or compare raw scores using the same cached states')
    p.add_argument('--output',type=Path,required=True)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--repo')
    g.add_argument('--projects',type=Path)
    a=p.parse_args()
    if a.repo:projects={r['id']:a.repo for r in lines(a.data/'test-inputs.jsonl')}
    else:projects=json.loads((a.projects or (a.data/'projects.json')).read_bytes())
    check(not a.output.exists(),'Choose a fresh output file')
    actions=plan(a.data,projects,lines(a.strict)[0],lines(a.ranking)[0],a.budget,a.order_by)
    dump(a.output,actions)
    print('Prepared',len(actions),'records. No GitHub calls made.')


if __name__=='__main__':
    main()
