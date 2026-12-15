"""Check the second, disjoint panel. No new fitting is done in this program."""
from pathlib import Path
from argparse import ArgumentParser
import json,struct,math,shutil
from pair_policy import (lines,dump,read_states,check,bits,discount,repo,ties,ordering)
from predict_pair import project,series
from train_pair import as_status
from dialogue_rules import fit,controls
from budget_check import datasets,run,normalize
from focus_check import query
from fit_dialogue import pair


def two_views(folder,rows):
    check(all(set(r)=={'id','turns'} for r in rows),'Input must be unlabelled')
    raw,start,width=read_states(folder,rows)
    for i in range(len(rows)):
        yield [(struct.unpack_from('<3072f',raw,j*12288),struct.unpack_from('<dd',raw,start+j*16))
               for j in (i*2,i*2+1)]


def independent(rows,states,strict,ranker):
    check(ranker['selection']['config'][0]==2,'Expected a two-view ranker')
    for row,pairs in zip(rows,two_views(states,rows),strict=True):
        sv=project(pairs,strict['heads'][strict['selection']])
        z=project(pairs,ranker['head'])
        yield pairs,sv,z,discount(z,ranker['selection']['alpha'])


def score(data,dev,main,ranker,output):
    inputs=lines(data/'test-inputs.jsonl')
    train=lines(dev/'dev-inputs.jsonl')
    original=fit(train[:451],lines(dev/'original451.jsonl'))
    svm=fit(train,as_status(lines(dev/'development.jsonl')))
    earlier,=lines(dev/'old230.json')
    prior,=lines(dev/'old451.json')
    sc=main['control']['selection']
    rc=main['control']['ranking']
    spec=ranker['selection']
    alpha=spec['alpha']
    results=[]
    for row,(pairs,sv,z,priority) in zip(inputs,independent(inputs,data/'cache/test',main,ranker),strict=True):
        base=controls(row['turns'],svm)
        native=[sum(v)/2 for _,v in pairs]
        a=project(pairs,earlier['tuned'])
        b=project(pairs,prior['tuned'])
        ctrl=series(base,rc)
        scores=dict(**base,hybrid451=controls(row['turns'],original)['hybrid'],native=native,
                    old230=a,old451=b,old230Policy=discount(a,alpha),old451Policy=discount(b,alpha),
                    controlRaw=ctrl,control=discount(ctrl,rc['alpha']),strictHead=sv,
                    raw=z,tuned=priority,rankerOnly=z)
        choices={k:bits(v) for k,v in scores.items()}
        choices.update(old230Policy=bits(a),old451Policy=bits(b),tuned=bits(sv,main['cutoff']),
                       control=bits(series(base,sc),sc['cutoff']),rankerOnly=bits(z,spec['cutoff']))
        results.append(dict(id=row['id'],scores=scores,choices=choices))
    dump(output,results)


def audit(data,dev,main,ranker,output):
    reserved=lines(data/'test-inputs.jsonl')
    earlier=lines(dev/'test-inputs.jsonl')
    occupied={normalize(t) for r in earlier for t in r['turns']}
    check(not any(normalize(t) in occupied for r in reserved for t in r['turns']),'Previous comment repeated')
    check(not ({repo(r['urls'][0]) for r in lines(dev/'labels.jsonl')} &
               {repo(r['urls'][0]) for r in lines(data/'labels.jsonl')}),'Previous repository repeated')
    for name in ('dev-inputs.jsonl','development.jsonl'):
        src=dev/name
        dst=data/name
        if dst.exists():check(dst.read_bytes()==src.read_bytes(),'Wrong development inputs')
        else:shutil.copyfile(src,dst)
    output.mkdir(exist_ok=True,parents=True)
    scores=output/'predictions.jsonl'
    score(data,dev,main,ranker,scores)
    run(data,scores,output)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('reserve'))
    p.add_argument('--development',type=Path,default=Path('experiment'))
    p.add_argument('--strict',type=Path,default=Path('chosen.json'))
    p.add_argument('--ranking',type=Path,default=Path('ranker.json'))
    p.add_argument('--output',type=Path,default=Path('reserve-report'))
    a=p.parse_args()
    audit(a.data,a.development,lines(a.strict)[0],lines(a.ranking)[0],a.output)
