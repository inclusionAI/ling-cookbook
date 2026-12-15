"""Score masked states without access to any held-out answers, queries or test metadata."""
from argparse import ArgumentParser
from pathlib import Path
import math
from dialogue_rules import fit,controls
from pair_policy import (lines,dump,states_for_inference,linear,bits,discount,check,raw_digest)
from train_pair import as_status


def residual_view(x,y,head):
    delta=head.get('residual',0)
    return [a-delta*b for a,b in zip(x,y,strict=True)] if delta else x


def project(pairs,head):
    return [linear(residual_view(pairs[i][0],pairs[1-i][0],head),pairs[i][1],head) for i in range(2)]


def series(raw,config):
    return [(s+config['weight']*r)*config['scale'] for s,r in zip(raw['svm'],raw['rule'],strict=True)]


def score(data,weights,output):
    inputs=lines(data/'test-inputs.jsonl')
    train=lines(data/'dev-inputs.jsonl')
    labels=lines(data/'development.jsonl')
    params,=lines(weights)
    older,=lines(data/'old230.json')
    previous,=lines(data/'old451.json')
    svm=fit(train,as_status(labels))
    frozen=fit(train[:451],lines(data/'original451.jsonl'))
    state=states_for_inference(data,inputs)
    values=[]
    for r in inputs:
        pairs=[next(state),next(state)]
        raw=controls(r['turns'],svm)
        margins=[m for x,m in pairs]
        old=project(pairs,older['tuned'])
        last=project(pairs,previous['tuned'])
        main=project(pairs,params['heads'][params['selection']])
        ranking=project(pairs,params['heads'][params['ranking']])
        strict=params['control']['selection']
        sched=params['control']['ranking']
        comp=series(raw,strict)
        comp_rank=series(raw,sched)
        alpha=params['alpha']
        # Sorting and strict selection operate separately. Every control can keep its own ordering.
        scores=dict(**raw,hybrid451=controls(r['turns'],frozen)['hybrid'],
                    direct=[v[0] for v in margins],context=[v[1] for v in margins],
                    evidence=[v[2] for v in margins],native=[sum(v[:2])/2 for v in margins],
                    native3=[sum(v)/3 for v in margins],old230=old,old451=last,
                    controlRaw=comp_rank,control=discount(comp_rank,sched['alpha']),
                    raw=ranking,tuned=discount(ranking,alpha),strictHead=main,
                    old230Policy=discount(old,alpha),old451Policy=discount(last,alpha))
        choices={k:bits(s) for k,s in scores.items()}
        choices['tuned']=bits(main,params['cutoff'])
        choices['control']=bits(comp,strict['cutoff'])
        choices['old230Policy']=choices['old230']
        choices['old451Policy']=choices['old451']
        check(all(math.isfinite(v) for z in scores.values() for v in z),'Nonfinite margin')
        values.append(dict(id=r['id'],scores=scores,choices=choices,control_selection=comp))
    check(next(state,None) is None,'Unused states')
    dump(output,values)
    print('Predictions',len(values),raw_digest(output))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('experiment'))
    p.add_argument('--weights',type=Path,default=Path('chosen.json'))
    p.add_argument('--output',type=Path,default=Path('predictions.jsonl'))
    a=p.parse_args()
    score(a.data,a.weights,a.output)
