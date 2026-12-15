"""Fit frozen Ling output projections. This program has no test file arguments."""
from pathlib import Path
from argparse import ArgumentParser
from itertools import chain
from pair_policy import read_states,lines,dump,WIDTH,repo,check,discount,ordering,ties,coverage,useful,can_recover,bits
from fit_dialogue import infer
from fit_tickets import fold
from dialogue_rules import controls,fit as train_svm

# First two blocks are the original local and context prompts. Final two are the new view.
CONFIGS=[('two',2,1,0,.03),('two_low',2,1,0,.01),('three',3,1,0,.03),
         ('three_low',3,1,0,.01),('all',4,1,0,.03),('all_low',4,1,0,.01),
         ('all_strong',4,1,0,.1),('context',4,2,0,.03),('residual',4,1,.3,.03),
         ('evidence',4,3,0,.03)]
ALPHAS=(0,.25,.5,.75,1.0)


def fit(x, m, y, penalty, torch):
    """Regularized binary classification with a learned projection and a scale per prompt."""
    dim = x.shape[1] if penalty else 0
    x = x[:, :dim]
    mx, mm = x.mean(0), m.mean(0)
    a = (x-mx).square().sum(1).mean().sqrt().clamp(min=1e-8) if dim else 1
    b = m.std(0).clamp(min=1e-8)
    features = torch.cat(((x-mx)/a, (m-mm)/b), dim=1)
    coef = torch.zeros(dim+m.shape[1], dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([coef, bias], max_iter=170, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        z = features @ coef + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='sum')
        objective = loss + penalty*coef[:dim].square().sum() + 0.5*coef[dim:].square().sum()
        objective.backward()
        return objective

    opt.step(closure)
    delta = coef.detach()[:dim]/a
    scales = coef.detach()[dim:]/b
    return dict(n=y.numel(), penalty=penalty, delta=delta.tolist(), scales=scales.tolist(),
                bias=float(bias.detach()-mx @ delta-mm @ scales))


def extract(folder,inputs,plus):
    import torch
    data,offset,width=read_states(folder,inputs,plus)
    n=2*len(inputs)
    buf=bytearray(data)
    x=torch.frombuffer(buf,dtype=torch.float32,count=n*2*WIDTH).reshape(n,-1).double()
    m=torch.frombuffer(buf,dtype=torch.float64,offset=offset).reshape(n,width).clone()
    check(torch.isfinite(x).all() and torch.isfinite(m).all(),'Invalid state')
    return x,m


def matrices(data,rows):
    import torch
    x,m=extract(data/'cache/first',rows[:451],False)
    y,t=extract(data/'cache/second',rows[451:],False)
    z,u=extract(data/'cache/devplus',rows,True)
    return torch.cat([torch.cat([x,y]),z],1),torch.cat([torch.cat([m,t]),u],1)


def views(x,m,config):
    # Equalize the four blocks by development-fold training energy during fitting.
    _,count,emphasis,residual,penalty=config
    return x[:,:count*WIDTH],m[:,:min(3,count)]


def fit_view(x,m,y,config,torch):
    _,count,emphasis,residual,penalty=config
    a,b=views(x,m,config)
    scales=(a-a.mean(0)).reshape(len(x),count,WIDTH).square().sum(2).mean(0).sqrt().clamp(min=1e-8)
    if emphasis==2:scales[0]*=2
    if emphasis==3:scales[:2]*=2
    factor=(1/scales).repeat_interleave(WIDTH)
    adjusted=(a-residual*a.reshape(-1,2,a.shape[1]).flip(1).reshape_as(a))*factor
    head=fit(adjusted,b,y,penalty,torch)
    head['delta']=(torch.tensor(head['delta'],dtype=a.dtype)*factor).tolist()
    head['residual']=residual
    return head


def train_heads(rows,labels,x,m,torch):
    groups=[fold(repo(y['urls'][0])) for y in labels]
    holdouts=[torch.tensor([g==i for g in groups]).repeat_interleave(2) for i in range(5)]
    y=torch.tensor([int(b) for r in labels for b in r['gold']],dtype=x.dtype)
    configs=[]
    for cfg in CONFIGS:
        out=torch.empty_like(y)
        for hold in holdouts:
            head=fit_view(x[~hold],m[~hold],y[~hold],cfg,torch)
            v,t=views(x[hold],m[hold],cfg)
            v=v-cfg[3]*v.reshape(-1,2,v.shape[1]).flip(1).reshape_as(v)
            out[hold]=infer(v,t,head,torch)
        check(torch.isfinite(out).all(),'Bad out-of-fold scores')
        table=assess(labels,out.reshape(-1,2).tolist())
        table.update(name=cfg[0],loss=float(torch.nn.functional.binary_cross_entropy_with_logits(out,y)))
        configs.append(table)
        print(cfg[0],table,flush=True)
    # Independent choices for the two deployment objectives. No test-time blending.
    winner=max(configs,key=lambda r:(r['strict'],r['all'],r['score'], -r['loss']))
    ranking=max(configs,key=lambda r:(r['score'],r['raw'],r['strict'],-r['loss']))
    selected={winner['name'],ranking['name']}
    heads={c[0]:fit_view(x,m,y,c,torch) for c in CONFIGS if c[0] in selected}
    return dict(configs=configs,heads=heads,selection=winner['name'],ranking=ranking['name'],
                cutoff=winner['cutoff'],alpha=ranking['alpha'])


def assess(labels,scores):
    # 653 issues for correctness, 423 with archived results for strict recall and prioritization.
    used=[i for i,r in enumerate(labels) if r['ranks'] is not None]
    logged=[labels[i] for i in used]
    check(len(logged)==423,'Incomplete historical snapshots')
    keys=ties(logged)
    targets=useful(logged)
    def curve(alpha):
        priorities=list(chain.from_iterable(discount(scores[i],alpha) for i in used))
        return coverage(ordering(priorities,keys),targets,[1]*len(logged))
    areas={alpha:curve(alpha) for alpha in ALPHAS}
    alpha=max(ALPHAS,key=lambda a:(areas[a],-a))
    # Seek joint correctness for reported cases, without sacrificing >1 percentage point overall.
    eligible=[can_recover(r) if r['ranks'] is not None else False for r in labels]
    measures=[]
    for cutoff in [i/10 for i in range(-15,16)]:
        hit=[bits(s,cutoff)==y['gold'] for s,y in zip(scores,labels,strict=True)]
        strict=sum(a and b for a,b in zip(hit,eligible))
        measures.append((strict,sum(hit),-abs(cutoff),cutoff))
    peak=max(x[1] for x in measures)
    strict,exact,_,cutoff=max(x for x in measures if x[1]>=peak-6)
    return dict(all=exact,strict=strict,cutoff=cutoff,score=round(areas[alpha],5),alpha=alpha,raw=round(areas[0],5))


def as_status(rows):
    return [dict(status=''.join('f' if c=='1' else 'u' for c in x['gold'])) for x in rows]


def traditional(rows,labels):
    groups=[fold(repo(y['urls'][0])) for y in labels]
    oof=[None]*len(rows)
    for k in range(5):
        model=train_svm([x for x,g in zip(rows,groups) if g!=k],as_status([y for y,g in zip(labels,groups) if g!=k]))
        for i,(x,g) in enumerate(zip(rows,groups)):
            if k==g:oof[i]=controls(x['turns'],model)
    scores=[]
    for w in (0,.125,.25,.5,1.):
        # Put all control margins on a comparable probability scale using training-only log loss.
        z=[[s+w*r for s,r in zip(row['svm'],row['rule'])] for row in oof]
        import math
        def loss(temperature):
            return sum(math.log1p(math.exp((1-2*int(t))*v*temperature))
                       for item,u in zip(labels,z) for v,t in zip(u,item['gold']))
        scale=min((.25,.5,1,1.5,2,3,4),key=loss)
        score=assess(labels,[[a*scale,b*scale] for a,b in z])
        scores.append(dict(weight=w,scale=scale,**score))
    return dict(configs=scores,selection=max(scores,key=lambda z:(z['strict'],z['all'],z['score'])),
                ranking=max(scores,key=lambda z:(z['score'],z['raw'],z['strict'])))


def run(data,output):
    import torch
    torch.set_num_threads(1)
    rows=lines(data/'dev-inputs.jsonl')
    labels=lines(data/'development.jsonl')
    check(len(rows)==len(labels)==653 and all(r['id']==l['id'] for r,l in zip(rows,labels)),'Alignment')
    x,m=matrices(data,rows)
    result=train_heads(rows,labels,x,m,torch)
    result['control']=traditional(rows,labels)
    print('Selected',result['selection'],result['ranking'],result['cutoff'],result['alpha'],result['control']['selection'])
    dump(output,[result])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('experiment'))
    p.add_argument('--output',type=Path,default=Path('chosen.json'))
    args=p.parse_args()
    run(args.data,args.output)
