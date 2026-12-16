"""Joint supervised fine-tuning on masked Ling features, with repository-held-out priority fitting."""
from triage import (HERE,ALPHA,WIDTH,lines,read,write,check,load_views,role_pair,digest,prefix)
from train_triage import repository,recovery,select_cutoff
from joint_state import load_pairs
from role import read_roles
from pathlib import Path
import argparse

SOURCES=('dev','j','adapt','z')
LABELS=('development','j-gold','adapt-gold','z-gold')

def panel(data,cfg,with_state=True):
    import torch
    torch.set_num_threads(1)
    dt=torch.float64
    out=[[],[]]
    inputs=lines(data/'all-inputs.jsonl')
    cache=iter(load_pairs(inputs,data/'all-state.bin')) if with_state else None
    idx=0
    for src,target in zip(SOURCES,LABELS):
        rows=lines(data/(src+'-inputs.jsonl'))
        refs=lines(data/(target+'.jsonl'))
        roles=read_roles(rows,data/(src+'-role.bin'))
        blocks=load_views(rows,data/(src+'.bin'),cfg['views'])
        for r,l,b in zip(rows,refs,blocks,strict=True):
            check(r==inputs[idx] and r['id']==l['id'],'Mismatched training data')
            idx+=1
            mode=int(r['id'] in roles)
            if mode:
                b=role_pair(b,roles[r['id']])
            if with_state:
                h,v=next(cache)
                state=(*h,*(m-sum(v)/4 for m in v))
            else:
                state=()
            out[mode].append((r,l,b,state))
    check(idx==len(inputs)==len({x['id'] for x in inputs}),'Combined training cache')
    result=[]
    for part in out:
        rows,labels,b,z=zip(*part,strict=True)
        x=torch.tensor([a[0] for pair in b for a in pair],dtype=dt).reshape(len(rows),2,-1)
        m=torch.tensor([a[1] for pair in b for a in pair],dtype=dt).reshape(len(rows),2,-1)
        y=torch.tensor([['10','01','11','00'].index(l['gold']) for l in labels])
        result.append((rows,labels,x,m,y,torch.tensor(z,dtype=dt)))
    return result

def fit(part,train,cfg,with_state=True,trace=None):
    import torch
    import torch.nn.functional as F
    rows,labels,x,m,y,z=part
    def center_scale(raw,weights):
        h=raw.reshape(-1,len(weights),WIDTH//2)
        center=h.mean(0)
        scale=(h-center).square().sum(-1).mean(0).sqrt().clamp(min=1e-7)
        scale/=raw.new_tensor(weights)
        return center.flatten(),scale.repeat_interleave(WIDTH//2)
    raw=x[train].flatten(0,1)
    xv,xd=center_scale(raw,[t for value in cfg['views'] for t in [value,value]])
    t=m[train].flatten(0,1)
    mv,md=t.mean(0),t.std(0).clamp(min=1e-6)
    inputs=torch.cat(((raw-xv)/xd,(t-mv)/md),dim=1).contiguous()
    target=y[train]
    if with_state:
        q=z[train]
        nv,nd=center_scale(q[:,:-4],[cfg['state']]*2)
        nv=torch.cat([nv,q[:,-4:].mean(0)])
        nd=torch.cat([nd,q[:,-4:].std(0).clamp(min=1e-6)])
        context=((q-nv)/nd).contiguous()
    else:
        context=raw.new_zeros((len(target),0))
    w=raw.new_zeros(inputs.shape[1],requires_grad=True)
    delta=raw.new_zeros((3,context.shape[1]),requires_grad=True)
    offset=raw.new_zeros(3,requires_grad=True)
    opt=torch.optim.LBFGS([w,delta,offset],max_iter=cfg['steps'],line_search_fn='strong_wolfe')
    width=x.size(2)
    def loss():
        opt.zero_grad()
        local=(inputs@w).reshape(-1,2)
        base=torch.cat((local,local.sum(1,keepdim=True)),1)+offset
        if with_state:
            base=base+context@delta.T
        scores=F.pad(base,(0,1))
        error=F.cross_entropy(scores,target,reduction='sum')
        single=target<2
        error=error+cfg['prefer']*F.cross_entropy(scores[single,:2],target[single],reduction='sum')
        # Penalize confusing two reported failures with a single failure or no evidence.
        log_both=scores[:,2]-torch.logsumexp(scores[:,[0,1,3]],dim=1)
        error=error+cfg['both']*F.binary_cross_entropy_with_logits(log_both,(target==2).double(),reduction='sum')
        pen=cfg['penalty']*(w[:width].square().sum()+delta[:,:-4].square().sum())
        value=error+pen+.65*(w[width:].square().sum()+delta[:,-4:].square().sum())+.02*offset.square().sum()
        if trace is not None:trace.append(float(value.detach()))
        value.backward()
        return value
    opt.step(loss)
    a=w.detach()[:width]/xd
    b=w.detach()[width:]/md
    base=dict(delta=a.tolist(),scales=b.tolist(),bias=-float(xv@a+mv@b))
    shift=offset.detach()
    if with_state:
        matrix=delta.detach()/nd
        shift=shift-matrix@nv
    layer=dict(head=base,offset=shift.tolist(),context=matrix.tolist() if with_state else [])
    logits=(x@a+m@b+base['bias'])
    out=torch.cat((logits,logits.sum(1,keepdim=True)),dim=1)+shift
    if with_state:out=out+z@matrix.T
    return layer,F.pad(out,(0,1))

def train_fold(part,cfg,with_state=True,final=True):
    import torch
    rows,labels,x,m,y,z=part
    groups=torch.tensor([int(digest(repository(t).encode()),16)%5 for t in labels])
    scores=x.new_zeros((len(y),4))
    for j in range(5):
        mask=groups==j
        _,pred=fit(part,~mask,cfg,with_state)
        scores[mask]=pred[mask]
    trace=[]
    layer=fit(part,groups>=0,cfg,with_state,trace)[0] if final else {}
    return layer,scores,dict(optimizer=trace,folds=groups.tolist(),scores=scores.tolist())

def features(logits):
    import torch
    a,b,c,d=logits.T
    z=torch.stack([torch.logaddexp(a,c)-torch.logaddexp(b,d),
                   torch.logaddexp(b,c)-torch.logaddexp(a,d)],dim=1)
    both=logits.softmax(1)[:,2:3].expand_as(z)
    p,q=z.sigmoid(),z.sigmoid().flip(1)
    design=torch.stack([z,torch.ones_like(p),p,q,p*q,both,both*p,both*q],dim=2)
    return z,design

def fit_ranker(scores,rows,labels,rates,optcfg,trace):
    import torch
    import torch.nn.functional as F
    use=[i for i,l in enumerate(labels) if l['ranks'] is not None]
    v=features(scores[use])[1]
    pr=v.new_tensor([[rates[prefix(t)] for t in rows[i]['turns']] for i in use])
    valid=torch.tensor([[c=='1' and bool(rank) for c,rank in zip(labels[i]['gold'],labels[i]['ranks'])] for i in use])
    anchor=v.new_tensor([optcfg['initial'],0,0,0,0,0,0,0])
    beta=anchor.clone().requires_grad_()
    optimizer=torch.optim.LBFGS([beta],max_iter=optcfg['steps'],line_search_fn='strong_wolfe')
    def objective():
        optimizer.zero_grad()
        raw=(v@beta).sigmoid()*pr
        lower=F.one_hot(1-raw.argmax(1),2)
        prob=raw*(1-ALPHA*raw.flip(1)*lower)
        z=torch.logit(prob.flatten().clamp(1e-12,1-1e-12))
        # Approximate global ranks. The earlier of two correct queries earns ordinary coverage.
        r=(.5+torch.sigmoid((z[:,None]-z[None,:])/optcfg['smooth']).sum(0)).reshape_as(prob)
        first=F.one_hot(prob.masked_fill(~valid,-1).argmax(1),2)
        r1=(first*r).sum(1)
        r2=((1-first)*r).sum(1)
        total=(r1*valid.any(1)).sum()
        # No separate reward for postponing a false query. Reward finishing two valid hits.
        total=total+optcfg['completion']*(r2*valid.all(1)).sum()
        early=(optcfg['cap']*z.numel()-r1).clamp(min=0)*valid.any(1)
        total=total-optcfg['early']*early.sum()
        loss=total/z.numel()+optcfg['shrink']*(beta-anchor).square().sum()
        trace.append(float(loss.detach()))
        loss.backward()
        return loss
    optimizer.step(objective)
    return beta.detach().tolist()

def shrink(part,omit):
    import torch
    r,l,x,m,y,z=part
    i=[j for j,t in enumerate(l) if int(digest(('omit/'+repository(t)).encode()),16)%5!=omit]
    return [r[j] for j in i],[l[j] for j in i],x[i],m[i],y[i],z[i]

def rates_for(data,cfg):
    hist=cfg['history']
    r=recovery(lines(data/'dev-inputs.jsonl')[:hist],lines(data/'development.jsonl')[:hist],1)
    check(cfg['scheduler']==ALPHA and r==read(data/'early.json')['rates'],'Common historical rates changed')
    return r

def train(data,cfg,with_state=True,omit=None,parts=None):
    import torch
    torch.set_num_threads(1)
    rates=rates_for(data,cfg)
    net=dict(views=cfg['views'],rates=rates,with_state=with_state)
    logs={}
    for j,part in enumerate(parts or panel(data,cfg,with_state)):
        if omit is not None:part=shrink(part,omit)
        name=('split','mixed')[j]
        args=cfg['sets'][name]
        layer,out,log=train_fold(part,args,with_state)
        raw=features(out)[0]
        layer['cutoff']=select_cutoff(raw.tolist(),part[1],cfg['cutoffs'])
        log['ranking']=[]
        layer['priority']=fit_ranker(out,*part[:2],rates,args['rank'],log['ranking'])
        layer['role']=bool(j)
        log['parameters']=len(layer['head']['delta'])+len(layer['head']['scales'])+1+3+sum(map(len,layer['context']))+len(layer['priority'])
        logs[name]=log
        if j:net['contrast_layer']=layer
        else:net.update(layer)
    return net,logs

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'records')
    p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--output',type=Path,default=Path('trained.json'))
    p.add_argument('--without-state',action='store_true')
    args=p.parse_args()
    model,summary=train(args.data,read(args.config),not args.without_state)
    write(args.output,model)
    write(args.output.with_suffix('.grid.json'),summary)
    print('Trainable coefficients',sum(v['parameters'] for v in summary.values()))
