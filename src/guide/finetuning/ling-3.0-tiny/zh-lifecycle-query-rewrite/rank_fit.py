"""Second experiment. Train only on the original 653 issues, select by raw out-of-fold ranking."""
from pathlib import Path
from argparse import ArgumentParser
from pair_policy import lines,dump,check,WIDTH,repo
from train_pair import matrices,fold,assess,infer,fit_view,views

# count, contrast with the other comment, regularization, pairwise weight
GRID=[(2,0.,.03,0.),(4,.3,.03,0.),(4,.5,.1,0.),(2,.3,.1,0.),
      (2,.3,.1,.65),(4,.3,.1,.65),(4,.5,.1,.65),(4,.3,.03,.65),(2,0.,.03,.65)]


def rank_fit(x,m,y,cfg,torch):
    count,residual,l2,mix=cfg
    if mix==0:
        return fit_view(x,m,y,('',count,1,residual,l2),torch)
    a=x[:,:count*WIDTH]
    b=m[:,:min(3,count)]
    energy=(a-a.mean(0)).reshape(len(x),count,WIDTH).square().sum(2).mean(0).sqrt().clamp(min=1e-8)
    factor=(1/energy).repeat_interleave(WIDTH)
    a=(a-residual*a.reshape(-1,2,a.shape[1]).flip(1).reshape_as(a))*factor
    center=a.mean(0)
    bound=(a-center).square().sum(1).mean().sqrt().clamp(min=1e-8)
    base=b.mean(0)
    scale=b.std(0).clamp(min=1e-8)
    dim=a.size(1)
    z=torch.cat([(a-center)/bound,(b-base)/scale],1)
    positive=y.bool()
    coef=torch.zeros(z.size(1),dtype=x.dtype,requires_grad=True)
    bias=torch.zeros((),dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS([coef,bias],max_iter=115,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        score=z@coef+bias
        differences=score[~positive][None,:]-score[positive][:,None]
        order_loss=torch.nn.functional.softplus(differences).mean()
        report_loss=torch.nn.functional.binary_cross_entropy_with_logits(score,y)
        loss=((1-mix)*report_loss+mix*order_loss)*len(y)+l2*coef[:dim].square().sum()+.5*coef[dim:].square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    proj=coef.detach()[:dim]/bound
    w=coef.detach()[dim:]/scale
    return dict(delta=(proj*factor).tolist(),scales=w.tolist(),bias=float(bias.detach()-center@proj-base@w),
                residual=residual,n=len(y),penalty=l2)


def run(data,outfile):
    import torch
    torch.set_num_threads(1)
    rows=lines(data/'dev-inputs.jsonl')
    labels=lines(data/'development.jsonl')
    check(len(rows)==len(labels)==653 and all(x['id']==y['id'] for x,y in zip(rows,labels)),'Wrong development split')
    x,m=matrices(data,rows)
    y=torch.tensor([int(b) for l in labels for b in l['gold']],dtype=x.dtype)
    folds=torch.tensor([fold(repo(l['urls'][0])) for l in labels]).repeat_interleave(2)
    cv=[]
    for cfg in GRID:
        count,correction,l2,mix=cfg
        margins=torch.empty_like(y)
        for k in range(5):
            hold=folds==k
            head=rank_fit(x[~hold],m[~hold],y[~hold],cfg,torch)
            features=x[hold,:count*WIDTH]
            features=features-correction*features.reshape(-1,2,features.shape[1]).flip(1).reshape_as(features)
            margins[hold]=infer(features,m[hold,:min(3,count)],head,torch)
        check(torch.isfinite(margins).all(),'Training failed')
        result=assess(labels,margins.reshape(-1,2).tolist())
        cv.append(dict(config=cfg,**result))
        print(cfg,result['raw'],result['score'],result['alpha'],flush=True)
    best=max(cv,key=lambda r:(r['raw'],r['score'],r['all']))
    head=rank_fit(x,m,y,best['config'],torch)
    dump(outfile,[dict(head=head,selection=best,grid=cv)])
    print('Chosen by raw coverage',best,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('experiment'))
    p.add_argument('--output',type=Path,default=Path('ranker.json'))
    args=p.parse_args()
    run(args.data,args.output)
