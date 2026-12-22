"""Fit a low-rank output update to all three observed rewards using ridge regression."""
import argparse
from pathlib import Path
import json
import torch
from router import load,features,logits,save_adapter
from budget import read,write,metrics,CFG,batch_routes


def rewards(rows):
    acc = torch.tensor([r['ok'] for r in rows],dtype=torch.float64)
    cost = torch.tensor([r['tokens'] for r in rows],dtype=torch.float64)
    value = acc-cost*(CFG['price_per_100']/100)
    return value-value.mean(1,keepdim=True)


def solve(h, rows, n):
    # Center features and scale the Gram matrix so regularization is comparable.
    h = h.double()
    center = h[:n].mean(0)
    x = h-center
    normalizer = x[:n].square().sum(1).mean().sqrt()
    x /= normalizer
    y = rewards(rows)
    bias = y[:n].mean(0)
    gram = x[:n] @ x[:n].T
    eye = torch.eye(n,dtype=h.dtype)
    trials = []
    for penalty in (0.1,0.3,1.,3.,10.,30.,100.):
        coef = x[:n].T @ torch.linalg.solve(gram+penalty*eye,y[:n]-bias)
        val = x[n:]@coef+bias
        mse = (val-y[n:]).square().mean().item()
        trials.append((mse,penalty,coef))
        print('validation',penalty,mse,metrics(rows[n:],val.argmax(1).tolist()))
    mse,penalty,coef = min(trials,key=lambda t:t[0])
    w = (coef/normalizer).T.contiguous()
    return w.float(),(bias-w@center).float(),penalty


def fit(root,model,ids,h,rows,n):
    # The three unrestricted output rows can be represented exactly by a rank-3
    # update. All rows outside the three allowed answers receive zero updates.
    w,b,penalty = solve(h,rows,n)
    head = model.get_base_model().lm_head
    a = head.lora_A['default'].weight
    u = head.lora_B['default'].weight
    a.zero_()
    u.zero_()
    a[:3].copy_(w.cuda()-head.base_layer.weight[ids].float())
    u[ids,:3] = torch.eye(3,device='cuda')/head.scaling['default']
    check = logits(model,h.cuda(),ids).cpu()
    torch.testing.assert_close(check,h.float()@w.T,atol=1e-3,rtol=1e-3)
    out = root/'value_adapter'
    save_adapter(model,out)
    (out/'routing.json').write_text(json.dumps(dict(offset=b.tolist(),ridge=penalty),indent=2)+'\n')


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['train','predict','route'])
    p.add_argument('--model',default=CFG['router'])
    p.add_argument('--out',type=Path,default=Path('run'))
    p.add_argument('--question')
    args = p.parse_args()
    root = args.out
    torch.manual_seed(CFG['seed'])
    adapter = root/'value_adapter'
    tok,model,ids = load(args.model,None if args.action=='train' else adapter)
    if args.action=='train':
        train = read(root/'train.jsonl')
        rows = train+read(root/'val.jsonl')
        h,_ = features(tok,model,[r['question'] for r in rows])
        fit(root,model,ids,h.cpu(),rows,len(train))
        return
    if args.action=='route' and not args.question:
        p.error('supply --question')
    rows = read(root/'test.jsonl') if args.action=='predict' else [dict(id='demo',question=args.question)]
    h,lens = features(tok,model,[r['question'] for r in rows])
    offset = json.loads((adapter/'routing.json').read_text())['offset']
    scores = (logits(model,h,ids).cpu()+torch.tensor(offset)).tolist()
    routes = [max(range(3),key=v.__getitem__) for v in scores]
    if args.action=='route':
        print(json.dumps(dict(arm=routes[0],strategy=CFG['budgets'][routes[0]])))
        return
    batch = batch_routes(scores)
    write(root/'value_predictions.jsonl',[dict(id=r['id'],router_tokens=lens[i],scores=scores[i],
                 value=routes[i],quota_value=batch[i]) for i,r in enumerate(rows)])
    print('value',metrics(rows,routes))
    print('quota_value',metrics(rows,batch))


if __name__=='__main__':
    main()
