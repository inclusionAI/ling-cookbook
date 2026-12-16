"""Supervised attribution of the failure to the queried candidate when a message mentions two versions."""
from triage import check, lines, load_views, role_pair, digest, prefix
from train_triage import repository, fit_projection, paired_fit, select_cutoff
from role import read_roles


def examples(data, cfg, practice_cache=None, adapt_cache=None, role_cache=None, practice_roles=None):
    import torch
    pairs = []
    labels = []
    rows = []
    for name, cache, path, lab in [('practice',practice_cache,practice_roles,'development'),
                                   ('adapt',adapt_cache,role_cache,'adapt-gold')]:
        group = lines(data/(name+'-inputs.jsonl'))
        stored = {r['id']:r for r in lines(data/(lab+'.jsonl'))}
        roles = read_roles(group,path or data/(name+'-role.bin'))
        for row, pair in zip(group,load_views(group,cache or data/(name+'.bin'),cfg['views']),strict=True):
            code = row['id']
            if code in roles:
                rows.append(row)
                pairs.extend(role_pair(pair,roles[code]))
                labels.append(stored[code])
        if name=='practice':
            split = len(rows)
    check(0<split<len(rows) and len(rows)==len({r['id'] for r in rows}), 'Merged inputs mismatch')
    check({repository(r) for r in labels[:split]}.isdisjoint({repository(r) for r in labels[split:]}),
          'Repeated adaptation repository')
    x = torch.tensor([v[0] for v in pairs],dtype=torch.float64)
    m = torch.tensor([v[1] for v in pairs],dtype=x.dtype)
    return x,m,rows,labels,split


def learn(data, cfg, rates, omit=None, without_role=False):
    import torch
    x,m,rows,labels,split = data
    cfg = dict(cfg)
    if without_role:
        x,m = x[:,:-3072].contiguous(),m[:,:-2].contiguous()
        cfg['view_scale'] = cfg['view_scale'][:-1]
    if omit is not None:
        keep = [i for i,r in enumerate(labels) if int(digest(('omit/'+repository(r)).encode()),16)%5 != omit]
        split = sum(i<split for i in keep)
        rows,labels = [rows[i] for i in keep],[labels[i] for i in keep]
        slots = [2*i+j for i in keep for j in (0,1)]
        x,m = x[slots],m[slots]
    groups = torch.tensor([int(digest(repository(r).encode()),16)%cfg['folds'] for r in labels])
    marked = torch.arange(len(rows))>=split
    weight = 1.+(cfg['real_weight']-1.)*marked.double()
    y = x.new_tensor([int(b) for r in labels for b in r['gold']])
    oof = torch.empty_like(y)

    def fit(which):
        idx = which.repeat_interleave(2)
        return fit_projection(x[idx],m[idx],y[idx],cfg,marked[which],weight[which])

    for fold in range(cfg['folds']):
        held = groups==fold
        head = fit(~held)
        mask = held.repeat_interleave(2)
        oof[mask] = x[mask]@x.new_tensor(head['delta']) + m[mask]@m.new_tensor(head['scales']) + head['bias']
    # Only raw, real adaptation cases contribute retrieval supervision to this branch.
    scores = oof.reshape(-1,2)[split:]
    real = labels[split:]
    prob = x.new_tensor([[rates[prefix(t)] for t in row['turns']] for row in rows[split:]])
    needed = y.reshape(-1,2)[split:].bool()
    hit = needed & (torch.tensor([r['ranks'] for r in real])>0)
    valid = hit.any(1) & (hit==needed).all(1)
    trace = []
    output = paired_fit(scores,prob,hit,valid,cfg,trace)
    cutoff = select_cutoff(scores.tolist(),real,cfg['cutoffs'])
    head = fit(groups>=0)
    layer = dict(role=not without_role,head=head,priority=output,cutoff=cutoff)
    audit = dict(folds=groups.tolist(),logits=scores.tolist(),logged=len(real),objective=trace,
                 augmented=split,parameters=len(output)+1+len(head['delta'])+len(head['scales']))
    return layer,audit


def fit_attribution(data,cfg,rates,practice_cache,omit,adapt_cache,role_cache,practice_roles):
    train = examples(data,cfg,practice_cache,adapt_cache,role_cache,practice_roles)
    return learn(train,cfg,rates,omit)
