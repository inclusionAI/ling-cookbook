"""Train or apply a two-view output layer on Ling. No version age, lexicon or metadata features."""
import argparse
import json
import os
from pathlib import Path
import time

from fit_tickets import fold
from focus_data import VERSION, digest, dump, lines
from tune_focus import INDEX

LOCAL = ('这是一条软件工单评论。它是否明确报告了文中版本出现故障或遇到同样问题？'
         '仅提问、建议、介绍环境或已经修好算否。只回答A或B。\n评论：{}\nA 是，B 否。答案：')
JOINT = ('以下是同一工单中的两条评论。区分故障反馈和单纯的建议、询问、环境说明或恢复正常。'
         '确认故障仍存在、我也遇到或+1算故障反馈。请只判断最后单独引用的评论。\n'
         '先：{}\n后：{}\n待判断的原文：{}\n它是否报告了该版本的故障？A 没有，B 有。只答一个字母：')
PENALTIES = (0.003, 0.03, 0.3)


def pair(turns):
    if not isinstance(turns, list) or len(turns) != 2 or not all(isinstance(t, str) for t in turns):
        raise ValueError('Expected two comments')
    sets = [set(VERSION.findall(t)) for t in turns]
    if any(len(s) != 1 for s in sets) or sets[0] == sets[1]:
        raise ValueError('Each comment must name one distinct dotted version')
    return [next(iter(s)) for s in sets]


def encode(model, tok, rows, torch, batch=12):
    jobs = []
    for r in rows:
        pair(r['turns'])
        masked = [VERSION.sub('【版本】', t) for t in r['turns']]
        for target in masked:
            for msg in (LOCAL.format(target), JOINT.format(*masked, target)):
                ids = tok.apply_chat_template([dict(role='user', content=msg)], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=False)
                if not 0 < len(ids) <= 512:
                    raise ValueError('Prompt too long')
                jobs.append((ids, len(jobs)))
    jobs.sort(key=lambda p: len(p[0]))
    if [tok.encode(c, add_special_tokens=False) for c in 'AB'] != [[32], [33]]:
        raise ValueError('Unexpected tokenizer')
    model.eval()
    hidden = torch.empty(len(jobs), model.config.hidden_size, dtype=torch.float64)
    with torch.inference_mode():
        weights = model.get_output_embeddings().weight[[32, 33]].cpu().double()
        for k in range(0, len(jobs), batch):
            block = jobs[k:k+batch]
            ids = [t + [tok.pad_token_id]*(len(block[-1][0])-len(t)) for t, _ in block]
            states = model.model(input_ids=torch.tensor(ids, device='cuda'),
                                 use_cache=False, return_dict=True).last_hidden_state
            hidden[[j for _, j in block]] = states[range(len(block)), [len(t)-1 for t, _ in block]].cpu().double()
            del states
            if k % (batch*8) == 0:
                print('prompts', k+len(block), '/', len(jobs), flush=True)
    h = hidden.reshape(-1, 2, hidden.size(1))
    h[:, 1].neg_()
    return h.flatten(1), h @ (weights[0]-weights[1])


def fit(x, m, y, penalty, torch):
    """Two A/B logit scales and intercept. Optionally learn rank-one updates to both A/B heads."""
    dim = x.shape[1] if penalty else 0
    x = x[:, :dim]
    mx, mm = x.mean(0), m.mean(0)
    a = (x-mx).square().sum(1).mean().sqrt().clamp(min=1e-8) if dim else 1
    b = m.std(0).clamp(min=1e-8)
    features = torch.cat(((x-mx)/a, (m-mm)/b), dim=1)
    coef = torch.zeros(dim+2, dtype=x.dtype, requires_grad=True)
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


def infer(x, m, head, torch):
    delta = torch.tensor(head['delta'], dtype=x.dtype)
    return x[:, :delta.numel()] @ delta + m @ torch.tensor(head['scales'], dtype=x.dtype) + head['bias']


def train(rows, labels, x, m, torch):
    group, targets = [], []
    for r, l in zip(rows, labels, strict=True):
        if r['id'] != l['id'] or len(l['status']) != 2 or not set(l['status']) <= set('fwu'):
            raise ValueError('Training labels do not align')
        group.extend([fold(l['urls'][0].split('github.com/')[1].split('/issues/')[0])]*2)
        targets.extend(s == 'f' for s in l['status'])
    y = torch.tensor(targets, dtype=x.dtype)
    choices = []
    for penalty in (0, *PENALTIES):
        scores = torch.full_like(y, float('nan'))
        for i in range(5):
            hold = torch.tensor([f == i for f in group])
            head = fit(x[~hold], m[~hold], y[~hold], penalty, torch)
            scores[hold] = infer(x[hold], m[hold], head, torch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, y).item()
        correct = int(((scores > 0) == y.bool()).reshape(-1, 2).all(1).sum())
        choices.append((correct, loss, penalty, scores))
    best = min(choices[1:], key=lambda c: (-c[0], c[1]))
    artifact = dict(calibration=fit(x, m, y, 0, torch), tuned=fit(x, m, y, best[2], torch),
                    development=[dict(exact=c, bce=v, penalty=p) for c, v, p, _ in choices])
    return artifact, choices[0][3], best[3]


def main(args):
    from train_qlora import setup_gpu, load_base
    if digest(args.model/'model.safetensors.index.json') != INDEX:
        raise ValueError('Unexpected model index')
    rows = lines(args.inputs)
    if not rows or any(set(r) != {'id', 'turns'} for r in rows):
        raise ValueError('Supply id and turns only')
    start = time.monotonic()
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    model, tok = load_base(args.model)
    x, m = encode(model, tok, rows, torch)
    args.output.mkdir(exist_ok=True, parents=True)
    meta = dict(code=digest(Path(__file__)), inputs=digest(args.inputs), index=INDEX)
    if args.labels:
        artifact, cal, tuned = train(rows, lines(args.labels), x, m, torch)
        path = args.output/'dialogue-head.json'
        dump(path, [artifact])
        meta.update(labels=digest(args.labels), development=artifact['development'])
        mode = 'train'
    else:
        path = args.weights
        head, = lines(path)
        cal = infer(x, m, head['calibration'], torch)
        tuned = infer(x, m, head['tuned'], torch)
        mode = 'external'
    pred = torch.stack([m[:, 0], m[:, 1], m.mean(1), cal, tuned], dim=1).reshape(len(rows), 2, 5)
    if not torch.isfinite(pred).all():
        raise ValueError('Nonfinite predictions')
    target = args.output/(mode+'.jsonl')
    names = ['direct', 'inverse', 'native', 'calibrated', 'tuned']
    dump(target, [dict(id=r['id'], **dict(zip(names, zip(*v)))) for r, v in zip(rows, pred.tolist())])
    meta.update(head=digest(path), scores=digest(target), seconds=round(time.monotonic()-start, 2),
                peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
    dump(args.output/(mode+'-run.json'), [meta])
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'inputs', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--labels', type=Path, help='Fit on training labels')
    g.add_argument('--weights', type=Path, help='Predict with saved parameters')
    main(p.parse_args())
