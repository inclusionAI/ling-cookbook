"""Adapt step-120 Ling on the real issue panel, separating repositories for cross-validation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from focus_data import ROOT, digest, dump, lines, mask, versions
from focus_rules import newer
from tune_focus import INDEX, V1, PROMPT

OTHER = ('阅读两版对比反馈。【A】和【B】是版本代号。\n{}\n'
         '哪一版可以使用，或已经解决了上面的问题？只写正常版本的代号，A或B。')
DATA = ROOT.parent/'tickets'


def fold(repo):
    return int(sha256(repo.lower().encode()).hexdigest(), 16) % 5


def context(model, tok, items, torch, batch=12):
    jobs = []
    for i, r in enumerate(items):
        for j, question in enumerate((PROMPT, OTHER)):
            for reverse in (False, True):
                message = question.format(mask(r['text'], reverse))
                ids = tok.apply_chat_template([dict(role='user', content=message)], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=False)
                if not 0 < len(ids) <= 512:
                    raise ValueError('Invalid input length')
                jobs.append((ids, i, 2*j+int(reverse)))
    jobs.sort(key=lambda x: len(x[0]))
    h = torch.empty((len(items), 4, model.config.hidden_size), dtype=torch.float64)
    if [tok.encode(x, add_special_tokens=False) for x in 'AB'] != [[32], [33]]:
        raise ValueError('Incompatible tokenizer')
    model.eval()
    with torch.inference_mode():
        w = model.get_output_embeddings().weight[[32, 33]].cpu().double()
        for k in range(0, len(jobs), batch):
            group = jobs[k:k+batch]
            width = len(group[-1][0])
            ids = [t+[tok.pad_token_id]*(width-len(t)) for t, _, _ in group]
            result = model.model(input_ids=torch.tensor(ids, device='cuda'),
                                 use_cache=False, return_dict=True).last_hidden_state
            final = result[range(len(group)), [len(t)-1 for t, _, _ in group]].cpu().double()
            for value, (_, i, j) in zip(final, group, strict=True):
                h[i, j] = value
            del result
            if k % (batch*8) == 0:
                print('prompts', k+len(group), '/', len(jobs), flush=True)
    if not torch.isfinite(h).all():
        raise ValueError('Invalid features')
    # Orient both prompts toward the first version being faulty. Preserve the two views.
    x = torch.cat(((h[:, 0]-h[:, 1])/2, (h[:, 3]-h[:, 2])/2), dim=1)
    return x, (w[0]-w[1]).repeat(2)/2


def load(model_path, adapter):
    from train_qlora import setup_gpu, load_base
    from peft import PeftModel
    if (sha256((model_path/'model.safetensors.index.json').read_bytes()).hexdigest() != INDEX
            or sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest() != V1):
        raise ValueError('Unexpected model or adapter')
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    model, tok = load_base(model_path)
    wrapped = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return wrapped.get_base_model(), tok, torch


def learn(x, w, age, y, torch):
    # Two rank-one A/B residuals plus a learned scalar for version order.
    scale = x.square().sum(1).mean().sqrt().item()
    d = torch.zeros_like(w, requires_grad=True)
    b = torch.zeros((), dtype=w.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([d, b], max_iter=130, line_search_fn='strong_wolfe')
    track = []

    def closure():
        optimizer.zero_grad()
        pred = x @ (w+d/scale) + b*age
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, y, reduction='sum')
        track.append(round(float(loss.detach()), 7))
        objective = loss + 0.025*d.square().sum() + 0.5*b.square()
        objective.backward()
        return objective

    optimizer.step(closure)
    return dict(delta=(d.detach()/scale).tolist(), bias=b.item(), loss=[track[0], track[-1]], n=len(y))


def score(x, w, age, head, torch):
    adapted = w + torch.tensor(head['delta'], dtype=w.dtype)
    return torch.stack([x @ w, x @ w + age*head['bias'], x @ adapted, x @ adapted + age*head['bias']], dim=1)


def main(args):
    rows = lines(args.inputs)
    if not rows or any(set(r) != {'id', 'text'} for r in rows):
        raise ValueError('Pass text and id only')
    args.output.mkdir(exist_ok=True, parents=True)
    model, tok, torch = load(args.model, args.adapter)
    start = time.monotonic()
    x, w = context(model, tok, rows, torch)
    age = torch.tensor([1-2*newer(r['text']) for r in rows], dtype=x.dtype)
    meta = dict(code=digest(Path(__file__)), inputs=digest(args.inputs), index=INDEX, adapter=V1,
                peak_mib=round(torch.cuda.max_memory_reserved()/2**20), seconds=round(time.monotonic()-start, 2))
    if args.labels:
        labels = lines(args.labels)
        if any(r['id'] != y['id'] for r, y in zip(rows, labels, strict=True)):
            raise ValueError('Unaligned training data')
        split = [fold(y['urls'][0].split('github.com/')[1].split('/issues/')[0]) for y in labels]
        y = torch.tensor([float(versions(r['text'])[0] == l['target']) for r, l in zip(rows, labels)], dtype=x.dtype)
        pred = torch.full((len(rows), 4), float('nan'), dtype=x.dtype)
        meta.update(labels=digest(args.labels), folds=[])
        for i in range(5):
            hold = torch.tensor([f == i for f in split])
            head = learn(x[~hold], w, age[~hold], y[~hold], torch)
            pred[hold] = score(x[hold], w, age[hold], head, torch)
            meta['folds'].append({k:v for k, v in head.items() if k != 'delta'})
        path = args.output/'ticket-head.json'
        dump(path, [learn(x, w, age, y, torch)])
        name = 'cross'
    else:
        path = args.weights
        head, = lines(path)
        pred = score(x, w, age, head, torch)
        name = 'external'
    if not torch.isfinite(pred).all():
        raise ValueError('Incomplete predictions')
    target = args.output/(name+'.jsonl')
    dump(target, [dict(id=r['id'], raw=a, prior=b, semantic=c, tuned=d)
                  for r, (a, b, c, d) in zip(rows, pred.tolist(), strict=True)])
    meta.update(head=digest(path), scores=digest(target))
    dump(args.output/(name+'-run.json'), [meta])
    print(meta, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('inputs', 'model', 'adapter', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--labels', type=Path, help='Training only, five-fold cross-validation by repository')
    group.add_argument('--weights', type=Path, help='Prediction only')
    main(parser.parse_args())
