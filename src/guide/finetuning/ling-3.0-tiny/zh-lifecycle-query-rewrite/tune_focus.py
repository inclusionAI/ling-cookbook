"""Fit or apply a rank-one LM-head update for two-version issue retrieval on Ling."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic

from focus_data import ROOT, digest, dump, lines, mask, versions

INDEX = '84ef9fe8ef967eeb0545deb1d23c0ce54e86e6b18fa943a7903d7354a79f9cf9'
V1 = '4cf3b8460162bdd54cd824d740ec93303f16fa5414d9d3834fad1dac235681f6'
PROMPT = ('工单中【A】和【B】代表两个版本。找出发生故障、有问题的版本。'
          '不要选恢复正常、已经修好的版本。只回答A或B。\n工单：{}\n发生故障的是哪个版本？')


def encode(tokenizer, text):
    ids = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': PROMPT.format(text)}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if not 0 < len(ids) <= 512:
        raise ValueError('Prompt exceeds the 512-token budget')
    return ids


def features(model, tokenizer, rows, batch, torch):
    jobs = [(encode(tokenizer, mask(r['text'], flip)), i, int(flip))
            for i, r in enumerate(rows) for flip in (False, True)]
    jobs.sort(key=lambda job: len(job[0]))
    hidden = torch.empty((len(rows), 2, model.config.hidden_size), dtype=torch.float64)
    model.eval()
    indices = [tokenizer.encode(t, add_special_tokens=False) for t in ('A', 'B')]
    if any(len(x) != 1 for x in indices):
        raise ValueError('A and B must each be one token')
    ids = [x[0] for x in indices]
    # Only the A and B logits matter. Project the final real token, before right padding.
    with torch.inference_mode():
        ab = model.get_output_embeddings().weight[ids].cpu().double()
        for k in range(0, len(jobs), batch):
            seq = jobs[k:k+batch]
            width = len(seq[-1][0])
            padded = [t + [tokenizer.pad_token_id] * (width-len(t)) for t, _, _ in seq]
            outputs = model.model(input_ids=torch.tensor(padded, device='cuda'),
                                  return_dict=True, use_cache=False).last_hidden_state
            values = outputs[range(len(seq)), [len(t)-1 for t, _, _ in seq]].cpu().double()
            for (_, i, flip), h in zip(seq, values, strict=True):
                hidden[i, flip] = h
            del outputs
            if k % (batch*4) == 0:
                print(k+len(seq), '/', len(jobs), 'tokens', width, flush=True)
    if not torch.isfinite(hidden).all():
        raise ValueError('Nonfinite embeddings')
    return hidden, ab[0] - ab[1], ids


def fit(h, w, rows, torch):
    # W' = W + (e_A - e_B) @ delta.T / 2. All other LM rows and the trunk stay frozen.
    # Average the log-odds after exchanging A/B. The same delta must solve both orders.
    x = (h[:, 0] - h[:, 1]) / 2
    scale = x.square().sum(1).mean().sqrt().item()
    target = torch.tensor([float(versions(r['text'])[0] == r['target']) for r in rows], dtype=x.dtype)
    d = torch.zeros_like(w, requires_grad=True)
    optimizer = torch.optim.LBFGS([d], max_iter=100, line_search_fn='strong_wolfe')
    trace = []

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ (w + d/scale), target, reduction='sum')
        trace.append(round(float(loss.detach()), 8))
        obj = loss + 0.025*d.square().sum()
        obj.backward()
        return obj

    optimizer.step(closure)
    delta = d.detach()/scale
    return delta, dict(first=trace[0], last=trace[-1], evaluations=len(trace),
                       correct=int(((x @ (w + delta) > 0) == target.bool()).sum()), n=len(rows))


def main(args):
    from hashlib import sha256
    from train_qlora import MODEL_REVISION, load_base, setup_gpu
    from peft import PeftModel
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    device = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / device.total_memory, 0)
    if (sha256((args.model / 'model.safetensors.index.json').read_bytes()).hexdigest() != INDEX
            or sha256((args.adapter / 'adapter_model.safetensors').read_bytes()).hexdigest() != V1):
        raise ValueError('Unexpected weights')
    items = lines(args.inputs)
    keys = {'id', 'text', 'target'} if args.fit else {'id', 'text'}
    if (not items or len({r['id'] for r in items}) != len(items) or
            any(set(r) != keys or not isinstance(r['text'], str) for r in items)):
        raise ValueError(f'Expected unique identifiers with fields {sorted(keys)}')
    if args.fit and any(r['target'] not in versions(r['text']) for r in items):
        raise ValueError('Invalid target')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(inputs=digest(args.inputs), code=digest(Path(__file__)), common=digest(Path(__file__).with_name('focus_data.py')),
                  gpu=device.name, adapter=V1, index=INDEX, revision=MODEL_REVISION, batch=args.batch, runs={})
    model, tokenizer = load_base(args.model)
    for name in ('base', 'v1'):
        if name == 'v1':
            wrapped = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
            model = wrapped.get_base_model()
        print(name, 'start', flush=True)
        start = monotonic()
        h, w, ids = features(model, tokenizer, items, args.batch, torch)
        fname = f'{name}-delta.json'
        info = {'tokens': ids}
        if args.fit:
            delta, info['train'] = fit(h, w, items, torch)
            path = args.output / fname
            dump(path, [dict(arm=name, tokens=ids, train=digest(args.inputs), delta=delta.tolist())])
        else:
            path = args.weights / fname
            head, = lines(path)
            if head['arm'] != name or head['tokens'] != ids or len(head['delta']) != len(w):
                raise ValueError('Wrong output adapter')
            delta = torch.tensor(head['delta'], dtype=w.dtype)
            raw, tuned = h @ w, h @ (w + delta)
            scores = args.output / f'{name}-scores.jsonl'
            dump(scores, [dict(id=r['id'], raw=raw[i].tolist(), tuned=tuned[i].tolist()) for i, r in enumerate(items)])
            info['scores'] = digest(scores)
        info.update(seconds=round(monotonic()-start, 2), weights=digest(path),
                    peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
        report['runs'][name] = info
        print(name, info, flush=True)
    dump(args.output / ('fit.json' if args.fit else 'run.json'), [report])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=12)
    main(parser.parse_args())
