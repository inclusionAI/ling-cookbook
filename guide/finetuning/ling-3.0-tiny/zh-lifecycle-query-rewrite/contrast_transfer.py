"""Recheck the historical forced choice and apply it unchanged to two-comment issues."""
import argparse
import os
from pathlib import Path
import time

from fit_dialogue import PENALTIES, fit, infer
from fit_tickets import context, INDEX, fold
from focus_data import digest, dump, lines, versions


def learn(x, m, y, p, torch):
    # Preserve exchange symmetry: train the swapped observation with the complementary target.
    return fit(torch.cat([x, -x]), torch.cat([m, -m]), torch.cat([y, 1-y]), p, torch)


def main(args):
    from train_qlora import setup_gpu, load_base
    if digest(args.model/'model.safetensors.index.json') != INDEX:
        raise ValueError('Wrong checkpoint')
    rows = lines(args.inputs)
    if any(set(r) != {'id', 'text'} for r in rows):
        raise ValueError('Expected id, text only')
    start = time.monotonic()
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    model, tok = load_base(args.model)
    x, w = context(model, tok, rows, torch)
    m = (x*w).reshape(len(rows), 2, -1).sum(2)*2
    args.output.mkdir(exist_ok=True, parents=True)
    meta = dict(index=INDEX, inputs=digest(args.inputs), code=digest(Path(__file__)))
    if args.labels:
        gold = lines(args.labels)
        if any(r['id'] != l['id'] for r, l in zip(rows, gold, strict=True)):
            raise ValueError('Mismatched training labels')
        group = [fold(l['urls'][0].split('github.com/')[1].split('/issues/')[0]) for l in gold]
        y = torch.tensor([float(versions(r['text'])[0] == l['target']) for r, l in zip(rows, gold)], dtype=x.dtype)
        trials = []
        for p in PENALTIES:
            pred = torch.full_like(y, float('nan'))
            for i in range(5):
                hold = torch.tensor([j == i for j in group])
                h = learn(x[~hold], m[~hold], y[~hold], p, torch)
                pred[hold] = infer(x[hold], m[hold], h, torch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, y).item()
            trials.append((int(((pred > 0) == y.bool()).sum()), loss, p, pred))
        best = min(trials, key=lambda t: (-t[0], t[1]))
        path = args.output/'contrast-head.json'
        dump(path, [learn(x, m, y, best[2], torch)])
        meta.update(labels=digest(args.labels), development=[v[:3] for v in trials])
        scores, name = best[3], 'contrast-train'
    else:
        path = args.weights
        scores = infer(x, m, lines(path)[0], torch)
        name = 'contrast'
    if not torch.isfinite(scores).all():
        raise ValueError('Nonfinite prediction')
    dest = args.output/(name+'.jsonl')
    dump(dest, [dict(id=r['id'], native=a, tuned=b) for r, a, b in zip(rows, (x @ w).tolist(), scores.tolist())])
    meta.update(head=digest(path), scores=digest(dest), seconds=round(time.monotonic()-start, 2))
    dump(args.output/(name+'-run.json'), [meta])
    print(meta, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'output', 'model'):
        p.add_argument('--'+name, required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--labels', type=Path)
    g.add_argument('--weights', type=Path)
    main(p.parse_args())
