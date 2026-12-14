"""Evaluate the same two diagnostic questions on raw Ling without either adapter."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import time

from fit_tickets import INDEX, context
from focus_data import digest, dump, lines


def main(args):
    from train_qlora import load_base, setup_gpu
    if sha256((args.model/'model.safetensors.index.json').read_bytes()).hexdigest() != INDEX:
        raise ValueError('Unexpected model index')
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    model, tok = load_base(args.model)
    rows = [row for path in args.inputs for row in lines(path)]
    if any(set(r) != {'text', 'id'} for r in rows) or len(set(r['id'] for r in rows)) != len(rows):
        raise ValueError('Expected independent ID and text rows')
    start = time.monotonic()
    x, w = context(model, tok, rows, torch)
    target = args.output/'untuned.jsonl'
    target.parent.mkdir(exist_ok=True, parents=True)
    dump(target, [dict(id=r['id'], margin=value) for r, value in zip(rows, (x @ w).tolist(), strict=True)])
    dump(args.output/'untuned-run.json', [dict(index=INDEX, scores=digest(target), code=digest(Path(__file__)),
                                               prompts=digest(Path(__file__).with_name('fit_tickets.py')),
                                               seconds=round(time.monotonic()-start, 2),
                                               inputs=[digest(path) for path in args.inputs])])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs=2, type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
