"""Suggest a version-constrained issue search. Never contacts a tracker."""
import argparse
import json
import os
from pathlib import Path
import re

from focus_check import query, scores
from focus_data import ROOT, digest, lines, versions
from focus_rules import cue_choice, newer


def suggestion(repo, text, raw, tuned):
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo, re.ASCII) or '..' in repo:
        raise ValueError('Expected owner/repository')
    a, b = versions(text)
    margin = scores(tuned)
    version = a if margin > 0 else b
    # These are disagreements, not calibrated confidence or failure probabilities.
    return dict(text=text, candidate=version, alternative=b if margin > 0 else a,
                base=a if scores(raw) > 0 else b, newer=(a, b)[newer(text)],
                cues=(a, b)[cue_choice(text)], margin=round(margin, 4),
                action='确认是同一组件的正常版和故障版，再使用候选检索式。', **query(repo, version))


def infer(model_dir, text):
    from contextlib import redirect_stdout
    import sys
    from hashlib import sha256
    from train_qlora import load_base, setup_gpu
    from tune_focus import INDEX, features
    versions(text)
    if sha256((model_dir/'model.safetensors.index.json').read_bytes()).hexdigest() != INDEX:
        raise ValueError('Unexpected model index')
    path = ROOT/'base-delta.json'
    report = json.loads((ROOT/'fit.json').read_bytes())
    if digest(path) != report['runs']['base']['weights']:
        raise ValueError('Unexpected output adapter')
    head = json.loads(path.read_bytes())
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3/torch.cuda.get_device_properties(0).total_memory, 0)
    with redirect_stdout(sys.stderr):
        model, tokenizer = load_base(model_dir)
        h, w, ids = features(model, tokenizer, [{'text':text}], 2, torch)
    if ids != head['tokens']:
        raise ValueError('Incompatible tokenizer')
    delta = torch.tensor(head['delta'], dtype=w.dtype)
    return (h[0] @ w).tolist(), (h[0] @ (w+delta)).tolist()


def replay(case):
    for row, metadata, saved in zip(lines(ROOT/'inputs.jsonl'), lines(ROOT/'labels.jsonl'),
                                    lines(ROOT/'base-scores.jsonl'), strict=True):
        if row['id'] == case:
            if not metadata['id'] == saved['id'] == case:
                raise ValueError('Unaligned evidence')
            repo = metadata['urls'][0].split('github.com/')[1].split('/issues/')[0]
            result = suggestion(repo, row['text'], saved['raw'], saved['tuned'])
            return dict(**result, expected=metadata['target'], evidence=metadata['urls'], mode='frozen logits')
    raise ValueError('Unknown case')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--id', help='Replay one ID with stored predictions, CPU only')
    group.add_argument('--text', help='Two versions of ONE component, one failing and one working')
    p.add_argument('--repo', help='owner/repo for new input')
    p.add_argument('--model', type=Path, help='Local Ling-3.0-tiny directory for new input')
    args = p.parse_args()
    if args.id:
        result = replay(args.id)
    elif not args.model or not args.repo:
        p.error('For new tickets supply --repo and --model')
    else:
        result = dict(**suggestion(args.repo, args.text, *infer(args.model, args.text)), mode='live Ling')
    print(json.dumps(result, ensure_ascii=False, indent=2))
