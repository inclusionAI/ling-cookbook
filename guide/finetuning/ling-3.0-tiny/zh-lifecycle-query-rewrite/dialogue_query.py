"""Route two public issue comments to version searches or a clarification. Offline by default."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import sys

from dialogue_check import D, decide, majority, repo, statuses
from dialogue_rules import controls, fit
from fit_dialogue import INDEX, encode, infer, pair
from focus_check import query
from focus_data import digest, lines


def suggest(project, turns, scores):
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', project, re.ASCII) or '..' in project:
        raise ValueError('Expected owner/repository')
    selected = decide(scores)
    proposed = [dict(comment=i, version=v, **query(project,v))
                for i,(v,y) in enumerate(zip(pair(turns), selected),1) if y == '1']
    notes = {'00':'两条中都没有识别出明确故障。请补充复现版本和症状。',
             '10':'第一条报告了故障。请核对版本属于哪个组件。',
             '01':'第二条报告了故障。请核对版本属于哪个组件。',
             '11':'两条都报告了故障。请分别核对对应组件和症状。'}
    return dict(project=project, turns=turns, selected=selected,
                advice=notes[selected], searches=proposed)


def replay(case):
    def find(name):
        return next(r for r in lines(D/(name+'.jsonl')) if r['id'] == case)
    try:
        x, l, p, b = map(find, ('inputs','labels','external','blind'))
    except StopIteration as exc:
        raise ValueError('Unknown public issue ID') from exc
    rules = controls(x['turns'],fit(lines(D/'train-inputs.jsonl'),lines(D/'train-labels.jsonl')))
    return dict(mode='saved scores', id=case,
                **suggest(repo(l['urls'][0]), x['turns'], p['tuned']),
                native=decide(p['native']), calibrated=decide(p['calibrated']),
                controls={k:decide(v) for k,v in rules.items()}, source=l['urls'],
                annotated=statuses(l['status']), blind_majority=majority(b['votes']))


def fresh_replay(case, recall=False):
    from fresh_check import F, evaluate, verify
    verify()
    rows = evaluate(F/'scores.jsonl',F/'head.json')
    row = next((r for r in rows if r['id']==case),None)
    if row is None:
        raise ValueError('Unknown new issue ID')
    method = 'tuned90' if recall else 'tuned'
    bits = row['choices'][method]
    return dict(mode='saved scores',id=case,policy=method,source=row['source'],
                **suggest(row['repo'],row['turns'],[1 if b=='1' else -1 for b in bits]),
                choices=row['choices'],blind_majority=row['gold'])


def live(project, turns, path, policy='original'):
    pair(turns)
    if policy=='original':
        weights = D/'dialogue-head.json'
        if digest(weights) != lines(D/'train-run.json')[0]['head']:
            raise ValueError('Unexpected weights')
    else:
        from fresh_check import F, verify
        verify()
        weights = F/'head.json'
    if digest(path/'model.safetensors.index.json') != INDEX:
        raise ValueError('Unexpected model')
    with redirect_stdout(sys.stderr):
        from train_qlora import setup_gpu, load_base
        torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
        torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
        model, tokenizer = load_base(path)
        x, margins = encode(model, tokenizer, [dict(turns=turns)], torch)
        head, = lines(weights)
        cutoff = head['review']['tuned']['cutoff'] if policy=='recall' else 0.
        scores = (infer(x, margins, head['tuned'], torch)-cutoff).tolist()
    return dict(mode='live', policy=policy, **suggest(project,turns,scores), native=decide(margins.mean(1).tolist()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--id')
    g.add_argument('--turns', nargs=2, metavar=('EARLIER','LATER'))
    p.add_argument('--repo')
    p.add_argument('--model', type=Path)
    p.add_argument('--policy', choices=('original','updated','recall'))
    args = p.parse_args()
    if not args.id and not (args.repo and args.model):
        p.error('For a new thread supply --repo and --model')
    if args.id and args.id.startswith('n'):
        if args.policy=='original':
            p.error('The new issue replay includes original-head decisions in choices.previous')
        result=fresh_replay(args.id,args.policy=='recall')
    elif args.id:
        if args.policy in ('updated','recall'):
            p.error('The updated head trained on the original test. Use a new issue ID.')
        result=replay(args.id)
    else:
        result=live(args.repo,args.turns,args.model,args.policy or 'original')
    print(json.dumps(result, ensure_ascii=False, indent=2))
