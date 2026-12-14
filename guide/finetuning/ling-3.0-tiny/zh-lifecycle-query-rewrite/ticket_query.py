"""Version search assistant for two comparable releases. No tracker access."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import sys

from fit_tickets import DATA, context, load, score
from focus_check import query
from focus_data import digest, lines, versions
from focus_rules import dot, features, newer
from ticket_check import decide, lexical, read_panel, train_set


def suggest(repo, text, choices):
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo, re.ASCII) or '..' in repo:
        raise ValueError('Expected owner/repository')
    pair = versions(text)
    if not set(choices.values()) <= set(pair):
        raise ValueError('Unobserved prediction')
    chosen = choices['ticket']
    disagree = choices['cues'] != chosen
    return dict(versions=pair, candidate=chosen, rule=choices['cues'], prior_only=choices['newer'],
                without_update=choices['v1_dual'], combined=choices['with_tune'],
                check='模型与规则不同，请先核对原文。' if disagree else '仅为检索候选，请确认两个版本对应同一组件。',
                **query(repo, chosen))


def live(args):
    versions(args.text)
    path = DATA/'ticket-head.json'
    if digest(path) != json.loads((DATA/'cross-run.json').read_bytes())['head']:
        raise ValueError('Invalid head')
    head, = lines(path)
    with redirect_stdout(sys.stderr):
        model, tok, torch = load(args.model, args.adapter)
        x, w = context(model, tok, [dict(text=args.text)], torch)
        age = torch.tensor([1-2*newer(args.text)], dtype=x.dtype)
        values = score(x, w, age, head, torch)[0].tolist()
    pred = dict(zip(('raw', 'prior', 'semantic', 'tuned'), values, strict=True))
    weights, = lines(DATA/'fusion.json')
    choices = decide(args.text, pred, dot(features(args.text), lexical(train_set())), weights)
    return dict(mode='live', **suggest(args.repo, args.text, choices))


def saved(case):
    for row in read_panel(False):
        if row['id'] == case:
            result = suggest(row['repo'], row['text'], row['choices'])
            return dict(mode='external replay', text=row['text'], **result, annotation=row['target'],
                        evidence=row['urls'])
    raise ValueError('Unknown external ID')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--id')
    group.add_argument('--text', help='Two versions of one component, one reported faulty and one working')
    p.add_argument('--repo')
    p.add_argument('--model', type=Path)
    p.add_argument('--adapter', type=Path)
    args = p.parse_args()
    if not args.id and not all((args.repo, args.model, args.adapter)):
        p.error('Live mode requires --repo, --model and --adapter')
    print(json.dumps(saved(args.id) if args.id else live(args), ensure_ascii=False, indent=2))
