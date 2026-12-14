"""Return a cited lifecycle record only when the top hit and visible evidence agree."""

import argparse
import json
from pathlib import Path
import re

from context_rank import ContextRanker
from confirmation import prompted
from evaluate import read_json, read_jsonl
from evidence_search import constraints
from verify_pairs import MANIFEST_SHA256, check_hash


PAIRED = Path(__file__).resolve().parent / 'paired'


def user_text(dialogue):
    return ' '.join([turn['content'] for turn in dialogue['history'] if turn['role'] == 'user']
                    + [dialogue['follow_up']])


def last_version(engine, dialogue):
    event, _ = constraints(dialogue['follow_up'])
    cue = {'release': '首次正式发布', 'eol': '停止维护'}.get(event, dialogue['follow_up'])
    for match in reversed(list(engine.pattern.finditer(user_text(dialogue)))):
        name = engine.names[match[1].casefold()]
        if (name, match[2]) in engine.known:
            return f'{name} {match[2]} {cue}'
    return dialogue['follow_up']


class Lifecycle:
    def __init__(self):
        check_hash(PAIRED / 'manifest.json', MANIFEST_SHA256)
        manifest = read_json(PAIRED / 'manifest.json')
        check_hash(PAIRED / 'corpus.jsonl', manifest['files']['corpus.jsonl'])
        self.sources = {item['project']: item for item in manifest['projects'].values()}
        corpus = read_jsonl(PAIRED / 'corpus.jsonl')
        self.docs = {doc['doc_id']: doc for doc in corpus}
        self.engine = ContextRanker(corpus)
        self.index = {(doc['project'], doc['version'], doc['event']): doc for doc in corpus}
        if len(self.index) != len(self.docs):
            raise ValueError('Ambiguous document key')

    def options(self, text):
        names = {name for name, version in self.engine.known if name.casefold() in text.casefold()}
        numbers = set(re.findall(r'(?<![\d.])\d+(?:\.\d+)*(?![\d.])', text))
        choices = sorted(f'{name} {version}' for name, version in self.engine.known
                         if name in names and version in numbers)
        return choices, len(numbers) > 1 or len(names) > 1

    def resolve(self, dialogue, query, confirm=None, event=None):
        choices, multiple = self.options(user_text(dialogue))
        context = ' '.join([turn['content'] for turn in dialogue['history']] + [dialogue['follow_up']])
        combined, _ = self.options(context)
        unverified = sorted(set(combined) - set(choices))
        if confirm is not None:
            if confirm not in combined or event not in ('release', 'eol'):
                raise ValueError('Confirm a listed project/version and specify --event release or eol')
            project, version = confirm.rsplit(' ', 1)
            source = self.sources[project]
            return {'reason': 'user_confirmed', 'record': self.index[project, version, event],
                    'source': source['snapshot'], 'policy': source['policy']}
        result = self.answer(dialogue, query)
        if multiple or 'record' not in result:
            reason = 'confirm_version_and_event' if multiple or unverified else result['reason']
            return {'reason': reason, 'choices': choices, 'unverified_context_choices': unverified}
        return {key: value for key, value in result.items() if key != 'ranked'}

    def answer(self, dialogue, query):
        ranked = self.engine.rank(query)
        entities = self.engine.mentions(query)
        visible = self.engine.mentions(user_text(dialogue))
        event = constraints(dialogue['follow_up'])[0] or constraints(query)[0]
        if not ranked:
            return {'ranked': ranked, 'reason': 'no_hit'}
        if len(entities) != 1 or not entities <= visible:
            return {'ranked': ranked, 'reason': 'confirm_project_and_version'}
        top = self.docs[ranked[0]]
        if not event or (top['project'], top['version']) not in entities or top['event'] != event:
            return {'ranked': ranked, 'reason': 'confirm_event_or_version'}
        source = self.sources[top['project']]
        return {'ranked': ranked, 'record': top, 'source': source['snapshot'], 'policy': source['policy'],
                'reason': 'matched_record'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--id', help='Use a saved dialogue, e.g. case-001 or j1-1')
    source.add_argument('--dialogue', type=Path, help='JSON with history and follow_up')
    parser.add_argument('--method', choices=['base', 'v1', 'history', 'all', 'last', 'rule'], default='v1')
    parser.add_argument('--policy', choices=['strict', 'agree'], default='strict',
                        help='Opt in to accepting independent matches on multi-version histories')
    parser.add_argument('--query', help='A custom rewrite, required for a new dialogue in base/v1 mode')
    parser.add_argument('--confirm', help='User-confirmed project and version, exactly as listed')
    parser.add_argument('--event', choices=['release', 'eol'])
    args = parser.parse_args()
    if bool(args.confirm) != bool(args.event):
        parser.error('--confirm and --event must be supplied together')
    search = Lifecycle()
    if args.id:
        folder = PAIRED.parent / 'reviewer-cases' if args.id.startswith('j') else PAIRED
        rows = {row['id']: row for row in read_jsonl(folder / 'inputs.jsonl')}
        if args.id not in rows:
            parser.error('Unknown saved dialogue')
        dialogue = rows[args.id]
    else:
        dialogue = read_json(args.dialogue)
    if args.confirm or args.method == 'rule':
        query = ''
    elif args.query is not None:
        query = args.query
    elif args.method == 'history':
        query = user_text(dialogue)
    elif args.method == 'all':
        query = ' '.join([item['content'] for item in dialogue['history']] + [dialogue['follow_up']])
    elif args.method == 'last':
        query = last_version(search.engine, dialogue)
    elif args.id:
        data = read_jsonl(folder / f'{args.method}.jsonl')
        query = next(row['rewrite'] for row in data if row['id'] == args.id)
    else:
        parser.error('Supply --query, --method history or --method last')
    try:
        if not args.confirm and (args.policy == 'agree' or args.method == 'rule'):
            answer = prompted(search, dialogue, query, rule_only=args.method == 'rule')
        else:
            answer = search.resolve(dialogue, query, args.confirm, args.event)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({'query': query, **answer}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
