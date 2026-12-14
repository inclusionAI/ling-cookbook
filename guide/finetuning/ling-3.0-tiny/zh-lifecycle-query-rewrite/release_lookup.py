"""Look up a GitHub publication in a bounded index, without inferring a fix or a future date."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re

from evaluate import read_json, read_jsonl


SNAPSHOT = '2026-12-13T00:00:00Z'
DATA = Path(__file__).resolve().parent / 'release-lookup'
VERSION = re.compile(r'(?<![a-z0-9.])(?:[vr]?(\d+(?:\.\d+)+)|v(\d+))(?![\d.])', re.I)
PREVIEW = re.compile(r'(?:^|[.\d_-])(?:alpha|beta|pre|preview|snapshot|dev|rc|[ab]\d)\w*', re.I)


def versions(text):
    return list(dict.fromkeys(dotted or major for dotted, major in VERSION.findall(text)))


def timestamp(value):
    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ')


def lookup(corpus, case, dialogue, rewrite='', *, as_of=SNAPSHOT, calendar=False):
    """Use only visible version evidence, project metadata and the supplied cutoff."""
    project, asked = case['project'], case['asked']
    if not timestamp(asked) <= timestamp(as_of) <= timestamp(SNAPSHOT):
        raise ValueError('Cutoff must be between the question and the frozen index date (UTC)')
    question = dialogue['follow_up']
    named = [] if calendar else versions(question)
    history = versions(' '.join(item['content'] for item in dialogue['history']))
    hints = [] if calendar else [value for value in versions(rewrite) if value in history]
    scope = named or hints
    mode = 'question' if named else 'context' if hints else 'calendar'
    result = {'project': project, 'as_of': as_of, 'mode': mode, 'confirmed': False, 'record': None}
    if len(scope) > 1:
        return dict(result, reason='ambiguous_versions')
    eligible = []
    for doc in corpus:
        if doc['project'] != project or doc['published'] > as_of:
            continue
        if doc['prerelease'] or PREVIEW.search(doc['tag']):
            continue
        if scope:
            tag_versions = versions(doc['tag'])
            if len(tag_versions) != 1:
                continue
            version = tag_versions[0]
            if version != scope[0] and not version.startswith(scope[0] + '.'):
                continue
        elif doc['published'] <= asked:
            continue
        eligible.append(doc)
    if not eligible:
        return dict(result, reason='no_visible_record')
    record = min(eligible, key=lambda doc: (doc['published'], doc['doc_id']))
    exact = (len(named) == 1 and len(named[0].split('.')) >= 3 and
             versions(record['tag']) == named and len(eligible) == 1)
    if PREVIEW.search(question) and '正式' not in question:
        exact = False
    reason = 'published_tag_only' if exact else 'candidate_only_verify_version'
    return dict(result, confirmed=exact, record=record, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--id', help='Saved case ID, e.g. t06')
    source.add_argument('--dialogue', type=Path, help='JSON with project, asked (UTC), history and follow_up')
    parser.add_argument('--query', default='', help='Optional rewrite; unsupported versions are ignored')
    parser.add_argument('--as-of', default=SNAPSHOT, help='UTC e.g. 2025-06-17T23:59:59Z, or asked')
    parser.add_argument('--corpus', type=Path, default=DATA / 'corpus.jsonl')
    args = parser.parse_args()
    if args.id:
        cases = {row['id']: row for row in read_jsonl(DATA / 'cases.jsonl')}
        if args.id not in cases:
            parser.error('Unknown issue ID')
        case = cases[args.id]
        dialogue = next(row for row in read_jsonl(DATA / 'inputs.jsonl') if row['id'] == args.id)
    else:
        case = dialogue = read_json(args.dialogue)
    as_of = case['asked'] if args.as_of == 'asked' else args.as_of
    result = lookup(read_jsonl(args.corpus), case, dialogue, args.query, as_of=as_of)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
