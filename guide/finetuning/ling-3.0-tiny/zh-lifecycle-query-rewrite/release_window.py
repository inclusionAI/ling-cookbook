"""Look up a named release line. Only return dates justified by a visible GitHub tag."""

import argparse
import json
from pathlib import Path
import re

from evaluate import read_json, read_jsonl
from release_lookup import PREVIEW, timestamp, versions


DIRECTORY = Path(__file__).resolve().parent / 'field'
CUTOFF = '2026-12-14T00:00:00Z'
FINAL = re.compile(r'(?:^|[-_@/])[vr]?(\d+(?:\.\d+)+)$', re.I)
MULTIPLE = re.compile(r'分别|对比|各自|比较|哪个|还是|或者|不要|而非|不查|排除|不是|并非')
PREVIOUS = re.compile(r'当前|现在|正在用|使用中|版本是|装的是|本地是')
ASK = re.compile(r'计划|何时|什么时候|几号|哪天|啥时候|多久|预计|何日')


def requested_version(question):
    named = versions(question)
    if len(named) > 1 and PREVIOUS.search(question):
        ask = ASK.search(question)
        if ask and versions(question[:ask.start()]) and len(versions(question[ask.start():])) == 1:
            named = versions(question[ask.start():])
    if len(named) != 1 or MULTIPLE.search(question):
        return None
    if re.search(r'测试版|预览版|候选版|\b(?:rc|beta|alpha)\d*', question, re.I) and '正式' not in question:
        return None
    if PREVIOUS.search(question) and len(versions(question)) == 1 and re.search('下个|下一|新版本|新一版', question):
        return None
    return named[0]


def lookup_line(corpus, case, dialogue, rewrite='', *, as_of=CUTOFF):
    if not timestamp(case['asked']) <= timestamp(as_of) <= timestamp(CUTOFF):
        raise ValueError('Cutoff is outside this snapshot')
    requested = requested_version(dialogue['follow_up'])
    context = ' '.join(turn['content'] for turn in dialogue['history'])
    shared = set(versions(rewrite)) & set(versions(context))
    hint = next(iter(shared)) if len(shared) == 1 else None
    line = requested or hint
    result = {'project': case['project'], 'as_of': as_of, 'line': line, 'confirmed': False}
    if not line:
        return dict(result, reason='confirm_version')
    prefix = line + '.'
    records = []
    for doc in corpus:
        if doc['project'] != case['project'] or doc['published'] > as_of:
            continue
        match = FINAL.search(doc['tag'])
        if not match or doc['prerelease'] or PREVIEW.search(doc['tag']):
            continue
        number = match[1]
        if number == line or (len(line.split('.')) < 3 and number.startswith(prefix)
                              and set(number[len(prefix):].split('.')) == {'0'}):
            records.append(doc)
    if not requested:
        return dict(result, reason='confirm_version', suggested_tags=[doc['tag'] for doc in records])
    if len(records) != 1:
        return dict(result, reason='ambiguous_tags' if records else 'not_in_snapshot')
    return dict(result, confirmed=True, reason='published_tag_only', record=records[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--id', help='An example in field/inputs.jsonl')
    group.add_argument('--dialogue', type=Path, help='JSON with project, asked (UTC), history, follow_up')
    parser.add_argument('--corpus', type=Path, default=DIRECTORY / 'corpus.jsonl')
    parser.add_argument('--as-of', default=CUTOFF, help='UTC timestamp or asked')
    parser.add_argument('--query', default='', help='Optional query for suggestions only')
    args = parser.parse_args()
    if args.id:
        inputs = {row['id']: row for row in read_jsonl(DIRECTORY / 'inputs.jsonl')}
        cases = {row['id']: row for row in read_jsonl(DIRECTORY / 'cases.jsonl')}
        if args.id not in inputs or args.id not in cases:
            parser.error('Unknown example')
        case, dialogue = cases[args.id], inputs[args.id]
    else:
        case = dialogue = read_json(args.dialogue)
    as_of = case['asked'] if args.as_of == 'asked' else args.as_of
    result = lookup_line(read_jsonl(args.corpus), case, dialogue, args.query, as_of=as_of)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
