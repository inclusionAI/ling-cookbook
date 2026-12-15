"""Optional live audit of one public pair. Only GitHub's public issue comment API is contacted."""
import argparse
from hashlib import sha256
import json
import re
from urllib.request import Request, urlopen

from dialogue_check import D, check, lines, repo


def clean(body):
    body = re.sub(r'`{3}.*?`{3}', ' ', body, flags=re.S)
    body = ' '.join(line.strip() for line in body.splitlines()
                    if not line.strip().startswith(('>', '![', '<img', 'http', '---')))
    return ' '.join(re.sub(r'\S*@[a-zA-Z0-9_.-]+|https?://\S+|<[^>]*>|!\[.*?\]\([^)]*\)|`',
                           ' ', body).replace('**', '').split())


def route(label):
    url = label['urls'][0]
    project = repo(url)
    issue = int(url.split('#')[0].split('/')[-1])
    return f'repos/{project}/issues/{issue}/comments?per_page=100'


def audit(row, label, comments):
    result = []
    for idx, url, created, text in zip(label['offset'], label['urls'], label['created'], row['turns'], strict=True):
        comment = comments[idx]
        body = comment['body']
        check(comment['html_url'].lower() == url.lower() and comment['created_at'] == created, 'Source shifted')
        check(clean(body) == text, 'Public excerpt changed')
        result.append(dict(sha256=sha256(body.encode()).hexdigest(), updated=comment['updated_at']))
    check(result[0]['updated'] <= label['created'][1], 'Later edit in earlier message')
    return dict(id=row['id'], receipts=result)


def replay():
    rows = lines(D/'inputs.jsonl')
    labels = lines(D/'labels.jsonl')
    receipts = lines(D/'receipts.jsonl')
    for r,l,c in zip(rows,labels,receipts,strict=True):
        check(r['id']==l['id']==c['id'] and len(c['receipts'])==2, 'Receipts not aligned')
        check(all(re.fullmatch('[a-f0-9]{64}', t['sha256']) for t in c['receipts']), 'Invalid digest')
        check(c['receipts'][0]['updated']<=l['created'][1], 'Comment timestamp changed')
    return len(rows)*2


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id', required=True)
    case = p.parse_args().id
    if case.startswith('n'):
        row,label = [next(r for r in lines(D.parent/'fresh'/(name+'.jsonl')) if r['id']==case)
                     for name in ('inputs','labels')]
        saved = dict(id=case,receipts=label['receipts'])
    else:
        row, label, saved = [next(r for r in lines(D/(name+'.jsonl')) if r['id']==case)
                             for name in ('inputs', 'labels', 'receipts')]
    request = Request('https://api.github.com/'+route(label), headers={'User-Agent':'Ling-recipe-source-check'})
    with urlopen(request,timeout=30) as response:
        updated = audit(row,label,json.load(response))
    check(updated == saved, 'Issue text or timestamp has changed since the snapshot')
    print('Both public comment bodies match their SHA-256 and cleaned excerpts:',case)
