"""CPU-only check of the collected transcripts, routes and reported results."""
import argparse
import hashlib
import json
from pathlib import Path
import audit
from budget import evaluate, label, read
from collect import CFG


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('run'))
    root = parser.parse_args().out
    manifest = root.parent/'labels.sha256'
    if manifest.exists() and root.name=='run':
        for entry in manifest.read_text().splitlines():
            h, name = entry.split()
            if hashlib.sha256((root.parent/name).read_bytes()).hexdigest()!=h:
                raise ValueError('File digest mismatch: '+name)
    rows = []
    for split in ('train','val','test'):
        part = read(root/f'{split}.jsonl')
        assert len(part)==CFG[split] and all(r['split']==split for r in part)
        rows.extend(part)
    attempts = [read(root/f'arm{a}.jsonl') for a in range(3)]
    questions = read(root/'questions.jsonl')
    assert len(set(r['id'] for r in rows))==len(rows)==len(set(r['question'] for r in rows))
    for row,question,group in zip(rows,questions,zip(*attempts,strict=True),strict=True):
        assert all(all(g[k]==v for k,v in question.items()) for g in group)
        assert label(group)==row, row['id']
    settings = json.loads((root/'adapter'/'routing.json').read_text())
    for row in read(root/'predictions.jsonl'):
        for name in ('base','lora'):
            scores = row[name+'_scores']
            assert row[name+'_raw']==scores.index(max(scores))
            assert row[name]==max(range(3),key=lambda i:scores[i]+settings[name][i])
    report = evaluate(root)
    audit.main(root)
    print('Verified',len(rows),'questions and',len(rows)*3,'attempts.')
    for method in ('base','lora','value','long'):
        if method in report['scores']:
            s=report['scores'][method]
            print(method,s['hits'],'/',s['n'],round(s['decode'],2))


if __name__=='__main__':
    main()
