"""Evaluate paired differences without treating batch timings as per-query latency."""
import argparse
import json
from collections import Counter
from pathlib import Path
import random
from budget import read, CFG, label
from collect import extract


def compare(rows, pred, other, method='lora'):
    rng = random.Random(CFG['seed'])
    n = len(rows)
    diffs = []
    for row, p in zip(rows,pred,strict=True):
        a, b = p[method],p[other] if isinstance(other,str) else other
        diffs.append((int(row['ok'][a])-int(row['ok'][b]),row['tokens'][a]-row['tokens'][b]))
    def stats(sample):
        acc,tok = [sum(x)/n for x in zip(*sample)]
        return acc,tok,acc-CFG['price_per_100']*tok/100
    draws = list(zip(*(stats(rng.choices(diffs,k=n)) for _ in range(2000))))
    out = {}
    for name, point, samples in zip(('accuracy','tokens','utility'),stats(diffs),draws):
        values = sorted(samples)
        out[name] = dict(delta=point,low=values[49],high=values[1949])
    return out


def main(root):
    arms = [read(root/f'arm{a}.jsonl') for a in range(3)]
    test = read(root/'test.jsonl')
    pred = read(root/'predictions.jsonl')
    assert [r['id'] for r in test]==[p['id'] for p in pred]
    assert [label(g) for g in zip(*arms,strict=True) if g[0]['split']=='test']==test
    report = {}
    for a,rows in enumerate(arms):
        by_split = {}
        for split in ('train','val','test'):
            sub = [r for r in rows if r['split']==split]
            counts = Counter()
            for r in sub:
                if r['correct']:
                    counts['correct']+=1
                elif extract(r['text'],a) is not None:
                    counts['wrong_number']+=1
                elif r['capped']:
                    counts['length_no_answer']+=1
                else:
                    counts['format']+=1
            by_split[split] = dict(counts)
        report[str(a)] = by_split
    report['paired_lora_minus'] = {str(b):compare(test,pred,b) for b in ['base',0,1,2]}
    report['paired_raw'] = compare(test,pred,'base_raw','lora_raw')
    if (root/'value_predictions.jsonl').exists():
        v = read(root/'value_predictions.jsonl')
        assert [r['id'] for r in test]==[p['id'] for p in v]
        from budget import batch_routes,length_route
        from json import loads
        policy = loads((root/'metrics.json').read_text())['length_thresholds']
        base = batch_routes([p['base_scores'] for p in pred])
        for p,other,a,l in zip(pred,v,base,length_route(test,policy),strict=True):
            p.update(value=other['value'],quota_value=other['quota_value'],assign_base=a,length=l)
        report['paired_value_minus'] = {str(b):compare(test,pred,b,'value') for b in ['base','length',1,2]}
        report['paired_quota'] = compare(test,pred,'assign_base','quota_value')
    (root/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('run'))
    main(p.parse_args().out)
