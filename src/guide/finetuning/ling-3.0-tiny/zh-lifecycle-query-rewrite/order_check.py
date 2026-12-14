"""Batch-order sensitivity on the 63 previously published cases. No model selection."""
from dialogue_check import D, HERE, check
from focus_data import digest, lines, versions


def compute():
    earlier = lines(HERE/'focus/inputs.jsonl')
    test = lines(HERE/'tickets/inputs.jsonl')
    gold = lines(HERE/'tickets/labels.jsonl')
    x = lines(D/'original-order.jsonl')
    check(earlier+test == x, 'Original input order not preserved')
    meta, = lines(D/'original-run.json')
    for name, path in [('head', D/'contrast-head.json'), ('scores', D/'original.jsonl'),
                       ('code', HERE/'contrast_transfer.py'), ('inputs', D/'original-order.jsonl')]:
        check(meta[name]==digest(path), 'Recheck provenance: '+name)
    published = lines(HERE/'tickets/untuned.jsonl')
    rerun = lines(D/'original.jsonl')
    for row,prev,new in zip(x,published,rerun,strict=True):
        check(row['id'] == prev['id'] == new['id'], 'Order changed')
    count = dict(published=0, native=0, tuned=0)
    wins, losses, flips, drift = [], [], [], []
    alternate = lines(D/'contrast.jsonl')[:len(test)]
    for r,l,a,z,b in zip(test,gold,published[len(earlier):],rerun[len(earlier):],alternate,strict=True):
        check(r['id'] == l['id'] == b['id'], 'Previous issue mismatch')
        if (a['margin']>=0) != (z['native']>=0):
            drift.append(r['id'])
        if (z['native']>=0) != (b['native']>=0):
            flips.append(r['id'])
        for k,v in (('published',a['margin']),('native',z['native']),('tuned',z['tuned'])):
            hit = versions(r['text'])[int(v<0)] == l['target']
            count[k] += hit
            if k=='tuned' and (z['native']>=0) != (v>=0):
                (wins if hit else losses).append(r['id'])
    return dict(n=len(test), exact=count, tuned_only=wins, native_only=losses,
                native_flips_vs_published=drift, native_flips_vs_new_batches=flips,
                max_abs_change=max(abs(a['margin']-z['native']) for a,z in zip(published,rerun)))


if __name__=='__main__':
    print(compute())
