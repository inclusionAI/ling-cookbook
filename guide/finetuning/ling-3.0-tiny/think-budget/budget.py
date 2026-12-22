"""Audit transcripts, choose the cheapest observed correct attempt and replay routes."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean
from collect import CFG, extract


def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines()]


def write(path, rows):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    tmp.replace(path)


def label(group):
    r = group[0]
    ok, tokens, prefill = [], [], []
    for a, item in enumerate(group):
        if any(item[k] != r[k] for k in ('id','split','question','gold')) or item['arm'] != a:
            raise ValueError(f"Unmatched observation {r['id']}, arm {a}")
        n = item['tokens']
        if not 0 < n <= CFG['budgets'][a][0]:
            raise ValueError('Invalid generated token count')
        hit = extract(item['text'],a) == Decimal(r['gold'])
        if hit != item['correct']:
            raise ValueError('Answer parser disagrees with recorded result')
        tokens.append(n)
        prefill.append(item['prompt_tokens'])
        ok.append(hit)
    valid = [a for a, hit in enumerate(ok) if hit]
    best = min(valid,key=lambda a:(tokens[a],a)) if valid else None
    return dict(id=r['id'], split=r['split'], question=r['question'], ok=ok,
                tokens=tokens, prefill=prefill, label=best)


def prepare(root):
    arms = [read(root/f'arm{a}.jsonl') for a in range(3)]
    rows = [label(group) for group in zip(*arms,strict=True)]
    if len(set(r['id'] for r in rows)) != len(rows) or len(set(r['question'] for r in rows)) != len(rows):
        raise ValueError('Duplicate IDs or questions')
    if Counter(r['split'] for r in rows) != {s:CFG[s] for s in ('train','val','test')}:
        raise ValueError('Incomplete splits')
    for split in ('train','val','test'):
        sub = [r for r in rows if r['split']==split]
        write(root/f'{split}.jsonl',sub)
        if split != 'test':
            print(split,Counter(r['label'] for r in sub))
            for a in range(3):
                print(a,metrics(sub,[a]*len(sub)))
    return rows


def metrics(rows, choices):
    pairs = list(zip(rows, choices, strict=True))
    if any(a not in (0,1,2) for _,a in pairs):
        raise ValueError('Unknown arm')
    hits = sum(r['ok'][a] for r,a in pairs)
    out = mean(r['tokens'][a] for r,a in pairs)
    matched = [a==r['label'] for r,a in pairs if r['label'] is not None]
    return dict(n=len(rows),hits=hits,accuracy=hits/len(rows),decode=out,
                prefill=mean(r['prefill'][a] for r,a in pairs),
                shares=[choices.count(a)/len(rows) for a in range(3)],
                route_accuracy=mean(matched) if matched else None,
                utility=hits/len(rows)-CFG['price_per_100']*out/100)


def length_route(rows, policy):
    lo, hi = policy
    return [int(len(r['question'].split())>lo)+int(len(r['question'].split())>hi) for r in rows]


def batch_routes(scores):
    # Exact counts for A, B and C via sorting relative advantages. Try every
    # A/C split in the A-minus-C order. Within a side choose gains over B.
    import heapq
    n = len(scores)
    low, high = round(.2*n),n-round(.7*n)
    ix = sorted(range(n),key=lambda i:scores[i][0]-scores[i][2],reverse=True)
    def gains(order,k,arm):
        heap,acc,vals = [],0.,[]
        for i in order:
            gain = scores[i][arm]-scores[i][1]
            heapq.heappush(heap,gain)
            acc += gain
            if len(heap)>k:
                acc -= heapq.heappop(heap)
            vals.append(acc)
        return [0.]+vals
    left = gains(ix,low,0)
    right = gains(ix[::-1],high,2)
    s = max(range(low,n-high+1),key=lambda j:left[j]+right[n-j])
    chosen = [1]*n
    for group,k,arm in ((ix[:s],low,0),(ix[s:],high,2)):
        for i in sorted(group,key=lambda i:scores[i][arm]-scores[i][1],reverse=True)[:k]:
            chosen[i]=arm
    return chosen


def quota(difficulty):
    # Rank an offline queue. Resolve exact ties by the seeded dataset order.
    n = len(difficulty)
    out = [1]*n
    for rank,i in enumerate(sorted(range(n),key=difficulty.__getitem__)):
        out[i] = int(rank>=round(.20*n)) + int(rank>=round(.70*n))
    return out


def expected_arm(scores):
    from math import exp
    weights = [exp(x-max(scores)) for x in scores]
    return (weights[1]+2*weights[2])/sum(weights)


def evaluate(root):
    val = read(root/'val.jsonl')
    policies = [(lo,hi) for lo in range(0,161,10) for hi in range(lo,161,10)]
    policy = max(policies,key=lambda p:metrics(val,length_route(val,p))['utility'])
    rows = read(root/'test.jsonl')
    preds = read(root/'predictions.jsonl')
    if [r['id'] for r in rows] != [r['id'] for r in preds]:
        raise ValueError('Test IDs do not match predictions')
    choices = {name:[a]*len(rows) for a,name in enumerate(('direct','compact','long'))}
    choices['length'] = length_route(rows,policy)
    for method in ('base_raw','lora_raw','base','lora'):
        choices[method] = [r[method] for r in preds]
    choices['quota_length'] = quota([len(r['question'].split()) for r in rows])
    for method in ('base','lora'):
        choices['quota_'+method] = quota([expected_arm(r[method+'_scores']) for r in preds])
        choices['assign_'+method] = batch_routes([r[method+'_scores'] for r in preds])
    choices['oracle'] = [r['label'] if r['label'] is not None else r['tokens'].index(min(r['tokens'])) for r in rows]
    value_file = root/'value_predictions.jsonl'
    if value_file.exists():
        v = read(value_file)
        if [r['id'] for r in rows] != [r['id'] for r in v]:
            raise ValueError('Value prediction IDs do not match')
        if [r['quota_value'] for r in v]!=batch_routes([r['scores'] for r in v]):
            raise ValueError('Quota assignment mismatch')
        if [r['value'] for r in v]!=[r['scores'].index(max(r['scores'])) for r in v]:
            raise ValueError('Value selection mismatch')
        for method in ('value','quota_value'):
            choices[method] = [r[method] for r in v]
    scores = {name:metrics(rows,route) for name,route in choices.items()}
    for name in ('base_raw','lora_raw','base','lora','quota_base','quota_lora','assign_base','assign_lora'):
        scores[name]['router_input'] = mean(r['router_tokens'] for r in preds)
        scores[name]['router_decisions'] = 1
    for name in ('value','quota_value'):
        if name in scores:
            scores[name].update(router_input=mean(r['router_tokens'] for r in v),router_decisions=1)
    result = dict(length_thresholds=policy, scores=scores)
    (root/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','evaluate'])
    parser.add_argument('--out', type=Path,default=Path('run'))
    args = parser.parse_args()
    (prepare if args.action=='prepare' else evaluate)(args.out)
