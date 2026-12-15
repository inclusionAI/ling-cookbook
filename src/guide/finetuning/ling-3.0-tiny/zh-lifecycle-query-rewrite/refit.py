"""CPU training and label-free inference from pinned Ling feature caches. Python 3.10+."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import time

from cache_ling import read_cache
from dialogue_check import D, validate, check
from dialogue_rules import controls, fit as fit_svm
from fit_dialogue import train, infer
from fit_tickets import fold
from focus_data import digest, dump, lines

F = D.parent/'fresh'
GOAL = 0.90


def development():
    rows = lines(D/'train-inputs.jsonl') + lines(D/'inputs.jsonl')
    labels = lines(D/'train-labels.jsonl') + lines(D/'labels.jsonl')
    for x,y in zip(rows,labels,strict=True):
        validate(x,y,False)
    check(len({x['id'] for x in rows}) == len(rows) == 451, 'Invalid development pool')
    return rows, labels


def export(output):
    """Only text inputs go to the accelerator."""
    output.mkdir(exist_ok=True,parents=True)
    dump(output/'dev-inputs.jsonl',development()[0])
    dump(output/'test-inputs.jsonl',lines(F/'inputs.jsonl'))


def threshold(margins, labels):
    # Find the least permissive cutoff at or below zero reaching the recall target.
    paired = [(float(m), s=='f') for m,s in zip(margins,''.join(y['status'] for y in labels),strict=True)]
    positives = sorted((v for v,y in paired if y),reverse=True)
    check(positives and all(math.isfinite(v) for v,_ in paired), 'Invalid training margins')
    boundary = positives[math.ceil(len(positives)*GOAL)-1]
    cutoff = min(0.0, math.nextafter(boundary,-math.inf))
    return dict(cutoff=cutoff,positive=len(positives),caught=sum(v>cutoff for v in positives),
                extra=sum(not y and v>cutoff for v,y in paired))


def blend_cv(rows, labels):
    idx = [fold(validate(r,l,False)) for r,l in zip(rows,labels,strict=True)]
    scores = [None]*len(rows)
    for i in range(5):
        w = fit_svm([r for r,j in zip(rows,idx) if j!=i],[l for l,j in zip(labels,idx) if j!=i])
        for k,(r,j) in enumerate(zip(rows,idx)):
            if j==i:
                scores[k]=controls(r['turns'],w)['hybrid']
    return [s for pair in scores for s in pair]


def features(folder, name, inputs, batch, torch):
    # Input file is required even if a cache is present. Verify row order and hash.
    path = inputs/(name+'-inputs.jsonl')
    check(lines(path)==batch, 'Wrong feature input')
    return read_cache(folder/name,path,torch)


def fit_cpu(cache, inputs, output, torch):
    rows, labels = development()
    x,m = features(cache,'dev',inputs,rows,torch)
    artifact, _, out_of_fold = train(rows, labels, x, m, torch)
    artifact['review'] = dict(target=GOAL,tuned=threshold(out_of_fold.tolist(),labels),
                              hybrid=threshold(blend_cv(rows,labels),labels))
    artifact['training'] = dict(inputs=digest(inputs/'dev-inputs.jsonl'),
                                labels=[digest(D/k) for k in ('train-labels.jsonl','labels.jsonl')],
                                states=lines(cache/'dev/run.json')[0]['states'])
    dump(output/'head.json',[artifact])
    print('Five folds:',[(v['penalty'],v['exact']) for v in artifact['development']])
    print('Chosen:',artifact['tuned']['penalty'],'training policy:',artifact['review'])


def predict_cpu(cache, inputs, output, weights, torch):
    head, = lines(weights)
    old, = lines(D/'dialogue-head.json')
    rows = lines(F/'inputs.jsonl')
    check(all(set(r)=={'id','turns'} for r in rows), 'Labels in inference')
    x,m = features(cache,'test',inputs,rows,torch)
    values = dict(direct=m[:,0],inverse=m[:,1],native=m.mean(dim=1),
                  calibrated=infer(x,m,head['calibration'],torch),
                  previous=infer(x,m,old['tuned'],torch),tuned=infer(x,m,head['tuned'],torch))
    check(all(torch.isfinite(v).all() for v in values.values()), 'Nonfinite predictions')
    results=[dict(id=r['id'],**{k:v[2*i:2*i+2].tolist() for k,v in values.items()})
             for i,r in enumerate(rows)]
    dump(output/'scores.jsonl',results)
    print('Predicted',len(rows),'unlabelled issues')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('export','fit','predict'))
    p.add_argument('--inputs',type=Path,default=Path('work'))
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--output',type=Path,default=Path('work'))
    p.add_argument('--weights',type=Path)
    args=p.parse_args()
    if args.mode=='export':
        export(args.inputs)
        return
    import torch
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    if args.mode=='fit':
        fit_cpu(args.cache,args.inputs,args.output,torch)
    else:
        predict_cpu(args.cache,args.inputs,args.output,args.weights or args.output/'head.json',torch)
    print('CPU torch',torch.__version__,'seconds excluding import',round(time.monotonic()-t,2))


if __name__=='__main__':
    main()
