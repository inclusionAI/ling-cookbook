"""Utilities shared by development and evaluation. Only scores are used to schedule requests."""
from hashlib import sha256
import json, math, struct
from pathlib import Path
from focus_data import lines, dump, digest
from dialogue_check import repo,check
from fit_dialogue import INDEX

HERE=Path(__file__).resolve().parent
WIDTH=1536


def raw_digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read_states(folder,inputs,plus=False):
    meta,=lines(folder/'run.json')
    count=2*len(inputs)
    fields=1 if plus else 2
    file=folder/'states.bin'
    data=file.read_bytes()
    offset=count*2*WIDTH*4
    code=HERE/('perspective.py' if plus else 'cache_ling.py')
    check(meta['index']==INDEX and meta['dim']==2*WIDTH and 2*meta['issues']==count,'Wrong model or batch')
    check(meta['states']==sha256(data).hexdigest() and len(data)==offset+count*fields*8,'Cache digest or size')
    check(meta['encoder' if plus else 'exporter']==digest(code),'Unexpected extraction program')
    if not plus:
        check(meta['encoder']==digest(HERE/'fit_dialogue.py'),'Unexpected two-view encoder')
    blob=b''.join((json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n').encode() for x in inputs)
    if folder.name in ('test','testplus'):
        # The GPU exporter hashes the original JSONL bytes (after CRLF normalization).
        # Re-encoding compact user JSON with json.dumps would change those bytes.
        source=folder.parent.parent/'test-inputs.jsonl'
        check(source.is_file() and digest(source)==meta['inputs'],'Input hash mismatch')
        check(lines(source)==inputs,'Input row or order mismatch')
    else:
        # Historical development states were exported from canonicalized training subsets.
        check(digest_bytes(blob)==meta['inputs'],'Input hash mismatch')
    return data,offset,fields


def digest_bytes(blob):
    return sha256(blob).hexdigest()


def states_for_inference(data,rows):
    check(rows and all(set(x)=={'id','turns'} for x in rows),'Inference takes only id and turns')
    a=read_states(data/'cache/test',rows)
    b=read_states(data/'cache/testplus',rows,True)
    for j in range(2*len(rows)):
        x=[];m=[]
        for raw,start,width in (a,b):
            x.extend(struct.unpack_from('<3072f',raw,j*8*WIDTH))
            m.extend(struct.unpack_from('<'+str(width)+'d',raw,start+8*width*j))
        yield x,m


def linear(x,m,head):
    check(len(head['scales'])<=len(m) and len(head['delta'])<=len(x),'Unexpected dimensions')
    return (math.fsum(a*b for a,b in zip(head['delta'],x))+
            math.fsum(a*b for a,b in zip(head['scales'],m))+head['bias'])


def sigmoid(z):
    return 1/(1+math.exp(-max(-60.,min(60.,z))))


def discount(scores,alpha):
    # If the highest priority query on this thread succeeds, another lookup has less marginal value.
    prob=list(map(sigmoid,scores))
    high=0 if prob[0]>=prob[1] else 1
    prob[1-high]*=1-alpha*prob[high]
    return prob


def ties(rows):
    return [sha256((x['id']+'|'+str(i)).encode()).digest() for x in rows for i in range(2)]


def ordering(scores,keys):
    check(len(scores)==len(keys) and all(math.isfinite(z) for z in scores),'Invalid priorities')
    return sorted(range(len(scores)),key=lambda j:(-scores[j],keys[j]))


def useful(labels):
    return [bool(rank and bit=='1') for row in labels for rank,bit in zip(row['ranks'],row['gold'],strict=True)]


def can_recover(row):
    return '1' in row['gold'] and all(k>0 or b=='0' for b,k in zip(row['gold'],row['ranks'],strict=True))


def coverage(order,benefit,weights):
    # Area under the count-versus-budget curve. Resample a whole issue including both queries.
    n=2*sum(weights)
    rem=n
    found=set()
    count=0
    for k in order:
        j=k//2
        w=weights[j]
        if benefit[k] and j not in found:
            found.add(j)
            count+=rem*w-w*(w-1)//2
        rem-=w
    return count/n


def bits(z,cutoff=0):
    return ''.join(str(int(v>cutoff)) for v in z)
