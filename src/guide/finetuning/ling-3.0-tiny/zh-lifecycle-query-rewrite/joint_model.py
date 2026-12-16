"""Four-outcome set prediction. Standard library inference from frozen Ling representations."""
from triage import check, project, sigmoid, math

def logadd(a,b):
    return max(a,b)+math.log1p(math.exp(-abs(a-b)))

def marginal(e):
    """Log odds of a failure for each version, over all four possible reference sets."""
    a,b,c,d=e
    return [logadd(a,c)-logadd(b,d), logadd(b,c)-logadd(a,d)]

def dual(e):
    s=max(e)
    v=[math.exp(x-s) for x in e]
    return v[2]/sum(v)

def describe(layer,views,state):
    scores=project(views,layer["head"])
    if layer["context"]:
        check(state is not None,"Run joint_state.py on these inputs first")
        h,v=state
        values=[*h,*(m-sum(v)/4 for m in v)]
        shift=[math.fsum(a*b for a,b in zip(w,values,strict=True)) for w in layer['context']]
    else:
        shift=[0.0]*3
    a,b,c=[u+t for u,t in zip(layer['offset'],shift,strict=True)]
    return [scores[0]+a,scores[1]+b,scores[0]+scores[1]+c,0.]

def route(e,weights):
    logits=marginal(e)
    both=dual(e)
    result=[]
    for i,z in enumerate(logits):
        p,q=sigmoid(z),sigmoid(logits[1-i])
        features=(z,1.,p,q,p*q,both,both*p,both*q)
        result.append(math.fsum(a*b for a,b in zip(features,weights,strict=True)))
    return result
