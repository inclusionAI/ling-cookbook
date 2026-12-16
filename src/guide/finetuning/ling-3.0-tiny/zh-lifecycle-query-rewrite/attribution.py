"""Diagnostic after the primary evaluation. Compare attribution before adding historical rates."""
from evaluate_triage import majority
from triage import read,HERE,write
from math import comb
def summarize(data):
    gold=[majority(r["votes"]) for r in data['issues']]
    single=[j for j,g in enumerate(gold) if g in ('01','10')]
    which=[2*i+(gold[i]=='01') for i in single]
    out={}
    def correct(name):
        positions={v:i for i,v in enumerate(data['orders'][name+'_raw'])}
        return [positions[i]<positions[i^1] for i in which]
    current=correct('new')
    for arm in ('new','early','native_set','report','native3','native_role','joint','head1053','first','reduced','rules_svm','expanded','expanded_cal','calibrated'):
        other=correct(arm)
        w=sum(a and not b for a,b in zip(current,other))
        l=sum(b and not a for a,b in zip(current,other))
        p=min(1.0,sum(comb(w+l,k) for k in range(min(w,l)+1))*2/(2**(w+l)))
        flags=data['choices'][arm]
        out[arm]=dict(single_total=len(which),correct_first=sum(other),new_only=w,control_only=l,
                      paired_sign_p=p,exact=sum(flags[2*i:2*i+2]==g for i,g in enumerate(gold)))
    return out
if __name__=='__main__':
    import sys
    result=summarize(read(HERE/'snapshot.json'))
    for k,v in result.items():
        print(k,v['correct_first'],'/',v['single_total'],v['new_only'],v['control_only'],round(v['paired_sign_p'],4),v['exact'])
    if len(sys.argv)>1:
        write(sys.argv[1],result)
