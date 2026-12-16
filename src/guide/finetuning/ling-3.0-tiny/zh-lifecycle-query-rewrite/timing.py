"""Attribute ordinary and strict budget area to earlier necessary vs later extra requests."""
import argparse
from triage import HERE, read, write, check
from evaluate_triage import majority, report, PRIMARY


def positions(snapshot, key):
    order = snapshot['orders'][key]
    place = [0]*len(order)
    for i, j in enumerate(order, 1):
        place[j] = i
    return list(zip(place[::2], place[1::2]))


def compare(snapshot, baseline, cap, name=PRIMARY):
    refs = snapshot['issues']
    cap = min(cap, 2*len(refs))
    right = wrong = both = singles = doubles = recoverable = 0
    first = moved_up = moved_back = 0
    cases = []
    for r, prior, new in zip(refs, positions(snapshot,baseline), positions(snapshot,name), strict=True):
        gold = majority(r['votes'])
        required = [i for i in (0,1) if gold[i]=='1']
        available = [i for i in required if r['ranks'][i]]
        if not available:
            continue
        old_hit, new_hit = (min(pos[i] for i in available) for pos in (prior,new))
        change = min(cap+1,old_hit)-min(cap+1,new_hit)
        moved_up += int(change>0)
        moved_back += int(change<0)
        first += change
        cases.append(dict(id=r['id'], gold=gold, rank=r['ranks'], old=prior, new=new,
                          first_change=change, old_first=old_hit, new_first=new_hit))
        if len(required)==2:
            doubles += change
            if len(available)==2:
                both += min(cap+1,max(prior))-min(cap+1,max(new))
        else:
            singles += change
            recoverable += 1
            k = required[0]
            def credit(a,b):
                return max(0,min(cap+1,b[1-k])-a[k])
            # Average the two orders for replacing the correct and incorrect query times.
            old, current = credit(prior, prior), credit(new, new)
            right += (credit(new,prior)-old+current-credit(prior,new))/2
            wrong += (credit(prior,new)-old+current-credit(new,prior))/2
    _, series = report(snapshot)
    def difference(field):
        return sum(series[name][field][:cap+1])-sum(series[baseline][field][:cap+1])
    check(difference('covered')==singles+doubles==first,'First-hit area mismatch')
    check(difference('strict')==right+wrong+both,'Strict area mismatch')
    return dict(budget=cap, baseline=baseline, covered=first/cap, strict=(right+wrong+both)/cap,
                net_positions=first, advanced=moved_up, delayed=moved_back, single_possible=recoverable,
                single=singles/cap, double=doubles/cap, necessary=right/cap, unnecessary=wrong/cap,
                both_strict=both/cap, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',default=HERE/'snapshot.json')
    p.add_argument('--baseline',default='early+R')
    p.add_argument('--save')
    args = p.parse_args()
    sample = read(args.snapshot)
    output = {}
    for cap in [100,2*len(sample['issues'])]:
        result = compare(sample,args.baseline,cap)
        output[str(cap)] = result
        print('Budget',cap,'net earlier positions',result['net_positions'],'covered',round(result['covered'],3),
              'strict',round(result['strict'],3),'required timing',round(result['necessary'],3),
              'extra timing',round(result['unnecessary'],3),'two failures',round(result['both_strict'],3))
    if args.save:
        write(args.save,output)


if __name__=='__main__':
    main()
