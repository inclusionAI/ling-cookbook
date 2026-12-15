"""Prepare a reviewed query list with the two development-selected heads. Never runs searches."""
import argparse
import json
from pathlib import Path
from pair_policy import (lines,dump,states_for_inference,check,discount,ordering,ties,repo,bits)
from predict_pair import project
from fit_dialogue import pair
from focus_check import query
import re


def build(data,weights,rows,projects,budget=None):
    params,=lines(weights)
    check(len({r['id'] for r in rows})==len(rows)>0,'Duplicate or empty inputs')
    check(len(rows)==len(projects),'Provide one repository per row')
    check(all(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',p) and '..' not in p for p in projects),
          'Expected owner/repository')
    raw=states_for_inference(data,rows)
    priority=[];items=[];selected=[]
    for r,p in zip(rows,projects,strict=True):
        h=[next(raw),next(raw)]
        flags=bits(project(h,params['heads'][params['selection']]),params['cutoff'])
        order=discount(project(h,params['heads'][params['ranking']]),params['alpha'])
        todo=[]
        for idx,v in enumerate(pair(r['turns'])):
            action=dict(id=r['id'],position=idx+1,version=v,**query(p,v))
            if flags[idx]=='1':
                todo.append(action)
            items.append(dict(**action,priority=order[idx],selected=flags[idx]=='1'))
        selected.append(dict(id=r['id'],choice=flags,clarify=not todo,requests=todo))
        priority.extend(order)
    if budget is None:
        return selected
    check(0<=budget<=len(items),'Invalid number of requests')
    return [items[i] for i in ordering(priority,ties(rows))[:budget]]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('chosen.json'))
    p.add_argument('--data',type=Path,default=Path('experiment'),help='Folder with test-inputs.jsonl and cache/{test,testplus}')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--repo',help='All cases use owner/project')
    g.add_argument('--projects',type=Path,help='JSON dictionary mapping ids to owner/project')
    p.add_argument('--budget',type=int,help='Use batch prioritization instead of individual decisions')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=lines(a.data/'test-inputs.jsonl')
    if a.repo:
        projects=[a.repo]*len(rows)
    else:
        mapping=json.loads((a.projects or (a.data/'projects.json')).read_bytes())
        check(set(mapping)=={r['id'] for r in rows},'Repository map mismatch')
        projects=[mapping[x['id']] for x in rows]
    check(not a.output.exists(),'Choose a new output file')
    out=build(a.data,a.weights,rows,projects,a.budget)
    dump(a.output,out)
    print('Wrote',len(out),'ranked requests' if a.budget is not None else 'per-issue decisions','without network calls')
