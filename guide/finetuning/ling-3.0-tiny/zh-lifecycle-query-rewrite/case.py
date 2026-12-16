"""Replay one real version comparison, from its original text to the exact query, on CPU."""
import base64
import zlib
from triage import HERE,check,read,sample,unpack,plan,candidates,output_layer,role_pair,project,priority,probabilities
from focus_pair import focal


def replay():
    demo = read(HERE / "case.json")
    row = focal(demo["original"])
    check(row==demo["rows"][0],"Candidate views do not match original")
    model = read(HERE / "weights.json")
    raw = demo["role"]
    pair, = unpack([row],zlib.decompress(base64.b64decode(raw["blob"])),raw["meta"])
    code = row["id"]
    text, = sample(demo)
    history = read(HERE / "snapshot.json")
    index = next(i for i,r in enumerate(history["issues"]) if r["id"]==code)
    record = history["issues"][index]
    layer = output_layer(row,model)
    joined = role_pair(text,pair)
    from joint_model import marginal,route,describe
    outcomes = describe(layer,joined,demo['context'])
    logits = marginal(outcomes)
    score = route(outcomes,layer["priority"])
    restored = probabilities(score,row,model["rates"])
    query = plan([row],[text],model,{code:demo["repo"]},2,{code:pair},{code:demo['context']})
    items = []
    for request in query:
        slot = request["position"]-1
        pos = 2*index+slot
        evidence = demo["search"][slot]
        target = int(record["url"].rsplit("/",1)[-1])
        rank = evidence["top"].index(target)+1 if target in evidence["top"] else 0
        check(rank==record["ranks"][slot] and evidence["version"]==candidates(row)[slot],"Rank mismatch")
        items.append(dict(query=request["query"],logit=round(logits[slot],4),before_schedule=round(restored[slot],4),
                          priority=round(request["priority"],4),rank=rank,
                          previous=history["orders"]["early+R"].index(pos)+1,
                          current=history["orders"]["new+R"].index(pos)+1))
    return dict(source=record["url"],messages=demo["original"]["turns"],votes=record["votes"],requests=items)


if __name__=="__main__":
    import json
    print(json.dumps(replay(),ensure_ascii=False,indent=2))
