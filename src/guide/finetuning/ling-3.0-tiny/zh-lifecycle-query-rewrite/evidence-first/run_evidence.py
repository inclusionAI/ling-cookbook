# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Run a fixed NF4 baseline, a LoRA, and two-order evidence options on one GPU."""
import argparse
import json
import os
from pathlib import Path
import time

from evaluate import DECODE, digest, frozen_inputs, generator, read_json, read_jsonl, write_json, write_jsonl
from train_qlora import MODEL_REVISION, SYSTEM_PROMPT, load_base, prompt_ids, setup_gpu

from evidence_ranker import CHOICE_MAX_TOKENS, LETTERS, EvidenceRanker, candidate_rows, choice_prompt
from score_evidence import old_guards, only_input, replay, score_guard


def label_tokens(tokenizer, count):
    mapping=[]
    used=set()
    for letter in LETTERS[:count]:
        options=[tokenizer.encode(spelling,add_special_tokens=False) for spelling in (letter," "+letter)]
        group=sorted({tokens[0] for tokens in options if len(tokens)==1})
        if not group or set(group)&used:
            raise RuntimeError("No disjoint single-token option labels")
        used.update(group)
        mapping.append(group)
    return mapping


def select(model,tokenizer,torch,case,known):
    candidates=candidate_rows(case,known)
    if not candidates or len(candidates)+1>len(LETTERS):
        return {"candidates":candidates,"reason":"option_count"}
    count=len(candidates)+1
    labels=label_tokens(tokenizer,count)
    order=list(range(count))
    permutations=[order,order[::-1]]
    probs=[]
    masses=[]
    lengths=[]
    for permutation in permutations:
        chat=choice_prompt(case,candidates,permutation)
        token_ids=tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        lengths.append(len(token_ids))
        if len(token_ids)>CHOICE_MAX_TOKENS:
            return {"candidates":candidates,"reason":"long_choice_input","prompt_tokens":lengths}
        tokens=torch.tensor([token_ids],device="cuda")
        with torch.inference_mode():
            step=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False).logits[0,-1,:].float()
            normalizer=torch.logsumexp(step,dim=-1)
            label_scores=torch.stack([torch.logsumexp(step[token_group],dim=-1) for token_group in labels])
            mass=(torch.logsumexp(label_scores,dim=-1)-normalizer).exp().item()
            by_letter=label_scores.softmax(dim=-1).tolist()
        by_candidate=[0.0]*count
        for candidate,value in zip(permutation,by_letter,strict=True):
            by_candidate[candidate]=value
        probs.append(by_candidate)
        masses.append(mass)
    return {"candidates":candidates,"probabilities":probs,"option_mass":masses,"prompt_tokens":lengths}


def gather_choices(model,tokenizer,torch,rows,router,path):
    start=time.monotonic()
    picked=[]
    with path.open("x",encoding="utf8") as out:
        for row in rows:
            record={"id":row["id"],"selection":select(model,tokenizer,torch,only_input(row),router.known)}
            picked.append(record)
            out.write(json.dumps(record,ensure_ascii=False)+"\n")
            out.flush()
    elapsed=time.monotonic()-start
    print(json.dumps({"stage":path.stem,"questions":len(picked),"seconds":round(elapsed,2)}),flush=True)
    return picked,elapsed


def predict(model,tokenizer,torch,encoded,progress,method):
    if max(len(ids) for _,_,ids in encoded)>512:
        raise ValueError("A frozen baseline prompt exceeds its validated limit")
    generate=generator(model,tokenizer,torch,DECODE)
    begin=time.monotonic()
    output={}
    with progress.open("x",encoding="utf8") as out:
        for row_id,view,ids in encoded:
            rewrite=generate([ids])[0]
            output[(row_id,view)]=rewrite
            out.write(json.dumps({"id":row_id,"view":view,"rewrite":rewrite},ensure_ascii=False)+"\n")
            out.flush()
    elapsed=time.monotonic()-begin
    print(json.dumps({"stage":method,"n":len(output),"seconds":round(elapsed,2)}),flush=True)
    return output,elapsed


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ("study","model","release","prior-pairs","prior-events","output"):
        arg.add_argument("--"+name,type=Path,required=True)
    args=arg.parse_args()
    manifest_path=args.study/"evidence-protocol.json"
    protocol=read_json(manifest_path)
    formal,corpus,manifest=frozen_inputs(args.release/"data","test")
    chosen=read_json(args.release/"results/selection.json")
    case_path=args.study/"independent-long-dialogues.jsonl"
    dev_path=args.study/"dev-smoke.jsonl"
    adapter=args.release/"adapter"
    if (manifest!=protocol["formal_manifest_sha256"] or manifest!=chosen["data_manifest_sha256"]
            or chosen["model_revision"]!=MODEL_REVISION or MODEL_REVISION!=protocol["base_model_revision"]
            or chosen["decode"]!=DECODE or chosen["system_prompt"]!=SYSTEM_PROMPT
            or chosen["model_index_sha256"]!=digest(args.model/"model.safetensors.index.json")
            or digest(adapter/"adapter_model.safetensors")!=protocol["initial_adapter_sha256"]
            or chosen["adapter_sha256"]!=protocol["initial_adapter_sha256"]
            or digest(case_path)!=protocol["cases_sha256"] or digest(dev_path)!=protocol["dev_cases_sha256"]
            or digest(args.study/"evidence_ranker.py")!=protocol["method_sha256"]):
        raise ValueError("Frozen data, decoding, GPU model or evidence method changed")
    guards=old_guards(args.prior_pairs,args.prior_events,protocol)
    rows=read_jsonl(case_path)
    dev=read_jsonl(dev_path)
    args.output.mkdir(parents=True,exist_ok=False)
    router=EvidenceRanker(corpus)
    torch=setup_gpu(os.environ["CUDA_VISIBLE_DEVICES"])
    budget=protocol["allocator_gib"]*1024**3
    free,total=torch.cuda.mem_get_info()
    if free < budget+1024**3:
        raise RuntimeError("Shared GPU memory below the registered budget")
    torch.cuda.set_per_process_memory_fraction(min(1.0,budget/total),0)
    from peft import PeftModel

    model,tokenizer=load_base(args.model)
    model.eval()
    warmup=[dev[0],dev[-1]]
    smoke,_=gather_choices(model,tokenizer,torch,warmup,router,args.output/"dev-smoke.jsonl")
    if all("reason" in item["selection"] for item in smoke):
        raise RuntimeError("Evidence chooser did not reach forward pass for the development smoke cases")

    encoded=[]
    for view,keep in (("full",None),("recent",protocol["short_history"])):
        for row in rows:
            fields=only_input(row)
            if keep:
                fields["history"]=fields["history"][-keep:]
            encoded.append((row["id"],view,prompt_ids(tokenizer,fields)))
    base,base_s=predict(model,tokenizer,torch,encoded,args.output/"base-progress.jsonl","base")
    picks,choice_s=gather_choices(model,tokenizer,torch,rows,router,args.output/"evidence-progress.jsonl")
    model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
    model.eval()
    lora,lora_s=predict(model,tokenizer,torch,encoded,args.output/"lora-progress.jsonl","qlora")
    prediction_path=args.output/"predictions.jsonl"
    records=[]
    for row,entry in zip(rows,picks,strict=True):
        row_id=row["id"]
        assert entry["id"]==row_id
        modes={view:{"base":base[(row_id,view)],"qlora":lora[(row_id,view)]} for view in ("full","recent")}
        modes["full"]["raw"]=row["follow_up"]
        records.append({"id":row_id,"queries":modes,"selection":entry["selection"]})
    write_jsonl(prediction_path,records)
    metrics=replay(args.study,args.release/"data",prediction_path,args.output)
    print(json.dumps({"stage":"independent_result",**metrics}),flush=True)

    initial_formal={pred["id"]:pred["queries"] for pred in read_jsonl(args.release/"results/test/predictions.jsonl")}
    formal_equal=sum(
        a==b for row in formal
        for a,b,_ in [router.rank(only_input(row),initial_formal[row["id"]]["base"],
                                  initial_formal[row["id"]]["qlora"],None)]
    )
    details={
        "protocol_sha256":digest(manifest_path),"predictions_sha256":digest(prediction_path),
        "formal_unchanged_rankings":formal_equal,"formal_n":len(formal),
        "rewrite_prompt_tokens":{"full":max(len(ids) for _,mode,ids in encoded if mode=="full"),
                                 "recent":max(len(ids) for _,mode,ids in encoded if mode=="recent")},
        "choice_seconds":round(choice_s,2),"base_seconds":round(base_s,2),"qlora_seconds":round(lora_s,2),
        "historical_guards":None,"accepted":False,
    }
    gate=protocol["success"]
    if metrics["evidence_vs_existing"]["pair_min_gain"]>=gate["minimum_pair_min_ndcg_gain"]:
        prior_choices={}
        with model.disable_adapter():
            for name,cohort in guards.items():
                prior_choices[name],_=gather_choices(model,tokenizer,torch,[row for row,_ in cohort],
                                                     router,args.output/f"prior-{name}-progress.jsonl")
        guard=score_guard(corpus,guards,prior_choices)
        for name,outcome in guard.items():
            write_jsonl(args.output/f"prior-{name}-rankings.jsonl",outcome.pop("rankings"))
        details["historical_guards"]=guard
        details["accepted"]=formal_equal==len(formal) and all(
            data["pair_min_gain"]+1e-12>=-gate["maximum_old_pair_regression"] for data in guard.values()
        )
    details["peak_reserved_mib"]=round(torch.cuda.max_memory_reserved()/1024**2)
    details["peak_allocated_mib"]=round(torch.cuda.max_memory_allocated()/1024**2)
    write_json(args.output/"decision.json",details)
    print(json.dumps({"stage":"decision",**details}),flush=True)


if __name__=="__main__":
    main()
