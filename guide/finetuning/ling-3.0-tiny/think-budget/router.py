"""Single-token routing with a rank-8 LoRA on Ling's vocabulary projection."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from budget import CFG, read, write, metrics


def encode(tok, question):
    query = (
        "Select the cheapest strategy likely to give the correct numeric answer to this "
        "math problem using Qwen3.8-27B. A: answer directly (16 tokens). "
        "B: compact calculations (96 tokens). C: step by step (384 tokens). "
        "Output only A, B or C.\n" + question
    )
    return tok.apply_chat_template([dict(role='user',content=query)],
                                   tokenize=True, add_generation_prompt=True, enable_thinking=False)


def load(path, adapter=None):
    tok = AutoTokenizer.from_pretrained(path,trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True,
             dtype=torch.bfloat16, device_map={'':'cuda:0'}, attn_implementation='eager')
    base.requires_grad_(False).eval()
    letters = [tok.encode(x,add_special_tokens=False) for x in 'ABC']
    assert all(len(x)==1 for x in letters)
    ids = torch.tensor([x[0] for x in letters],device='cuda')
    if adapter:
        model = PeftModel.from_pretrained(base,str(adapter))
    else:
        rank = CFG['lora_rank']
        model = get_peft_model(base,LoraConfig(r=rank,lora_alpha=rank*2,
                    target_modules=['lm_head'],lora_dropout=0.,bias='none'))
    return tok,model.eval(),ids


@torch.no_grad()
def features(tok,model,questions):
    # Causal right padding cannot affect the final real token. Keep its exact index.
    rows = [encode(tok,q) for q in questions]
    order = sorted(range(len(rows)),key=lambda i:len(rows[i]))
    states = [None]*len(rows)
    for j in range(0,len(order),CFG['router_batch']):
        ii = order[j:j+CFG['router_batch']]
        length = [len(rows[i]) for i in ii]
        if max(length)>1024:
            raise ValueError('Router input exceeds 1024 tokens')
        inputs = torch.tensor([rows[i]+[tok.pad_token_id]*(max(length)-len(rows[i]))
                               for i in ii],device='cuda')
        h = model.get_base_model().model(input_ids=inputs,use_cache=False,return_dict=True)[0]
        last = h[torch.arange(len(ii)),torch.tensor(length)-1].contiguous().cpu()
        if not torch.isfinite(last).all():
            raise FloatingPointError(f'Non-finite features at batch {j}')
        for i,vec in zip(ii,last):
            states[i] = vec
        if j%128==0:
            print('encoded',j+len(ii),len(rows),flush=True)
    return torch.stack(states).cuda(),[len(x) for x in rows]


def logits(model,h,ids,base=False):
    head = model.get_base_model().lm_head
    # Evaluate only the three output rows allowed by constrained decoding.
    scores = F.linear(h.float(),head.base_layer.weight[ids].float())
    if not base:
        z = head.lora_A['default'](h.float())
        scores = scores + F.linear(z,head.lora_B['default'].weight[ids])*head.scaling['default']
    return scores


def calibrated(scores,rows):
    # Same validation-only offset search for the original and fine-tuned models.
    table = scores.detach().cpu()
    best = None
    for a in range(-10,11):
        for b in range(-10,11):
            offset = [float(a),float(b),0.]
            actions = (table+torch.tensor(offset)).argmax(1).tolist()
            m = metrics(rows,actions)
            key = (m['utility'], -abs(a)-abs(b))
            if not best or key>best[0]:
                best = (key,offset)
    return best[1]


def save_adapter(model,out):
    model.peft_config['default'].base_model_name_or_path = CFG['router']
    model.save_pretrained(out,save_embedding_layers=False)
    card = ("---\nbase_model: inclusionAI/Ling-3.0-tiny\nlibrary_name: peft\n---\n\n"
            "# ThinkBudget for Qwen3.8-27B\n\n"
            "Use this adapter for constrained A/B/C routing with routing.json. "
            "The labels are based on greedy GSM8K responses. "
            "Only compare the three allowed output tokens.\n")
    (out/'README.md').write_text(card,encoding='utf-8')


def train(root,tok,model,ids):
    train = [r for r in read(root/'train.jsonl') if r['label'] is not None]
    val = read(root/'val.jsonl')
    h,_ = features(tok,model,[r['question'] for r in train+val])
    x,v = h[:len(train)],h[len(train):]
    y = torch.tensor([r['label'] for r in train],device='cuda')
    keep = [i for i,r in enumerate(val) if r['label'] is not None]
    target = torch.tensor([val[i]['label'] for i in keep],device='cuda')
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=CFG['lr'])
    best, history = float('inf'),[]
    for epoch in range(1,CFG['epochs']+1):
        for ii in torch.randperm(len(train),device='cuda').split(32):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(model,x[ii],ids),y[ii])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        with torch.no_grad():
            pred = logits(model,v,ids)
            score = F.cross_entropy(pred[keep],target).item()
            if not torch.isfinite(pred).all():
                raise FloatingPointError(f'Non-finite validation logits at epoch {epoch}')
            history.append(dict(epoch=epoch,val_loss=score,**metrics(val,pred.argmax(1).tolist())))
            print(history[-1],flush=True)
            if score<best:
                best = score
                save_adapter(model,root/'adapter')
                settings = dict(epoch=epoch,base=calibrated(logits(model,v,ids,True),val),
                                lora=calibrated(pred,val))
                (root/'adapter'/'routing.json').write_text(json.dumps(settings,indent=2)+'\n')
    write(root/'history.jsonl',history)


@torch.no_grad()
def predict(root,tok,model,ids,rows):
    settings = json.loads((root/'adapter'/'routing.json').read_text())
    torch.cuda.synchronize()
    start = time.perf_counter()
    x,lengths = features(tok,model,[r['question'] for r in rows])
    outputs = {}
    for key in ('base','lora'):
        s = logits(model,x,ids,key=='base')
        outputs[key+'_raw'] = s.argmax(1).tolist()
        outputs[key+'_scores'] = s.cpu().tolist()
        outputs[key] = (s+torch.tensor(settings[key],device=s.device)).argmax(1).tolist()
    print('Shared feature + dual head replay seconds:',round(time.perf_counter()-start,2))
    return [dict(id=r['id'],router_tokens=lengths[i],**{k:v[i] for k,v in outputs.items()})
            for i,r in enumerate(rows)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['train','predict','route'])
    p.add_argument('--out',type=Path,default=Path('run'))
    p.add_argument('--model',default=CFG['router'])
    p.add_argument('--question')
    args = p.parse_args()
    root = args.out
    torch.manual_seed(CFG['seed'])
    tok,model,ids = load(args.model,None if args.action=='train' else root/'adapter')
    if args.action=='train':
        train(root,tok,model,ids)
    elif args.action=='predict':
        rows = read(root/'test.jsonl')
        write(root/'predictions.jsonl',predict(root,tok,model,ids,rows))
    else:
        if not args.question:
            p.error('supply --question')
        result = predict(root,tok,model,ids,[dict(id='demo',question=args.question)])[0]
        print(json.dumps(dict(arm=result['lora'],strategy=CFG['budgets'][result['lora']])))
    print('Peak allocated GiB:',torch.cuda.max_memory_allocated()/2**30)


if __name__=='__main__':
    main()
