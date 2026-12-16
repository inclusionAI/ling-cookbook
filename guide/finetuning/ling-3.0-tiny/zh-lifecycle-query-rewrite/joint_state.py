"""One additional frozen Ling pass per conversation. Encode the four possible outcomes together."""
from triage import VERSION, metadata, candidates, lines, check, write, digest, read, INDEX
from encode_ling import load_base
from pathlib import Path
import argparse,sys,time,os,struct,math
QUESTION=('工单里明确反馈了哪些版本发生故障？重现、依然失败、我也遇到了，都算报障。'
          '列环境、建议试用、恢复正常、询问会不会有问题不算。两版都失败时保留两个。'
          '\n两轮对话：{}\nA 仅甲出错，B 仅乙出错，C 甲乙都出错，D 没有明确报障。只回答一个字母。')

def prompt(row):
    names=candidates(row)
    t=row['turns']
    text=t[0].replace('【另版】','【乙】') if '【另版】' in t[0] else ' ｜ '.join(t)
    masked=VERSION.sub(lambda m: '【甲】' if m[0]==names[0] else '【乙】',text)
    return QUESTION.format(masked)

def load_pairs(rows,path):
    blob=path.read_bytes()
    check(read(path.with_suffix('.meta.json'))==dict(**metadata(rows,blob),question=digest(QUESTION.encode())),'Pair source or model mismatch')
    fmt='<3072f4d'
    check(len(blob)==struct.calcsize(fmt)*len(rows),'Pair cache length mismatch')
    for v in struct.iter_unpack(fmt,blob):
        check(all(map(math.isfinite,v)),'Invalid joint cache')
        yield v[:3072],v[3072:]

def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True,type=Path)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    rows=lines(args.inputs)
    m=args.output.with_suffix('.meta.json')
    check(len({r['id'] for r in rows})==len(rows)>0 and not args.output.exists() and not m.exists(),'Select distinct inputs and unused output paths')
    check(sys.byteorder=='little' and digest((args.model/'model.safetensors.index.json').read_bytes().replace(b'\r\n',b'\n'))==INDEX,'Wrong checkpoint')
    check(os.getenv('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'Choose one BF16 GPU')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
    start=time.monotonic()
    model,tok=load_base(args.model)
    model.eval()
    jobs=[]
    for j,r in enumerate(rows):
        ids=tok.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        check(0<len(ids)<=512,'Prompt length')
        jobs.append((ids,j))
    jobs.sort(key=lambda t:len(t[0]))
    check([tok.encode(c,add_special_tokens=False) for c in 'ABCD']==[[32],[33],[34],[35]],'Tokenizer mismatch')
    h=torch.empty(len(jobs),2,model.config.hidden_size,dtype=torch.float64)
    with torch.inference_mode():
        w=model.get_output_embeddings().weight[[32,33,34,35]].cpu().double()
        for k in range(0,len(jobs),12):
            block=jobs[k:k+12]
            ids=[v+[tok.pad_token_id]*(len(block[-1][0])-len(v)) for v,_ in block]
            hidden=model.model(input_ids=torch.tensor(ids,device='cuda'),use_cache=False,output_hidden_states=True,return_dict=True)
            for col,layer in enumerate((18,-1)):
                h[[j for _,j in block],col]=hidden.hidden_states[layer][range(len(block)),[len(v)-1 for v,_ in block]].cpu().double()
            del hidden
            if k%96==0:print('Pairs',k+len(block),'/',len(jobs),flush=True)
    logits=h[:,1]@w.T
    check(torch.isfinite(h).all() and torch.isfinite(logits).all(),'Invalid model output')
    blob=b''.join(struct.pack('<3072f4d',*x,*z) for x,z in zip(h.flatten(1).tolist(),logits.tolist()))
    args.output.write_bytes(blob)
    write(m,dict(**metadata(rows,blob),question=digest(QUESTION.encode())))
    print('Pairs',len(rows),'seconds',round(time.monotonic()-start,2),'peak reserved MiB',round(torch.cuda.max_memory_reserved()/2**20))

if __name__=='__main__':main()
