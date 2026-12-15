"""A third, evidence-focused view of the same masked comments, plus a pre-final representation."""
import argparse
from pathlib import Path
import sys,os,time
from focus_data import VERSION, digest, dump, lines
from fit_dialogue import pair, INDEX
from cache_ling import binary_digest

PROMPT = ('请替检索员判断【目标】评论的作者是否说自己遇到了该版本的故障。'
          '同一问题、复现、仍不行或同样症状都算。询问、建议、已恢复、只列环境不算。'
          '前后评论可能是不同的人，不能把另一人的故障当成目标的。\n'
          '第一条 {}\n第二条 {}\n目标是第{}条。A 有故障报告，B 没有明确故障报告。只输出选项字母。')


def generate(path,inputs,output):
    from train_qlora import setup_gpu,load_base
    if sys.byteorder!='little' or digest(path/'model.safetensors.index.json')!=INDEX:
        raise ValueError('Model index or endianness')
    start=time.monotonic()
    torch=setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
    model,tok=load_base(path)
    if [tok.encode(ch,add_special_tokens=False) for ch in 'AB']!=[[32],[33]]:
        raise ValueError('Token IDs')
    model.eval()
    rows=lines(inputs)
    jobs=[]
    for r in rows:
        if set(r)!={'id','turns'}:
            raise ValueError('Unexpected metadata')
        pair(r['turns'])
        masked=[VERSION.sub('【版本】',t) for t in r['turns']]
        for pos in '一二':
            prompt=PROMPT.format(*masked,pos)
            ids=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,
                                        add_generation_prompt=True,enable_thinking=False)
            if not 0<len(ids)<=512:
                raise ValueError('Unexpected length')
            jobs.append((ids,len(jobs)))
    jobs.sort(key=lambda r:len(r[0]))
    width=model.config.hidden_size
    x=torch.empty(len(jobs),2*width,dtype=torch.float32)
    with torch.inference_mode():
        w=model.get_output_embeddings().weight[[32,33]].cpu().double()
        for i in range(0,len(jobs),8):
            block=jobs[i:i+8]
            index=[j for _,j in block]
            lengths=[len(t)-1 for t,_ in block]
            padded=[t+[tok.pad_token_id]*(len(block[-1][0])-len(t)) for t,_ in block]
            h=model.model(input_ids=torch.tensor(padded,device='cuda'),use_cache=False,
                          return_dict=True,output_hidden_states=True)
            if len(h.hidden_states)<8:
                raise ValueError('Missing intermediate state')
            x[index,:width]=h.last_hidden_state[range(len(block)),lengths].cpu().float()
            x[index,width:]=h.hidden_states[-7][range(len(block)),lengths].cpu().float()
            del h
            if i%96==0:print('view',len(block)+i,len(jobs),flush=True)
    m=x[:,:width].double()@(w[0]-w[1])
    if not torch.isfinite(x).all() or not torch.isfinite(m).all():
        raise ValueError('Non-finite outputs')
    output.mkdir(exist_ok=True,parents=True)
    target=output/'states.bin'
    target.write_bytes(x.numpy().tobytes()+m.numpy().tobytes())
    meta=dict(dim=width*2,issues=len(rows),encoder=digest(Path(__file__)),index=INDEX,
              inputs=digest(inputs),states=binary_digest(target),
              seconds=round(time.monotonic()-start,2),peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
    dump(output/'run.json',[meta])
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','inputs','output'):
        p.add_argument('--'+key,required=True,type=Path)
    a=p.parse_args()
    generate(a.model,a.inputs,a.output)
