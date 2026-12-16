"""Encode one attribution prompt per candidate for messages comparing two versions."""
from pathlib import Path
import argparse, os, re, time, sys
from triage import HERE, VERSION, INDEX, candidates, check, digest, lines, metadata, unpack, write
from encode_ling import load_base

QUESTION = ('软件工单中有两个版本。只判断标为【甲】的版本，忽略【乙】本身的故障。'
            '明确说甲出错、不可用、仍失败或复现才选A。只列系统配置、询问、建议尝试、升级后正常、'
            '不知道哪个版本出错，都选B。例：“甲会卡，改用乙正常”选A，“乙会卡，改用甲正常”选B。'
            '\n完整对话：{}\n提到甲的片段：{}\n明确报告甲有故障吗？只回答A或B：')


def prompt(text):
    masked = VERSION.sub('【甲】', text).replace('【另版】', '【乙】')
    parts = re.split(r'[\n。，；！,;!?？｜]+', masked)
    evidence = '；'.join(s.strip() for s in parts if '【甲】' in s)
    return QUESTION.format(masked, evidence)


def marked(rows):
    return [r for r in rows if '【另版】' in r['turns'][0]]


def read_roles(rows, path):
    subset = marked(rows)
    if not subset:
        return {}
    m = metadata_path(path)
    import json
    meta = json.loads(m.read_bytes())
    check(meta.pop('prompt')==digest(QUESTION.encode()),'Different attribution prompt')
    return {r['id']:pair for r,pair in zip(subset,unpack(subset,path.read_bytes(),meta),strict=True)}


def metadata_path(path):
    return path.with_suffix('.meta.json')


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=marked(lines(a.inputs))
    check(rows and sys.byteorder=='little','Need marked examples and a little-endian CPU')
    for r in rows:
        candidates(r)
    check(not a.output.exists() and not metadata_path(a.output).exists(),'Choose new output')
    check(digest((a.model/'model.safetensors.index.json').read_bytes().replace(b'\r\n',b'\n'))==INDEX,'Wrong model')
    check(os.getenv("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),
          "Select one BF16-capable GPU")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11*1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    start=time.monotonic()
    model,tok=load_base(a.model)
    model.eval()
    jobs=[]
    for r in rows:
        for text in r['turns']:
            ids=tok.apply_chat_template([dict(role="user",content=prompt(text))],tokenize=True,
                                        add_generation_prompt=True,enable_thinking=False)
            check(0<len(ids)<=512,'Prompt too long')
            jobs.append((ids,len(jobs)))
    jobs.sort(key=lambda t:len(t[0]))
    check([tok.encode(c,add_special_tokens=False) for c in 'AB']==[[32],[33]],'Wrong tokenizer')
    h=torch.empty(len(jobs),2,model.config.hidden_size,dtype=torch.float64)
    with torch.inference_mode():
        w=model.get_output_embeddings().weight[[32,33]].cpu().double()
        for b in range(0,len(jobs),12):
            block=jobs[b:b+12]
            ids=[a+[tok.pad_token_id]*(len(block[-1][0])-len(a)) for a,_ in block]
            states=model.model(input_ids=torch.tensor(ids,device='cuda'),use_cache=False,output_hidden_states=True,return_dict=True)
            for col,layer in enumerate((17,-1)):
                values=states.hidden_states[layer][range(len(block)),[len(t)-1 for t,_ in block]]
                h[[j for _,j in block],col]=values.cpu().double()
            del states
            if b%96==0: print('Role',b+len(block),'/',len(jobs),flush=True)
    logits=h@(w[0]-w[1])
    check(torch.isfinite(h).all() and torch.isfinite(logits).all(),'Invalid states')
    data=h.flatten(1).float().contiguous().numpy().tobytes()+logits.contiguous().numpy().tobytes()
    a.output.write_bytes(data)
    write(metadata_path(a.output),dict(**metadata(rows,data),prompt=digest(QUESTION.encode())))
    print('Issues',len(rows),'seconds',round(time.monotonic()-start,2),'peak reserved MiB',
          round(torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    main()
