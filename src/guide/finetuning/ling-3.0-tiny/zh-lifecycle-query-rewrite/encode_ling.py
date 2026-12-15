"""Extract two masked views per comment. Requires a reviewed, pinned local Ling checkpoint."""
import argparse
import os
from pathlib import Path
import sys
import time

from triage import INDEX, VERSION, candidates, check, digest, lines, metadata, write

LOCAL = ('这是一条软件工单评论。它是否明确报告了文中版本出现故障或遇到同样问题？'
         '仅提问、建议、介绍环境或已经修好算否。只回答A或B。\n评论：{}\nA 是，B 否。答案：')
JOINT = ('以下是同一工单中的两条评论。区分故障反馈和单纯的建议、询问、环境说明或恢复正常。'
         '确认故障仍存在、我也遇到或+1算故障反馈。请只判断最后单独引用的评论。\n'
         '先：{}\n后：{}\n待判断的原文：{}\n它是否报告了该版本的故障？A 没有，B 有。只答一个字母：')


def load_base(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    role_end = tokenizer.convert_tokens_to_ids("<|role_end|>")
    if tokenizer.eos_token_id != role_end:
        raise ValueError(f"Model chat EOS {role_end} differs from tokenizer EOS {tokenizer.eos_token_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model.config.use_cache = False
    if not model.is_loaded_in_4bit:
        raise RuntimeError("Expected a 4-bit NF4 model")
    return model, tokenizer


def encode(model, tok, rows, torch, batch=12):
    jobs = []
    for r in rows:
        candidates(r)
        masked = [VERSION.sub('【版本】', t) for t in r['turns']]
        for target in masked:
            for msg in (LOCAL.format(target), JOINT.format(*masked, target)):
                ids = tok.apply_chat_template([dict(role='user', content=msg)], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=False)
                if not 0 < len(ids) <= 512:
                    raise ValueError('Prompt too long')
                jobs.append((ids, len(jobs)))
    jobs.sort(key=lambda p: len(p[0]))
    if [tok.encode(c, add_special_tokens=False) for c in 'AB'] != [[32], [33]]:
        raise ValueError('Unexpected tokenizer')
    model.eval()
    hidden = torch.empty(len(jobs), model.config.hidden_size, dtype=torch.float64)
    with torch.inference_mode():
        weights = model.get_output_embeddings().weight[[32, 33]].cpu().double()
        for k in range(0, len(jobs), batch):
            block = jobs[k:k+batch]
            ids = [t + [tok.pad_token_id]*(len(block[-1][0])-len(t)) for t, _ in block]
            states = model.model(input_ids=torch.tensor(ids, device='cuda'),
                                 use_cache=False, return_dict=True).last_hidden_state
            hidden[[j for _, j in block]] = states[range(len(block)), [len(t)-1 for t, _ in block]].cpu().double()
            del states
            if k % (batch*8) == 0:
                print('prompts', k+len(block), '/', len(jobs), flush=True)
    h = hidden.reshape(-1, 2, hidden.size(1))
    h[:, 1].neg_()
    return h.flatten(1), h @ (weights[0]-weights[1])


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    check(sys.byteorder == "little", "Expected little-endian machine")
    check(args.output.suffix == ".bin", "Use a .bin output")
    meta = args.output.with_suffix(".meta.json")
    check(not (args.output.exists() or meta.exists()), "Choose a fresh output path")
    index = args.model / "model.safetensors.index.json"
    check(digest(index.read_bytes().replace(b"\r\n", b"\n")) == INDEX, "Wrong snapshot")
    rows = lines(args.inputs)
    check(len({r["id"] for r in rows}) == len(rows) > 0, "Empty or duplicate IDs")
    for row in rows:
        candidates(row)
    check(os.getenv("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 1 and
          torch.cuda.is_bf16_supported(), "Select one BF16 GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11*1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    start = time.monotonic()
    model, tokenizer = load_base(args.model)
    x, m = encode(model, tokenizer, rows, torch)
    check(torch.isfinite(x).all() and torch.isfinite(m).all() and torch.equal(x.float().double(), x),
          "Invalid or inexact float conversion")
    data = x.float().contiguous().numpy().tobytes() + m.contiguous().numpy().tobytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    write(meta, metadata(rows, data))
    print("Issues", len(rows), "seconds", round(time.monotonic()-start, 2),
          "peak reserved MiB", round(torch.cuda.max_memory_reserved()/2**20))


if __name__ == "__main__":
    main()
