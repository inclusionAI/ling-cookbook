"""Extract two masked views per comment. Requires a reviewed, pinned local Ling checkpoint."""
import argparse
import os
from pathlib import Path
import sys
import time

from triage import VIEWS, INDEX, VERSION, candidates, check, digest, lines, metadata, write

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


EVIDENCE = ('标注软件反馈。只根据发言本身，判断【版本】是否出了问题。'
            '“升级后也不行”“+1，我也是”“卡住了，有办法吗”选A。'
            '“会出错吗”“试试降级”“已解决”“我的环境如下”选B。'
            '遇到故障选A，缺少证据选B。\n发言：{}\n选项：')


def evidence(model, tok, rows, torch, batch=16, pool=False):
    """Intermediate and final response states for one masked comment at a time."""
    jobs = []
    for row in rows:
        for text in row["turns"]:
            masked = VERSION.sub("【版本】", text)
            if pool:
                ids = tok.encode(masked, add_special_tokens=False)
            else:
                dialog = [dict(role="user", content=EVIDENCE.format(masked))]
                ids = tok.apply_chat_template(dialog, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            check(0 < len(ids) <= (256 if pool else 512), "Comment too long")
            jobs.append((ids, len(jobs)))
    jobs.sort(key=lambda item: len(item[0]))
    check([tok.encode(c, add_special_tokens=False) for c in 'AB'] == [[32], [33]], "Unexpected tokenizer")
    model.eval()
    hidden = torch.empty(len(jobs), 2, model.config.hidden_size, dtype=torch.float64)
    with torch.inference_mode():
        weights = model.get_output_embeddings().weight[[32, 33]].cpu().double()
        for k in range(0, len(jobs), batch):
            block = jobs[k:k + batch]
            ids = [t + [tok.pad_token_id] * (len(block[-1][0]) - len(t)) for t, _ in block]
            result = model.model(input_ids=torch.tensor(ids, device="cuda"), use_cache=False,
                                 output_hidden_states=True, return_dict=True)
            for col, depth in enumerate((17, -1)):
                value = result.hidden_states[depth][range(len(block)), [len(t) - 1 for t, _ in block]]
                if pool:
                    value = torch.stack([result.hidden_states[(10, 19)[col]][i, :len(t)].float().mean(0)
                                         for i, (t, _) in enumerate(block)]).to(torch.bfloat16)
                hidden[[j for _, j in block], col] = value.cpu().double()
            del result
            if k % (batch * 8) == 0:
                print("prompts", k + len(block), "/", len(jobs), flush=True)
    return hidden.flatten(1), hidden @ (weights[0] - weights[1])


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    check(sys.byteorder == "little", "Expected little-endian machine")
    check(args.output.suffix == ".bin", "Use a .bin output")
    paths = {name: args.output.with_name(args.output.stem + suffix + ".bin") for name, suffix in VIEWS.items()}
    for path in paths.values():
        check(not (path.exists() or path.with_suffix(".meta.json").exists()), "Choose a fresh output path")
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        print("Encoding", name, flush=True)
        if name == "base":
            x, m = encode(model, tokenizer, rows, torch)
        elif name == "evidence17":
            x, m = evidence(model, tokenizer, rows, torch)
        else:
            x, m = evidence(model, tokenizer, rows, torch, batch=24, pool=True)
        check(torch.isfinite(x).all() and torch.isfinite(m).all() and torch.equal(x.float().double(), x),
              "Invalid or inexact float conversion")
        data = x.float().contiguous().numpy().tobytes() + m.contiguous().numpy().tobytes()
        record = metadata(rows, data)
        if name != "base":
            record["view"] = name
        path.write_bytes(data)
        write(path.with_suffix(".meta.json"), record)
        torch.cuda.empty_cache()
    print("Issues", len(rows), "seconds", round(time.monotonic()-start, 2),
          "peak reserved MiB", round(torch.cuda.max_memory_reserved()/2**20))


if __name__ == "__main__":
    main()
