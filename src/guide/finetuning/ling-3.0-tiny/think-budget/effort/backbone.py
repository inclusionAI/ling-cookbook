"""Cache the frozen prefix. The last transformer block remains trainable."""

import argparse
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from observe import P, digest, read

PREFIX = (
    "Choose a strategy for Qwen3.8-27B to solve this math problem accurately "
    "at low token cost. A: no thinking, answer only. B: low reasoning effort. "
    "C: medium effort. D: extra high effort. E: no thinking, compact equations "
    "within 96 tokens. Return only A, B, C, D or E.\n"
)


def load(path):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    net = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    )
    net.requires_grad_(False).eval()
    if len(net.model.layers) != 24 or net.model.layers[-1].attention_layer_type != "attention":
        raise ValueError("Expected Ling-3.0-tiny with 24 layers and final MLA")
    return tok, net


def encode(tok, q):
    tokens = tok.apply_chat_template(
        [{"role": "user", "content": PREFIX + q}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
    )
    if len(tokens) > 1024:
        raise ValueError("Router prompt exceeds 1024 tokens")
    return torch.tensor(tokens)


@torch.no_grad()
def extract(tok, net, questions, bs=16):
    seqs = [encode(tok, q) for q in questions]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    captured = []

    def tap(layer, args):
        captured.append(args[0].detach())

    handle = net.model.layers[-1].register_forward_pre_hook(tap)
    codes = [tok.encode(a, add_special_tokens=False) for a in "ABCDE"]
    assert all(len(x) == 1 for x in codes)
    weight = net.lm_head.weight[[x[0] for x in codes]].float()
    data = [None] * len(seqs)
    try:
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            inputs = pad_sequence(
                [seqs[i] for i in idx], batch_first=True, padding_value=tok.pad_token_id
            ).cuda()
            y = net.model(input_ids=inputs, use_cache=False, return_dict=True)[0]
            z = captured.pop()
            last = y[torch.arange(len(idx)), torch.tensor([len(seqs[i]) - 1 for i in idx])]
            scores = last.float() @ weight.T
            if not torch.isfinite(scores).all():
                raise ValueError("Nonfinite features")
            for j, i in enumerate(idx):
                data[i] = (z[j, : len(seqs[i])].cpu(), last[j].cpu(), scores[j].cpu())
            if start % 128 == 0:
                print("encoded", start + len(idx), len(seqs), flush=True)
    finally:
        handle.remove()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=P["router"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()
    tok, net = load(args.model)
    for name in args.splits:
        qs = [r for r in read(args.data / "questions.jsonl") if r["split"] == name]
        data = extract(tok, net, [r["question"] for r in qs])
        assert len(data) == P[name]
        torch.save(
            {
                "features": data,
                "ids": [q["id"] for q in qs],
                "template": digest(PREFIX.encode()),
                "questions": [digest(q["question"].encode()) for q in qs],
            },
            args.data / (name + ".pt"),
        )
        print(name, "cached", flush=True)
