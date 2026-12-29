"""Train attention over all cached prefix states. Only the final query contributes to the loss."""

import sys
from functools import lru_cache
from pathlib import Path

from corpus import read, sha
from ling import TARGET, tail

NAMES = ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "dense"]
TARGETS = [TARGET.rsplit(".", 1)[0] + "." + name for name in NAMES]


def adapt(net, rank, alpha, dropout, targets=None):
    from peft import LoraConfig, get_peft_model

    names = targets or TARGETS
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=names,
        inference_mode=False,
    )
    peft = get_peft_model(net, cfg)
    pars = {k: p for k, p in peft.named_parameters() if p.requires_grad}
    if len(pars) != 2 * len(names) or any(not any(n + ".lora_" in k for n in names) for k in pars):
        raise ValueError("Check trainable module names")
    print("Trainable", len(pars), "matrices", sum(p.numel() for p in pars.values()), flush=True)
    return peft, list(pars.values())


@lru_cache(maxsize=2)
def load_sequence(path, signature):
    import torch
    from safetensors.torch import load_file

    folder = Path(path)
    spec = read(folder / "runtime.json")
    if (
        sha(folder / "runtime.json") != signature
        or spec["representation"] != "decoder23_input_bf16_packed_v1"
    ):
        raise ValueError("Wrong sequence cache")
    info = read(folder / "info.json")
    start = torch.zeros(info["count"], dtype=torch.long)
    length = start.clone()
    values = torch.empty((info["tokens"], 1536), dtype=torch.bfloat16)
    offset = 0
    for part, checksum in enumerate(spec["part_sha256"]):
        f = folder / "sequence" / f"{part:05}.safetensors"
        if sha(f) != checksum:
            raise ValueError("Prefix feature checksum mismatch")
        s = load_file(str(f))
        idx = s["idx"]
        lens = s["lengths"]
        if (length[idx] > 0).any() or lens.sum() != len(s["sequence"]):
            raise ValueError("Incorrect part offsets")
        right = lens.cumsum(0) + offset
        start[idx] = right - lens
        length[idx] = lens
        values[offset : right[-1]].copy_(s["sequence"])
        if not torch.equal(values[right - 1], s["residual"]):
            raise ValueError("Last position mismatch")
        offset = int(right[-1])
    if offset != len(values) or (length < 1).any():
        raise ValueError("Missing cached features")
    print("Sequence states loaded", folder.name, tuple(values.shape), flush=True)
    return values, start, length


def packed(sequence, indices, device="cuda"):
    import torch

    data, start, length = sequence
    sizes = length[indices]
    col = torch.arange(int(sizes.max()))
    index = start[indices, None] + torch.minimum(col[None, :], sizes[:, None] - 1)
    x = data.index_select(0, index.reshape(-1)).view(*index.shape, -1)
    return x.to(device), sizes.to(device)


def last_query(net, states, sizes, grad=False):
    """Use official MLA projections and RoPE, retaining just the final valid query per example."""
    import torch

    layer = net.model.layers[-1]
    attn = layer.attention
    if not attn.config.rope_interleave or attn.gated_attention_proj_granularity_type != "head_wise":
        raise ValueError("This path is specific to Ling-3.0-tiny")
    b, n, _ = states.shape
    row = torch.arange(b, device=states.device)
    pos = sizes - 1
    positions = torch.arange(n, device=states.device)[None, :]
    cos, sin = net.model.rotary_emb(states, positions)
    norm = layer.input_layernorm(states)
    last = norm[row, pos]
    q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(last))).view(
        b, attn.num_heads, 1, attn.qk_head_dim
    )
    q0, qr = q.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    kv = attn.kv_a_proj_with_mqa(norm)
    low, kr = kv.split([attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1)
    full = (
        attn.kv_b_proj(attn.kv_a_layernorm(low))
        .reshape(b, n, attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim)
        .transpose(1, 2)
    )
    k0, v = full.split([attn.qk_nope_head_dim, attn.v_head_dim], dim=-1)
    rotate = sys.modules[type(attn).__module__].apply_rotary_pos_emb_interleave
    # Broadcasting the single Q across positions rotates it at each angle. Keep only its true position.
    rq, rk = rotate(qr, kr.unsqueeze(1), cos, sin)
    query = torch.cat([q0, rq[row, :, pos, :].unsqueeze(2)], dim=-1)
    keys = torch.cat([k0, rk.expand(-1, attn.num_heads, -1, -1)], dim=-1)
    logits = (query @ keys.transpose(2, 3)) * attn.scaling
    logits = logits.masked_fill(
        (positions >= sizes[:, None])[:, None, None, :], torch.finfo(logits.dtype).min
    )
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    proj = (probs @ v).squeeze(2)
    gate = torch.sigmoid(attn.g_proj(last).float()).to(proj.dtype)
    pre = (proj * gate.unsqueeze(-1)).reshape(b, -1).contiguous()
    return tail(net, states[row, pos], pre, grad)
