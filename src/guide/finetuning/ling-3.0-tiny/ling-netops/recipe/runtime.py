"""Load the pinned Ling model, pack the frozen expert banks and attach LoRA."""

import sys

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .experts import pack


def sdpa(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    # MLA uses QK width 192 and V width 128. Pad V for the flash SDPA kernel.
    n = value.size(-1)
    value = F.pad(value, (0, query.size(-1) - n))
    # Fully masked left-padding rows must stay zero, including before recurrent KDA layers.
    if attention_mask is not None:
        attention_mask = attention_mask == 0
    out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        is_causal=attention_mask is None and query.shape[2] > 1,
        scale=scaling,
    )
    return out[..., :n].transpose(1, 2).contiguous(), None


def backbone(path):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    config.use_cache = False
    model = AutoModelForCausalLM.from_pretrained(
        path,
        config=config,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    )
    if model.__class__.__name__ != "BailingMoeV3ForCausalLM":
        raise ValueError("Expected Ling-3.0-tiny remote code")
    model.requires_grad_(False)
    return model, tok


def load_model(path, adapter=None, train=False, nf4=True):
    model, tok = backbone(path)
    total = sum(p.numel() for p in model.parameters())
    sys.modules[model.__class__.__module__].eager_attention_forward = sdpa
    packed = pack(model, nf4)
    torch.cuda.empty_cache()
    if train and adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
        if any(p.requires_grad and ".lora_" not in name for name, p in model.named_parameters()):
            raise ValueError("unexpected trainable base weights")
        model.train()
    elif train:
        # Restrict adapters to attention projections in the top 12 blocks.
        low = max(0, len(model.model.layers) - 12)
        target = [
            name
            for name, m in model.named_modules()
            if ".attention." in name
            and int(name.split(".")[2]) >= low
            and name.split(".")[-1]
            in {"q_proj", "k_proj", "v_proj", "o_proj", "q_b_proj", "kv_b_proj", "dense"}
        ]
        if not target:
            raise ValueError("No attention adapters")
        model = get_peft_model(
            model,
            LoraConfig(
                target_modules=target,
                task_type="CAUSAL_LM",
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                bias="none",
            ),
        )
        model.train()
    else:
        if adapter:
            model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
        # Decode from BF16 reconstructions of the same NF4 blocks. No expert is re-quantized.
        if nf4:
            for block in model.model.layers[1:]:
                for bank in (block.mlp.in_bank, block.mlp.out_bank):
                    bank.packed = bank.unpack()
                    bank.state = None
            torch.cuda.empty_cache()
        model.eval()
    metadata = {
        "base_parameters": total,
        "nf4_parameters": packed if nf4 else 0,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return model, tok, metadata


def loss(model, ids, labels, decision, branch_weight, turn_mix):
    net = model.get_base_model()
    h = net.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    targets = labels[:, 1:]
    keep = targets.ne(-100)
    logits = net.lm_head(h[:, :-1][keep])
    if branch_weight == 1 and not turn_mix:
        return F.cross_entropy(logits.float(), targets[keep])
    ce = F.cross_entropy(logits.float(), targets[keep], reduction="none")
    begin, end = decision
    if turn_mix:
        # The whole response following the list includes the tool arguments on continuing paths.
        return (1 - turn_mix) * ce.mean() + turn_mix * ce[begin:end].mean()
    extra = branch_weight - 1
    return (ce.sum() + extra * ce[begin]) / (ce.numel() + extra)
