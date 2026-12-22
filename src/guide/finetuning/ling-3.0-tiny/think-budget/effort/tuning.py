"""Ling value head and parameter-efficient adaptation of the last transformer block."""

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from backbone import PREFIX
from observe import ARMS, P, digest, strategy
from policy import RECIPES

N = len(ARMS)
TARGETS = {
    "attention": [
        "attention." + x
        for x in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense")
    ],
    "shared": ["mlp.shared_experts." + x for x in ("gate_proj", "up_proj", "down_proj")],
}


def adapt(net, recipe):
    if recipe not in RECIPES:
        raise ValueError(recipe)
    if recipe == "head":
        return net
    modules = [
        "model.layers.23." + m
        for group, names in TARGETS.items()
        if recipe in (group, "joint")
        for m in names
    ]
    net = get_peft_model(
        net, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=modules, bias="none")
    )
    actual = [k for k, v in net.named_parameters() if v.requires_grad]
    if len(actual) != 2 * len(modules) or any("lora_" not in k for k in actual):
        raise RuntimeError(f"Unexpected trainable tensors: {actual}")
    return net


def last_block(core, features):
    # Right padding is invisible to each real token under a causal mask.
    z = pad_sequence([x[0] for x in features], batch_first=True).cuda()
    pos = torch.arange(z.size(1), device=z.device)[None]
    mask = z.new_full((1, 1, z.size(1), z.size(1)), torch.finfo(z.dtype).min).triu(1)
    block = core.layers[-1]
    att = block.attention(
        hidden_states=block.input_layernorm(z),
        attention_mask=mask,
        position_ids=pos,
        position_embeddings=core.rotary_emb(z, pos),
        use_cache=False,
    )[0]
    # The MoE and RMSNorm below act independently on each token.
    last = (att + z)[torch.arange(len(features)), [len(x[0]) - 1 for x in features]][:, None]
    update = block.mlp(block.post_attention_layernorm(last))[0]
    return core.norm(last + update).squeeze(1).float()


class ValueHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("token_mean", torch.zeros(N))
        self.register_buffer("token_std", torch.ones(N))
        self.register_buffer("caps", torch.tensor([strategy(a)["max_tokens"] for a in ARMS]))
        self.linear = nn.Linear(dim, 2 * N)
        self.drop = nn.Dropout(0.15)

    @torch.no_grad()
    def initialize(self, features, ok, counts):
        self.center.copy_(features.mean(0))
        std = features.std(0)
        self.scale.copy_(std.clamp_min(std.median() * 0.5).clamp_min(1e-5))
        self.token_mean.copy_(counts.mean(0))
        self.token_std.copy_(counts.std(0).clamp_min(10))
        self.linear.weight.zero_()
        self.linear.bias.zero_()
        self.linear.bias[:N].copy_(torch.logit(ok.mean(0).clamp(0.01, 0.99)))

    def forward(self, hidden):
        x = ((hidden.float() - self.center) / self.scale).clamp(-5, 5)
        return self.linear(self.drop(x)).chunk(2, dim=-1)

    def predict(self, hidden):
        logits, costs = self(hidden)
        tokens = (costs * self.token_std + self.token_mean).clamp_min(1).minimum(self.caps)
        return logits.sigmoid(), tokens


def save_bundle(path, net, head, info):
    path.mkdir(parents=True, exist_ok=True)
    if info["recipe"] != "head":
        net.peft_config["default"].base_model_name_or_path = P["router"]
        net.save_pretrained(path, save_embedding_layers=False)
        # Always pass the instantiated base model to PEFT. Dynamic module paths
        # depend on the local checkpoint directory and are not portable.
        cfg = path / "adapter_config.json"
        exported = json.loads(cfg.read_text())
        exported["auto_mapping"] = None
        cfg.write_text(json.dumps(exported, indent=2) + "\n")
        (path / "README.md").write_text(
            "# Ling ThinkBudget\n\nLoad the adapter and value head together with route.py.\n"
        )
    save_file(head.state_dict(), str(path / "value.safetensors"))
    metadata = dict(info, protocol=P, template=digest(PREFIX.encode()))
    (path / "bundle.json").write_text(json.dumps(metadata, indent=2) + "\n")


def restore(path, net):
    path = Path(path)
    info = json.loads((path / "bundle.json").read_text())
    if info["protocol"] != P or info["template"] != digest(PREFIX.encode()):
        raise ValueError("Bundle and inference protocol disagree")
    if info["recipe"] != "head":
        net = PeftModel.from_pretrained(net, path).get_base_model()
    head = ValueHead(net.config.hidden_size)
    head.load_state_dict(load_file(str(path / "value.safetensors")))
    return net.eval(), head.cuda().eval(), info
