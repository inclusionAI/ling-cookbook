"""Greedy generation without teacher-forcing, candidate lists, argument filling or token correction."""

import torch
from transformers import DynamicCache, DynamicLayer


class StaticStepCache(DynamicCache):
    def __init__(self, prompt, capacity):
        super().__init__()
        self.width = capacity
        self.index = torch.zeros(1, dtype=torch.long, device="cuda")
        self.layers = []
        self.recurrent = {}
        for i, src in enumerate(prompt.layers):
            layer = DynamicLayer()
            if isinstance(src.values, tuple):
                layer.keys = torch.zeros_like(src.keys)
                layer.values = tuple(torch.zeros_like(x) for x in src.values)
                self.recurrent[i] = (layer.keys, layer.values)
            else:
                k, v = src.keys, src.values
                layer.keys = k.new_zeros((*k.shape[:2], capacity, k.size(-1)))
                layer.values = v.new_zeros((*v.shape[:2], capacity, v.size(-1)))
            self.layers.append(layer)

    def get_seq_length(self, layer_idx=0):
        # The causal mask spans the whole static allocation. Explicit position_ids handle the live index.
        return self.width - 1

    def update(self, k, v, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        layer.keys.index_copy_(2, self.index, k)
        layer.values.index_copy_(2, self.index, v)
        return layer.keys, layer.values

    def commit(self):
        for i, (keys, values) in self.recurrent.items():
            layer = self.layers[i]
            keys.copy_(layer.keys)
            for old, new in zip(values, layer.values, strict=True):
                old.copy_(new)
            layer.keys = keys
            layer.values = values

    def reset(self, prompt, width):
        self.index.fill_(width)
        for i, (src, dst) in enumerate(zip(prompt.layers, self.layers, strict=True)):
            if i in self.recurrent:
                dst.keys.copy_(src.keys)
                for old, new in zip(dst.values, src.values, strict=True):
                    old.copy_(new)
            else:
                dst.keys[:, :, :width, :].copy_(src.keys)
                dst.values[:, :, :width, :].copy_(src.values)


class Decoder:
    def __init__(self, net, batch, capacity=4096):
        self.net = net
        self.batch = batch
        self.capacity = capacity
        self.graph = None

    def _step(self):
        self.mask.index_fill_(1, self.cache.index, 1)
        self.pos.add_(1)
        out = self.net.model(
            input_ids=self.token,
            attention_mask=self.mask,
            position_ids=self.pos,
            cache_position=self.cache.index,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
        )
        self.cache.commit()
        self.cache.index.add_(1)
        return self.net.lm_head(out.last_hidden_state[:, -1])

    def begin(self, prompt, mask, pos):
        width = mask.shape[1]
        if self.graph is None:
            self.cache = StaticStepCache(prompt, self.capacity)
            self.mask = mask.new_zeros(self.batch, self.capacity)
            self.pos = torch.zeros_like(pos).contiguous()
            self.token = torch.zeros_like(pos).contiguous()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits = self._step()
        self.pos.copy_(pos)
        self.mask.zero_()
        self.mask[:, :width].copy_(mask)
        self.cache.reset(prompt, width)

    def advance(self, token):
        self.token.copy_(token.view(-1, 1))
        self.graph.replay()
        return self.logits


def prefill(net, sequences):
    width = ((max(map(len, sequences)) + 63) // 64) * 64
    padded = [[0] * (width - len(s)) + s for s in sequences]
    ids = torch.tensor(padded, device="cuda")
    mask = (
        torch.arange(width, device="cuda")[None, :]
        >= width - torch.tensor([len(s) for s in sequences], device="cuda")[:, None]
    )
    # The pinned KDA implementation discards its 2D padding mask. Propagate literal zero vectors.
    embeddings = net.model.word_embeddings(ids).masked_fill(~mask[:, :, None], 0)
    pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
    out = net.model(
        inputs_embeds=embeddings,
        attention_mask=mask.long(),
        position_ids=pos,
        cache_position=torch.arange(width, device="cuda"),
        use_cache=True,
        return_dict=True,
    )
    return net.lm_head(out.last_hidden_state[:, -1]), out.past_key_values, mask.long(), pos[:, -1:]


@torch.inference_mode()
def advance(net, next_id, cache, mask, pos):
    width = mask.size(1)
    mask = torch.cat((mask, torch.ones_like(pos)), dim=1)
    pos = pos + 1
    out = net.model(
        input_ids=next_id.view(-1, 1),
        attention_mask=mask,
        position_ids=pos,
        cache_position=torch.arange(width, width + 1, device="cuda"),
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
    )
    return net.lm_head(out.last_hidden_state[:, -1]), out.past_key_values, mask, pos


@torch.inference_mode()
def aligned_start(net, seqs):
    """Measure the next token at the last real position in a right-padded causal pass."""
    width = 64 * ((max(map(len, seqs)) + 63) // 64 + 1)
    padded = [s + [0] * (width - len(s)) for s in seqs]
    ids = torch.tensor(padded, device="cuda")
    last = torch.tensor([len(s) - 1 for s in seqs], device="cuda")
    h = net.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    return net.lm_head(h[torch.arange(len(seqs), device="cuda"), last])


@torch.inference_mode()
def generate(net, tok, seqs, limit=96, decoder=None, right_pad_first=False):
    eos = tok.convert_tokens_to_ids("<|role_end|>")
    initial = aligned_start(net, seqs) if right_pad_first else None
    logits, cache, mask, pos = prefill(net, seqs)
    # Keep padding out of the recurrent cache. Decode the rest with the usual cache and layout.
    if initial is not None:
        logits = initial
    fast = decoder is not None and decoder.batch == len(seqs) and mask.size(1) + limit < decoder.capacity
    if fast:
        decoder.begin(cache, mask, pos)
        del cache
    finished = torch.zeros(len(seqs), device="cuda", dtype=torch.bool)
    all_tokens = []
    for i in range(limit):
        token = logits.argmax(-1)
        all_tokens.append(token)
        finished |= token.eq(eos)
        if i % 4 == 3 and bool(finished.all()):
            break
        if i != limit - 1:
            if fast:
                logits = decoder.advance(token)
            else:
                logits, cache, mask, pos = advance(net, token, cache, mask, pos)
    output = []
    for ids in torch.stack(all_tokens, 1).tolist():
        end = ids.index(eos) if eos in ids else None
        output.append(
            (
                tok.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False),
                end is not None,
            )
        )
    return output


@torch.inference_mode()
def cache_probe(net, tok):
    # Compare incremental decoding against recomputing the unpadded prefix.
    seq = tok.encode("网络诊断。光路和会话需要分别检查。" * 10, add_special_tokens=False)
    expanded = seq + seq[:37]
    a, cache, mask, pos = prefill(net, [seq, expanded])
    b, *_ = prefill(net, [seq])
    nxt = a.argmax(-1)
    c, *_ = advance(net, nxt, cache, mask, pos)
    d, *_ = prefill(net, [seq + [int(nxt[0])]])

    def cosine(x, y):
        return float(torch.nn.functional.cosine_similarity(x[0].float(), y[0].float(), dim=0))

    return {
        "padding_cosine": cosine(a, b),
        "cache_cosine": cosine(c, d),
        "same_top1": [bool(a[0].argmax() == b[0].argmax()), bool(c[0].argmax() == d[0].argmax())],
    }
