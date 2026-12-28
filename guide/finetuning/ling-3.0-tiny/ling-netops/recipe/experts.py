"""Frozen-expert grouped linears on Ada. Backpropagate into tokens, never into experts."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _grouped(
    x,
    w,
    out,
    ends,
    tiles,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    SWK: tl.constexpr,
    SWN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # tiles[e] is the end (exclusive) of expert e's assigned output tiles.
    row = tl.program_id(0)
    e = tl.sum((tl.load(tiles + tl.arange(0, E)) <= row).to(tl.int32), axis=0)
    if e >= E:
        return
    start = tl.load(ends + e - 1, mask=e > 0, other=0)
    end = tl.load(ends + e)
    off = tl.load(tiles + e - 1, mask=e > 0, other=0)
    m = start + (row - off) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = x + m[:, None] * K + k[None, :]
    b = w + e * K * N + k[:, None] * SWK + n[None, :] * SWN
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        lhs = tl.load(a, mask=m[:, None] < end, other=0.0)
        rhs = tl.load(b)
        acc = tl.dot(lhs, rhs, acc)
        a += BK
        b += BK * SWK
    tl.store(out + m[:, None] * N + n[None, :], acc, mask=m[:, None] < end)


def grouped(x, w, ends, tiles, bm=32):
    e, n, k = w.shape
    assert e == 128 and k == x.shape[1] and not k % 64 and not n % 64
    assert w.stride(0) == n * k and x.dtype == w.dtype == torch.bfloat16
    y = x.new_empty((len(x), n))
    _grouped[(triton.cdiv(len(x), bm) + e, n // 64)](
        x.contiguous(),
        w,
        y,
        ends,
        tiles,
        e,
        k,
        n,
        w.stride(2),
        w.stride(1),
        bm,
        64,
        64,
        num_warps=4,
        num_stages=3,
    )
    return y


def routing(counts):
    return counts.cumsum(0, dtype=torch.int32), ((counts + 31) // 32).cumsum(0, dtype=torch.int32)


class FrozenMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer, ends, tiles):
        ctx.layer = layer
        ctx.save_for_backward(ends, tiles)
        return grouped(x, layer.unpack(), ends, tiles)

    @staticmethod
    def backward(ctx, grad):
        ends, tiles = ctx.saved_tensors
        dx = grouped(grad, ctx.layer.unpack().transpose(1, 2), ends, tiles)
        return dx, None, None, None


class Weights(torch.nn.Module):
    """Group each expert bank, optionally quantizing in NF4 blocks of 64."""

    def __init__(self, w, nf4):
        super().__init__()
        self.state = None
        if nf4:
            import bitsandbytes.functional as bnb

            w, self.state = bnb.quantize_4bit(
                w.contiguous(), blocksize=64, compress_statistics=True, quant_type="nf4"
            )
        self.register_buffer("packed", w, persistent=False)

    def unpack(self):
        if self.state is None:
            return self.packed
        import bitsandbytes.functional as bnb

        return bnb.dequantize_4bit(self.packed, self.state)

    def forward(self, x, ends, tiles):
        return FrozenMM.apply(x, self, ends, tiles)


def routed(self, hidden_states):
    b, t, d = hidden_states.shape
    ids, weights, logits = self.gate(hidden_states)
    k = ids.size(1)
    flat = ids.flatten()
    counts = torch.zeros(128, device=flat.device, dtype=torch.int32)
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    ends, tiles = routing(counts)
    order = torch.argsort(flat)
    x = hidden_states.reshape(-1, d).index_select(0, order // k)
    gate, up = self.in_bank(x, ends, tiles).chunk(2, dim=-1)
    y = self.out_bank(F.silu(gate) * up, ends, tiles)
    y = torch.empty_like(y).index_copy_(0, order, y).view(-1, k, d)
    y = (y * weights.unsqueeze(-1)).sum(1).to(hidden_states.dtype)
    out = y.reshape(b, t, d) + self.shared_experts(hidden_states)
    return out, (logits.view(b, t, -1), ids.view(b, t, -1))


@torch.no_grad()
def pack(net, nf4):
    import types

    elements = 0
    for block in net.model.layers:
        m = block.mlp
        if not hasattr(m, "experts"):
            continue
        assert len(m.experts) == 128
        if any(p.requires_grad for p in m.experts.parameters()):
            raise RuntimeError("Routed expert weights must be frozen before packing")
        elements += sum(p.numel() for p in m.experts.parameters())
        m.in_bank = Weights(
            torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight]) for e in m.experts]), nf4
        )
        m.out_bank = Weights(torch.stack([e.down_proj.weight for e in m.experts]), nf4)
        m.experts = torch.nn.ModuleList()
        m.forward = types.MethodType(routed, m)
    return elements


if __name__ == "__main__":
    torch.manual_seed(192)
    for nf4 in (False, True):
        for n, k in ((1024, 1536), (1536, 512)):
            h = {"device": "cuda", "dtype": torch.bfloat16}
            bank = Weights(torch.randn(128, n, k, **h) / k**0.5, nf4)
            counts = torch.randint(0, 100, (128,), device="cuda", dtype=torch.int32)
            counts[::4] = 0
            counts[0] = 1
            counts[-1] = 0
            x = torch.randn(int(counts.sum()), k, **h).requires_grad_()
            actual = bank(x, *routing(counts))
            expected = torch.cat([F.linear(a, b) for a, b in zip(x.split(counts.tolist()), bank.unpack())])
            grad = torch.randn_like(actual)
            dx = torch.autograd.grad(actual, x, grad)[0]
            ref = torch.autograd.grad(expected, x, grad)[0]
            for got, want in [(actual, expected), (dx, ref)]:
                print(
                    nf4,
                    n,
                    torch.max(torch.abs(got - want)).item(),
                    F.cosine_similarity(got.float(), want.float()).min().item(),
                )
                torch.testing.assert_close(got, want, atol=0.03125, rtol=0.01)
