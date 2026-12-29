"""加载 Ling-3.0-tiny，保证 MLA 层的注意力是因果的（训练、评测、预检共用）。

为什么需要这个文件（Day 4 第一次训练踩的坑）：
- 模型的 MLA 层（第 3/7/11/15/19/23 层）只调用 eager_attention_forward，因果性完全靠传入的 4D mask；
  代码里虽然写了 is_causal=True，但从来没有读它。
- 默认的 sdpa 实现里，BailingMoeV3Model.forward 调用 _prepare_4d_causal_attention_mask_for_sdpa。
  当 attention_mask 全 1 或为 None 时，这个函数返回 None（它以为 SDPA 会自己用 is_causal），
  结果 MLA 层收到 None，变成**双向注意力**，能看到后面的 token。
  flash_attention_2 分支同样会把全 1 的 mask 变成 None。
- 后果：teacher forcing 训练时模型直接“偷看”下一个 token，loss 几步就到 1e-5；
  一到逐 token 生成就没有未来可看，输出变成复读前面字段的值。
  推理时 prompt 的 prefill 也是双向的（base 结果同样受影响）。
- 以前看到的“mask 含 0 时批处理结果被污染”其实是反过来的：含 0 的 mask 会走到构造因果 mask 的路径，
  全 1 的反而是双向的，所以两种情况输出不一样。
- 修复：用 attn_implementation="eager" 加载。这时会走 _prepare_4d_causal_attention_mask，
  它总是构造因果 4D mask（并叠加 padding）。MLA 本来就只用 eager 计算，速度和显存基本不变。
  KDA 线性注意力层本身是递推的，不受影响。
"""
MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"


def load_base_model(attn_implementation="eager"):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True,
        revision=REVISION, attn_implementation=attn_implementation)
    print(f"attn_implementation = {model.config._attn_implementation}")
    return model


def _perturb(ids, cut, k=7):
    import torch
    ids2 = ids.clone()
    ids2[:, cut:] = torch.roll(ids[:, cut:], shifts=1, dims=1) + k  # Perturb suffix token for causality check
    return ids2


def _compare(a, b, cut):
    """a, b: [cut, vocab] 两次前向在前 cut 个位置的 logits。"""
    import torch.nn.functional as F
    d = (a - b).abs().amax(-1)
    kl = F.kl_div(F.log_softmax(b, -1), F.log_softmax(a, -1), log_target=True, reduction="none").sum(-1)
    far = max(cut - 64, 0)
    return {
        "max_abs": d.max().item(), "worst_pos": int(d.argmax().item()), "cut": cut,
        "far_max": d[:far].max().item() if far > 0 else float("nan"), "near_max": d[far:].max().item(),
        "mean_kl": kl.mean().item(), "max_kl": kl.max().item(),
        "argmax_agree": (a.argmax(-1) == b.argmax(-1)).float().mean().item(),
    }


def _fwd(model, ids):
    import torch
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float()
    if was_training:
        model.train()
    return out


def causality_stats(model, input_ids, cut=None):
    """把位置 cut 之后的 token 全部换掉，比较 cut 之前各位置的输出（bs=1）。

    因果模型里，前 cut 个位置的输出在数学上与后面无关，但 MoE / KDA 的 bf16 内核会因为
    “同一次前向里有哪些别的 token”而改变分块和舍入顺序，所以不会是 0。要和 noise_floor_stats 对比。
    """
    ids = input_ids if input_ids.dim() == 2 else input_ids[None]
    cut = cut or ids.shape[1] // 2
    a = _fwd(model, ids)[0, :cut]
    b = _fwd(model, _perturb(ids, cut))[0, :cut]
    return _compare(a, b, cut)


def noise_floor_stats(model, input_ids, cut=None):
    """噪声基准：同一条序列，分别和两条不同的“同伴”序列拼成 batch=2，比较这条序列自己的输出。

    这条序列的输入完全没变，差异只可能来自数值噪声（MoE 专家负载变化导致的 bf16 舍入差异）。
    “替换后半段”的差异如果与它同一量级，就说明没有信息从未来流到过去。
    """
    import torch
    ids = input_ids if input_ids.dim() == 2 else input_ids[None]
    cut = cut or ids.shape[1] // 2
    c1 = _perturb(ids, 0, k=11)
    c2 = _perturb(ids, 0, k=23)
    a = _fwd(model, torch.cat([ids, c1]))[0, :cut]
    b = _fwd(model, torch.cat([ids, c2]))[0, :cut]
    return _compare(a, b, cut)


def layer_profile(model, input_ids, cut=None):
    """逐层看“替换后半段 token”后，前 cut 个位置的隐藏状态相对变化，定位差异从哪一层开始出现。"""
    import torch
    ids = input_ids if input_ids.dim() == 2 else input_ids[None]
    cut = cut or ids.shape[1] // 2
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    layers = base.model.layers
    store = {}

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            store.setdefault(i, []).append(h[0, :cut].float().cpu())
        return f

    hs = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    try:
        _fwd(model, ids)
        _fwd(model, _perturb(ids, cut))
    finally:
        for h in hs:
            h.remove()
    rows = []
    for i, layer in enumerate(layers):
        h1, h2 = store[i]
        attn = type(getattr(layer, "attention", None)).__name__
        mlp = type(getattr(layer, "mlp", None)).__name__
        rows.append((i, attn, mlp, ((h1 - h2).abs().max() / h1.abs().max()).item()))
    return rows


def fmt_stats(s):
    return (f"argmax一致率={s['argmax_agree']:.3f}  平均KL={s['mean_kl']:.2e}  最大KL={s['max_kl']:.2e}  "
            f"最大logit差={s['max_abs']:.3g}(位置{s['worst_pos']}/{s['cut']})  "
            f"远处(>64)={s['far_max']:.3g}  近处(≤64)={s['near_max']:.3g}")


def is_causal(s_future, s_noise):
    """未来扰动造成的差异不超过噪声基准的 3 倍（再加一点余量）。"""
    return s_future["mean_kl"] <= 3 * s_noise["mean_kl"] + 2e-3


def assert_causal(model, input_ids=None):
    import torch
    if input_ids is None:  # Random token IDs with length > 64 to exercise the KDA chunk kernel.
        g = torch.Generator().manual_seed(0)
        input_ids = torch.randint(1000, 50000, (1, 200), generator=g).to(model.device)
    s_f = causality_stats(model, input_ids)
    s_n = noise_floor_stats(model, input_ids)
    print("因果自检  替换未来: " + fmt_stats(s_f))
    print("          噪声基准: " + fmt_stats(s_n))
    assert is_causal(s_f, s_n), "模型能看到未来 token（注意力不是因果的）！检查 attn_implementation 是否为 eager。"
    return s_f, s_n
