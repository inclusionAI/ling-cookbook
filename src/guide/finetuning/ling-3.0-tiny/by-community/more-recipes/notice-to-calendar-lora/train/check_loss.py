"""训练前预检：① 注意力是否因果；② 模型返回的 loss 是否是“错位一位”的下一个 token 预测。

    python train/check_loss.py

只做前向（no_grad），不训练。
① 用 eager 加载，把序列后半段 token 换掉，前半段的预测应当不变（argmax 一致率 ≈1、KL ≈0；
   最大 logit 差只作参考，bf16 数值抖动会让它到 2–3）。
   再临时切到 sdpa 分支对照一次：这个模型在 sdpa 下全 1 mask 会变成双向注意力，指标会明显更差。
② main_shifted ≈ 模型 loss（扣除 MTP 部分后）→ labels 在内部错位，训练目标正确。
同时打印目标里 CE 最高的几个 token，看 Base 是在哪些位置拿不准的（预期是日期/钟点）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
import train_lora as T  # noqa: E402
from model_utils import (causality_stats, fmt_stats, is_causal, layer_profile,  # noqa: E402
                         load_base_model, noise_floor_stats)


def main():
    import torch
    import torch.nn.functional as F

    tok = T.load_tokenizer()
    model = load_base_model("eager")
    model.eval()
    cfg = model.config
    n_mtp = getattr(cfg, "num_nextn_predict_layers", None)
    mtp_w = getattr(cfg, "mtp_loss_scaling_factor", None)
    print(f"config: num_nextn_predict_layers={n_mtp}  mtp_loss_scaling_factor={mtp_w}")

    recs = T.load_jsonl(ROOT / "data" / "train.jsonl")
    pick = []
    for cond in [lambda r: r["subtype"] == "standard", lambda r: r["subtype"] == "cross_week",
                 lambda r: r["subtype"] == "duration", lambda r: r["category"] == "negative"]:
        pick.append(next(r for r in recs if cond(r) and r not in pick))

    # 1. Causal mask integrity check
    print("\n① 因果自检（替换后半段 token，比较前半段输出）")
    inner = model.model
    saved = inner._use_sdpa
    ok = True
    for r in pick[:2]:
        ids0 = torch.tensor([T.encode(r, tok)["input_ids"]], device="cuda")
        s_e = causality_stats(model, ids0)
        s_n = noise_floor_stats(model, ids0)
        inner._use_sdpa = True
        s_s = causality_stats(model, ids0)
        inner._use_sdpa = saved
        good = is_causal(s_e, s_n)
        print(f"  {r['id']} (长度 {ids0.shape[1]})")
        print(f"   噪声基准(输入不变,只换batch同伴): {fmt_stats(s_n)}")
        print(f"   eager 替换未来             : {fmt_stats(s_e)}  -> {'与噪声同量级 ✅' if good else '超出噪声 ❌'}")
        print(f"   sdpa  替换未来（对照）      : {fmt_stats(s_s)}")
        ok = ok and good
    print("\n  逐层：替换未来后，前半段隐藏状态的相对变化（eager | sdpa）")
    prof_e = layer_profile(model, ids0)
    inner._use_sdpa = True
    prof_s = layer_profile(model, ids0)
    inner._use_sdpa = saved
    for (i, attn, mlp, re_), (_, _, _, rs) in zip(prof_e, prof_s):
        print(f"   层{i:2d} {attn:>28} {mlp:>22}  eager={re_:.2e}  sdpa={rs:.2e}")

    # 2. Token shift loss alignment check
    print("\n② loss 检查（eager）")
    for r in pick:
        f = T.encode(r, tok)
        ids = torch.tensor([f["input_ids"]], device="cuda")
        lab = torch.tensor([f["labels"]], device="cuda")
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab)
        logits = out.logits.float()
        mask_s = lab[0, 1:] != -100
        ce_s = F.cross_entropy(logits[0, :-1][mask_s], lab[0, 1:][mask_s], reduction="none")
        mtp = getattr(out, "mtp_loss", None)
        mtp_sum = float(sum(x.float() for x in mtp)) if mtp else 0.0
        main_from_model = out.loss.item() - (mtp_w or 0) * mtp_sum if mtp else out.loss.item()
        print(f"\n{r['id']} [{r['subtype']}]  target tokens={int(mask_s.sum())}")
        print(f"  model loss={out.loss.item():.4f}  -> 主 loss≈{main_from_model:.4f}   手算错位 CE={ce_s.mean().item():.4f}")
        if abs(main_from_model - ce_s.mean().item()) > 0.02 * max(1.0, ce_s.mean().item()) + 0.005:
            ok = False
            print("  ⚠️ 模型 loss 与“错位”手算不一致")
        tgt = lab[0, 1:][mask_s]
        top = torch.topk(ce_s, k=min(5, len(ce_s)))
        pred = logits[0, :-1][mask_s].argmax(-1)
        print("  CE 最高的 token：" + "  ".join(
            f"{tok.decode([tgt[i].item()])!r}(预测{tok.decode([pred[i].item()])!r}, {ce_s[i].item():.2f})"
            for i in top.indices.tolist()))
    print("\n✅ 注意力因果、loss 错位正确，可以开始训练" if ok else "\n❌ 预检没通过：先别训练，把输出发给我")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
