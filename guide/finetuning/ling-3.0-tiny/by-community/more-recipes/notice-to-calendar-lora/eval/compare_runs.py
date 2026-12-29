"""在同一个 split 上对比两次 LoRA 训练（默认 val），决定是否采用新版本。

    python eval/compare_runs.py RESULTS_DIR_A RESULTS_DIR_B [--split val] [--names run2 run3]

两个目录都要先跑过 eval/evaluate.py --splits val（读取各自的 eval_summary.json 里的 lora 模式）。
判定规则（事先定好，避免看了测试集再调）：
  B 的 time_both_em 至少高 0.03，且 exact_match、negative_rejection、no_hallucination 都不低于 A 超过 0.02 → 采用 B。

run4 起可加 --date-split val_dates（140 条专考日期推算的验证集，样本多、更稳定），规则改为：
  date-split 上 time_both_em 至少高 0.05，且 split（val）上 time_both_em 不低于 A，
  且 split 上 exact_match、negative_rejection、no_hallucination 都不低于 A 超过 0.02 → 采用 B。
"""
import argparse
import json
from pathlib import Path

KEYS = ["event_f1", "negative_rejection_rate", "time_start_em", "time_end_em", "time_both_em",
        "no_hallucination_rate", "overall_field_score", "exact_match_rate"]
GUARDS = ["exact_match_rate", "negative_rejection_rate", "no_hallucination_rate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="val")
    ap.add_argument("--date-split", default=None, help="run4 规则：专考日期的验证集，如 val_dates")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    args = ap.parse_args()
    ma, mb = (json.load(open(Path(d) / "eval_summary.json", encoding="utf-8"))["modes"]["lora"]
              for d in (args.a, args.b))
    na, nb = args.names
    for split in [args.split] + ([args.date_split] if args.date_split else []):
        a, b = ma[split], mb[split]
        for name, m in ((na, a), (nb, b)):
            assert not m.get("missing_predictions"), f"{name}/{split} 缺 {m['missing_predictions']} 条预测，先跑完推理"
        print(f"{split} (n={a['n']})\n{'指标':28s}{na:>10s}{nb:>10s}{'差':>10s}")
        for k in KEYS:
            if a.get(k) is not None and b.get(k) is not None:
                print(f"{k:28s}{a[k]:10.3f}{b[k]:10.3f}{b[k] - a[k]:+10.3f}")
        print()
    ra, rb = ma[args.split], mb[args.split]
    gain = rb["time_both_em"] - ra["time_both_em"]
    worse = [k for k in GUARDS if ra.get(k) is not None and rb.get(k) is not None and rb[k] < ra[k] - 0.02]
    eps = 1e-9  # Avoid floating-point precision drift around threshold comparisons.
    if args.date_split:
        d_gain = mb[args.date_split]["time_both_em"] - ma[args.date_split]["time_both_em"]
        adopt = d_gain >= 0.05 - eps and gain >= -eps and not worse
        print(f"{args.date_split} 的 time_both_em 提升 {d_gain:+.3f}（要求 ≥ +0.050）")
    else:
        adopt = gain >= 0.03 - eps and not worse
    print(f"{args.split} 的 time_both_em 提升 {gain:+.3f}；明显变差的指标：{worse or '无'}")
    print(f"结论：{'✅ 采用 ' + nb if adopt else '❌ 不采用 ' + nb + '，保留 ' + na}")


if __name__ == "__main__":
    main()
