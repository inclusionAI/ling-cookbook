"""在同一个 split 上对比两次 LoRA 训练（默认 val），决定是否采用新版本。

    python eval/compare_runs.py RESULTS_DIR_A RESULTS_DIR_B [--split val] [--names run2 run3]

两个目录都要先跑过 eval/evaluate.py --splits val（读取各自的 eval_summary.json 里的 lora 模式）。
判定规则（事先定好，避免看了测试集再调）：
  B 的 time_both_em 至少高 0.03，且 exact_match、negative_rejection、no_hallucination 都不低于 A 超过 0.02 → 采用 B。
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
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    args = ap.parse_args()
    ra, rb = (json.load(open(Path(d) / "eval_summary.json", encoding="utf-8"))["modes"]["lora"][args.split]
              for d in (args.a, args.b))
    na, nb = args.names
    print(f"{args.split} (n={ra['n']})\n{'指标':28s}{na:>10s}{nb:>10s}{'差':>10s}")
    for k in KEYS:
        va, vb = ra.get(k), rb.get(k)
        if va is None or vb is None:
            continue
        print(f"{k:28s}{va:10.3f}{vb:10.3f}{vb - va:+10.3f}")
    gain = rb["time_both_em"] - ra["time_both_em"]
    worse = [k for k in GUARDS if ra.get(k) is not None and rb.get(k) is not None and rb[k] < ra[k] - 0.02]
    adopt = gain >= 0.03 and not worse
    print(f"\ntime_both_em 提升 {gain:+.3f}；明显变差的指标：{worse or '无'}")
    print(f"结论：{'✅ 采用 ' + nb if adopt else '❌ 不采用 ' + nb + '，保留 ' + na}")


if __name__ == "__main__":
    main()
