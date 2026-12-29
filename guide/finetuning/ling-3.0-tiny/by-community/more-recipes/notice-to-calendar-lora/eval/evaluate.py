"""确定性评测脚本（纯 Python，不需要 GPU）。

    python eval/evaluate.py                    # 读取 results/predictions_{mode}_{split}.jsonl
    python eval/evaluate.py --selftest         # 用构造的假预测检查指标实现

预测文件每行：{"id": ..., "raw_output": "<模型原始输出>"}，由 eval/run_inference.py 生成。
输出：results/eval_summary.json、results/comparison.png、results/bad_cases.txt
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import KEYS  # noqa: E402

MODES = ["base_zeroshot", "base_fewshot", "lora"]          # Display order
MODE_LABELS = {"base_zeroshot": "Base zero-shot", "base_fewshot": "Base 3-shot", "lora": "Fine-tuned (LoRA)"}
SPLITS = ["test", "test_real"]
TEXT_FIELDS = ("title", "location", "action_required")
NULLABLE = ("start_time", "end_time", "location", "action_required")
CATEGORIES = ["standard", "deadline", "edge", "negative"]


# ---------------- Parsing ----------------

def parse_strict(raw: str):
    """严格解析：去掉首尾空白后整体必须是 JSON 对象，且键集合与 schema 完全一致。"""
    try:
        obj = json.loads(raw.strip())
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(obj, dict) or set(obj) != set(KEYS):
        return None
    return obj


def parse_loose(raw: str):
    """宽松解析（仅作参考值）：去掉代码块和 <think>，取第一个 {...}。"""
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    s = re.sub(r"```(?:json)?", "", s)
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


# ---------------- Field scoring ----------------

def norm_text(s) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return "".join(ch for ch in s if not (ch.isspace() or unicodedata.category(ch).startswith("P")))


def char_f1(pred, gold) -> float:
    if pred is None and gold is None:
        return 1.0
    if pred is None or gold is None:
        return 0.0
    p, g = Counter(norm_text(pred)), Counter(norm_text(gold))
    if not p and not g:
        return 1.0
    overlap = sum((p & g).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def field_score(pred: dict, gold: dict, k: str) -> float:
    if k in TEXT_FIELDS:
        return char_f1(pred.get(k), gold[k])
    return float(pred.get(k) == gold[k])


# ---------------- Metrics ----------------

def safe_div(a, b):
    return round(a / b, 4) if b else None


def compute_metrics(samples):
    """samples: [(gold_record, raw_output)]。返回指标字典。"""
    n = len(samples)
    valid = loose_valid = 0
    tp = fp = fn = tn = 0
    neg_total = neg_reject = 0
    pos_total = start_em = end_em = both_em = 0
    null_total, null_ok = Counter(), Counter()
    field_sum = 0.0
    exact = 0
    for rec, raw in samples:
        gold = rec["output"]
        pred = parse_strict(raw)
        valid += pred is not None
        loose_valid += parse_loose(raw) is not None
        p_event = pred.get("is_event") if pred else None
        g_event = gold["is_event"]
        if g_event:
            tp += p_event is True
            fn += p_event is not True
        else:
            neg_total += 1
            neg_reject += p_event is False
            fp += p_event is True
            tn += p_event is False
        if g_event:
            pos_total += 1
            s_ok = bool(pred) and pred.get("start_time") == gold["start_time"]
            e_ok = bool(pred) and pred.get("end_time") == gold["end_time"]
            start_em += s_ok
            end_em += e_ok
            both_em += s_ok and e_ok
            for k in NULLABLE:
                if gold[k] is None:
                    null_total[k] += 1
                    null_ok[k] += bool(pred) and pred.get(k) is None
        if pred:
            field_sum += sum(field_score(pred, gold, k) for k in KEYS) / len(KEYS)
            exact += all(field_score(pred, gold, k) == 1.0 for k in KEYS)
    prec, rec_ = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    f1 = round(2 * prec * rec_ / (prec + rec_), 4) if prec and rec_ else 0.0
    return {
        "n": n,
        "json_valid_rate": safe_div(valid, n),
        "json_valid_rate_loose": safe_div(loose_valid, n),
        "event_accuracy": safe_div(tp + tn, n),
        "event_precision": prec, "event_recall": rec_, "event_f1": f1,
        "negative_rejection_rate": safe_div(neg_reject, neg_total),
        "time_start_em": safe_div(start_em, pos_total),
        "time_end_em": safe_div(end_em, pos_total),
        "time_both_em": safe_div(both_em, pos_total),
        "no_hallucination_rate": safe_div(sum(null_ok.values()), sum(null_total.values())),
        "no_hallucination_by_field": {k: safe_div(null_ok[k], null_total[k]) for k in NULLABLE},
        "overall_field_score": safe_div(field_sum, n),
        "exact_match_rate": safe_div(exact, n),
    }


# ---------------- I/O helpers ----------------

def load_jsonl(p: Path):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def evaluate_dir(data_dir: Path, results_dir: Path):
    summary = {"modes": {}, "notes": "time/no-hallucination 只在真值 is_event=true 的样本上计算；"
                                      "JSON 无效的样本所有字段记 0 分"}
    preds_all = {}
    for split in SPLITS:
        gold_p = data_dir / f"{split}.jsonl"
        if not gold_p.exists():
            continue
        gold = {r["id"]: r for r in load_jsonl(gold_p)}
        for mode in MODES:
            pp = results_dir / f"predictions_{mode}_{split}.jsonl"
            if not pp.exists():
                continue
            preds = {r["id"]: r.get("raw_output", "") for r in load_jsonl(pp)}
            missing = [i for i in gold if i not in preds]
            samples = [(gold[i], preds.get(i, "")) for i in gold]  # Treat missing predictions as empty invalid outputs.
            res = compute_metrics(samples)
            res["missing_predictions"] = len(missing)
            res["by_category"] = {}
            by_cat = defaultdict(list)
            for s in samples:
                by_cat[s[0].get("category", "real")].append(s)
            for cat in CATEGORIES + sorted(set(by_cat) - set(CATEGORIES)):
                if by_cat.get(cat):
                    res["by_category"][cat] = compute_metrics(by_cat[cat])
            summary["modes"].setdefault(mode, {})[split] = res
            preds_all[(mode, split)] = (gold, preds)
    return summary, preds_all


def describe_errors(pred, gold):
    if pred is None:
        return ["JSON 无效"]
    return [f"{k}: {pred.get(k)!r} ≠ {gold[k]!r}" for k in KEYS if field_score(pred, gold, k) < 1.0]


def write_bad_cases(preds_all, path: Path, n=8):
    lines = ["# Bad cases\n", "自动挑选：Base 错、微调后对的样本（修复前后对照），以及微调后仍然出错的样本。\n"]
    for split in SPLITS:
        if ("lora", split) not in preds_all:
            continue
        gold, lp = preds_all[("lora", split)]
        base_mode = next((m for m in ("base_fewshot", "base_zeroshot") if (m, split) in preds_all), None)
        bp = preds_all[(base_mode, split)][1] if base_mode else {}
        fixed, still = [], []
        for i, rec in gold.items():
            lpred, bpred = parse_strict(lp.get(i, "")), parse_strict(bp.get(i, "")) if bp else None
            l_err = describe_errors(lpred, rec["output"])
            b_err = describe_errors(bpred, rec["output"]) if bp else []
            if bp and b_err and not l_err:
                fixed.append((rec, b_err, bp.get(i, "")))
            if l_err:
                still.append((rec, l_err, lp.get(i, "")))
        for title, items in ((f"{split}：修复前后对照（{MODE_LABELS.get(base_mode, '-')} → Fine-tuned）", fixed),
                             (f"{split}：微调后仍然出错", still)):
            lines.append(f"\n## {title}（共 {len(items)} 条，列出前 {min(n, len(items))} 条）\n")
            for rec, errs, raw in items[:n]:
                lines.append(f"- **{rec['id']}** `{rec.get('subtype', '')}` 基准时间 {rec['reference_time']}\n"
                             f"  - 通知：{rec['notice_text']}\n"
                             f"  - 真值：`{json.dumps(rec['output'], ensure_ascii=False)}`\n"
                             f"  - 模型输出：`{(raw or '').strip()[:300]}`\n"
                             f"  - 差异：{'；'.join(errs)}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def plot(summary, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 未安装，跳过作图")
        return
    metrics = [("json_valid_rate", "JSON valid"), ("event_f1", "Event F1"),
               ("negative_rejection_rate", "Neg. rejection"), ("time_both_em", "Time EM"),
               ("no_hallucination_rate", "No-halluc."), ("overall_field_score", "Field score")]
    # Fixed categorical color palette.
    colors = {"base_zeroshot": "#257de0", "base_fewshot": "#f47230", "lora": "#00b894"}
    splits = [s for s in SPLITS if any(s in v for v in summary["modes"].values())]
    modes = [m for m in MODES if m in summary["modes"]]
    if not splits or not modes:
        return
    fig, axes = plt.subplots(1, len(splits), figsize=(6.4 * len(splits), 4.2), squeeze=False)
    width = 0.8 / len(modes)
    for ax, split in zip(axes[0], splits):
        for j, mode in enumerate(modes):
            res = summary["modes"][mode].get(split)
            if not res:
                continue
            vals = [res[k] or 0 for k, _ in metrics]
            xs = [i + (j - (len(modes) - 1) / 2) * width for i in range(len(metrics))]
            bars = ax.bar(xs, vals, width * 0.92, color=colors[mode], label=MODE_LABELS[mode], zorder=2)
            if mode == "lora" or len(modes) == 1:  # Annotate numeric bar labels on the fine-tuned series only to reduce clutter.
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                            va="bottom", fontsize=8, color="#191919")
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9, color="#191919")
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{split} (n={summary['modes'][modes[0]].get(split, {}).get('n', '?')})",
                     fontsize=11, color="#191919", loc="left")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors="#666666")
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left", ncol=len(modes), bbox_to_anchor=(0, 1.13))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_table(summary):
    keys = ["json_valid_rate", "event_f1", "negative_rejection_rate", "time_start_em", "time_end_em",
            "time_both_em", "no_hallucination_rate", "overall_field_score", "exact_match_rate"]
    for split in SPLITS:
        rows = [(m, summary["modes"][m][split]) for m in MODES if split in summary["modes"].get(m, {})]
        if not rows:
            continue
        print(f"\n== {split} ==")
        print(f"{'metric':26s}" + "".join(f"{MODE_LABELS[m]:>20s}" for m, _ in rows))
        for k in keys:
            print(f"{k:26s}" + "".join(f"{(r[k] if r[k] is not None else float('nan')):>20.4f}" for _, r in rows))
        print("by category (overall_field_score / time_both_em):")
        cats = rows[0][1]["by_category"]
        for c in cats:
            def fmt(v, spec):
                return format(v, spec) if v is not None else "-".rjust(5) if ">" in spec else "-".ljust(7)
            cells = "".join(f"{fmt(r['by_category'][c]['overall_field_score'], '>12.3f')}/"
                            f"{fmt(r['by_category'][c]['time_both_em'], '<7.3f')}" for _, r in rows
                            if c in r["by_category"])
            print(f"  {c:24s}{cells}")


# ---------------- Self-tests ----------------

def selftest(data_dir: Path):
    import random
    gold = load_jsonl(data_dir / "test.jsonl")
    rng = random.Random(0)
    perfect = [(g, json.dumps(g["output"], ensure_ascii=False)) for g in gold]
    m = compute_metrics(perfect)
    assert m["json_valid_rate"] == 1 and m["event_f1"] == 1 and m["time_both_em"] == 1, m
    assert m["no_hallucination_rate"] == 1 and m["overall_field_score"] == 1 and m["exact_match_rate"] == 1, m

    invalid = [(g, "好的，以下是结果：" + json.dumps(g["output"], ensure_ascii=False)) for g in gold]
    m = compute_metrics(invalid)
    assert m["json_valid_rate"] == 0 and m["json_valid_rate_loose"] == 1 and m["overall_field_score"] == 0, m

    def corrupt(o):
        o = dict(o)
        if o["is_event"]:
            if rng.random() < 0.5 and o["start_time"]:
                o["start_time"] = o["start_time"].replace(o["start_time"][8:10], "01")
            if o["location"] is None:
                o["location"] = "图书馆"
        else:
            o.update(is_event=True, title="编造的事件", event_type="other", start_time="2027-01-01")
        return o
    noisy = [(g, json.dumps(corrupt(g["output"]), ensure_ascii=False)) for g in gold]
    m = compute_metrics(noisy)
    assert m["json_valid_rate"] == 1 and m["negative_rejection_rate"] == 0, m
    assert m["no_hallucination_by_field"]["location"] == 0, m
    assert 0 < m["overall_field_score"] < 1 and m["time_start_em"] < 1, m

    assert char_f1("教三楼 201", "教三楼201") == 1.0 and char_f1(None, None) == 1.0 and char_f1("x", None) == 0.0
    assert parse_strict('{"is_event": false}') is None  # Missing required key -> invalid
    print("selftest OK")
    return perfect, noisy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--splits", nargs="+", default=None, help="默认 test test_real；验证集用 --splits val")
    args = ap.parse_args()
    if args.splits:
        global SPLITS
        SPLITS = args.splits
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    if args.selftest:
        selftest(data_dir)
        return
    results_dir.mkdir(parents=True, exist_ok=True)
    summary, preds_all = evaluate_dir(data_dir, results_dir)
    if not summary["modes"]:
        print(f"没有找到预测文件：{results_dir}/predictions_{{mode}}_{{split}}.jsonl")
        return
    (results_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(summary)
    plot(summary, results_dir / "comparison.png")
    write_bad_cases(preds_all, results_dir / "bad_cases.txt")
    print(f"\n-> {results_dir / 'eval_summary.json'}, comparison.png, bad_cases.txt")


if __name__ == "__main__":
    main()
