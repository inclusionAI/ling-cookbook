"""错误分类：按字段和子类型统计 Base / LoRA 的错误，并给出样例 id。

    python eval/analyze_errors.py . results
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

proj, res = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(proj / "eval"))
sys.path.insert(0, str(proj))
from evaluate import parse_loose  # noqa: E402

K = ["is_event", "title", "event_type", "start_time", "end_time", "location", "action_required"]


def day_diff(a, b):
    try:
        da = datetime.fromisoformat(a[:10]); db = datetime.fromisoformat(b[:10])
        return (da - db).days
    except Exception:
        return None


for split in ["test", "test_real"]:
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(proj / "data" / f"{split}.jsonl", encoding="utf-8")}
    for mode in [m for m in ["base_zeroshot", "base_fewshot", "lora"] if (res / f"predictions_{m}_{split}.jsonl").exists()]:
        preds = {json.loads(l)["id"]: json.loads(l) for l in open(res / f"predictions_{mode}_{split}.jsonl", encoding="utf-8")}
        print(f"\n######## {mode} / {split}")
        err = Counter(); by_sub = defaultdict(Counter); ex = defaultdict(list)
        etype = Counter(); ddiff = Counter(); gen = [0]
        missing = [i for i in gold if i not in preds]
        if missing:  # When run with --limit, analyze the subset of completed predictions.
            print(f"  ⚠️ 缺少 {len(missing)} 条预测，只分析已有的 {len(gold) - len(missing)} 条")
        for i, g in gold.items():
            if i in missing:
                continue
            p = parse_loose(preds[i]["raw_output"]) or {}
            go = g["output"]; sub = g["subtype"]
            gen.append(preds[i].get("gen_tokens", 0))
            if go["is_event"] != p.get("is_event"):
                key = "neg→event" if not go["is_event"] else "event→neg"
                err[key] += 1; by_sub[sub][key] += 1; ex[key].append(i)
                continue
            if not go["is_event"]:
                continue
            if p.get("event_type") != go["event_type"]:
                etype[(go["event_type"], p.get("event_type"))] += 1
            for k in ["start_time", "end_time"]:
                gv, pv = go[k], p.get(k)
                if gv == pv:
                    continue
                if gv is None:
                    t = f"{k}:编造(应为null)"
                elif pv is None:
                    t = f"{k}:漏掉"
                elif gv[:10] == (pv or "")[:10]:
                    t = f"{k}:日期对、钟点/精度错"
                else:
                    t = f"{k}:日期错"
                    d = day_diff(pv, gv)
                    if k == "start_time" or go["start_time"] is None:
                        ddiff[d] += 1
                err[t] += 1; by_sub[sub][t] += 1; ex[t].append(i)
            for k in ["location", "action_required"]:
                if go[k] is None and p.get(k) is not None:
                    err[f"{k}:编造"] += 1; by_sub[sub][f"{k}:编造"] += 1; ex[f"{k}:编造"].append(i)
                elif go[k] is not None and p.get(k) is None:
                    err[f"{k}:漏掉"] += 1; by_sub[sub][f"{k}:漏掉"] += 1
        for k, v in err.most_common():
            print(f"  {v:3d}  {k}   e.g. {ex[k][:4]}")
        print("  event_type 混淆:", etype.most_common(6))
        print("  日期偏差(天, 预测-真值):", sorted(ddiff.items(), key=lambda x: -x[1])[:8])
        print("  gen_tokens max:", max(gen))
        if split == "test":
            print("  按子类型:")
            for sub, c in sorted(by_sub.items(), key=lambda x: -sum(x[1].values())):
                print(f"    {sub:16s} {dict(c.most_common(4))}")
