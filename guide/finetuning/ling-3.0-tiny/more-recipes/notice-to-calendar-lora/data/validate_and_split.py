"""第 3 步：校验、去重、控长、按类别配额裁剪，输出最终数据集与统计。

    python data/validate_and_split.py                                   # 本地：按字符数估算长度
    python data/validate_and_split.py --tokenizer inclusionAI/Ling-3.0-tiny   # Colab：精确 token 数

输出：data/{train,val,test}.jsonl、data/stats.json、data/review_test.csv（测试集人工复核表）
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import SYS_PROMPT, build_user_text, to_target  # noqa: E402
from build_skeletons import CATEGORY_TARGETS  # noqa: E402
from checks import check_record  # noqa: E402

FIELDS = ["id", "category", "subtype", "reference_time", "notice_text", "output", "source"]
# Minimum per-subtype quotas for negative examples (within the overall negative budget).
SUBTYPE_MIN = {"train": {"no_date": 15, "holiday": 15}, "val": {"no_date": 2, "holiday": 2},
               "test": {"no_date": 3, "holiday": 3}}


def load_split(raw: Path, split: str):
    sk = {json.loads(l)["id"]: json.loads(l) for l in open(raw / f"skeletons_{split}.jsonl", encoding="utf-8")}
    para = raw / f"paraphrased_{split}.jsonl"
    if para.exists():
        for l in open(para, encoding="utf-8"):
            r = json.loads(l)
            sk[r["id"]] = r  # Use paraphrased text when available; otherwise keep template text.
    return list(sk.values())


def make_length_fn(tokenizer_name, chars_per_token):
    if tokenizer_name:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

        def n_tokens(r):
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYS_PROMPT},
                 {"role": "user", "content": build_user_text(r["reference_time"], r["notice_text"])}],
                add_generation_prompt=True, enable_thinking=False, tokenize=False)
            return len(tok(prompt + to_target(r["output"]) + "<|role_end|>", add_special_tokens=False).input_ids)
        return n_tokens, "tokenizer"

    def est(r):
        s = SYS_PROMPT + build_user_text(r["reference_time"], r["notice_text"]) + to_target(r["output"])
        return int(len(s) / chars_per_token) + 20
    return est, f"estimate({chars_per_token} chars/token)"


def ngrams(s, n=5):
    s = "".join(s.split())
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(HERE / "raw"))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--chars-per-token", type=float, default=2.2, help="无 tokenizer 时的粗估系数（按 Day 1 实测 327 token 样本反推约 2.25）")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--near-dup", type=float, default=0.8)
    args = ap.parse_args()
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    n_tokens, len_mode = make_length_fn(args.tokenizer, args.chars_per_token)

    stats = {"length_mode": len_mode, "max_tokens": args.max_tokens, "splits": {}}
    kept = {}
    for split in ["test", "val", "train"]:  # Lock test split first and remove near-duplicates from the training split.
        recs = load_split(raw, split)
        drop = Counter()
        good = []
        seen_text = set()
        for r in recs:
            if check_record(r):
                drop["check_failed"] += 1
                continue
            if r["notice_text"] in seen_text:
                drop["exact_dup"] += 1
                continue
            r["n_tokens"] = n_tokens(r)
            if r["n_tokens"] > args.max_tokens:
                drop["too_long"] += 1
                continue
            seen_text.add(r["notice_text"])
            good.append(r)

        if split != "test":
            ref_grams = [ngrams(x["notice_text"]) for s in ("test", "val") if s in kept for x in kept[s]]
            filtered = []
            for r in good:
                g = ngrams(r["notice_text"])
                if any(jaccard(g, h) >= args.near_dup for h in ref_grams):
                    drop["near_dup_with_eval"] += 1
                else:
                    filtered.append(r)
            good = filtered

        rng = random.Random(split)
        final = []
        shortage = {}
        for cat, target in CATEGORY_TARGETS[split].items():
            pool = [r for r in good if r["category"] == cat]
            rng.shuffle(pool)
            pool.sort(key=lambda r: r.get("source") != "llm")  # Prefer paraphrased examples over raw templates.
            picked = []
            for sub, k in (SUBTYPE_MIN[split].items() if cat == "negative" else []):  # Satisfy minimum negative subtype quotas first.
                cand = [r for r in pool if r["subtype"] == sub][:k]
                picked += cand
                if len(cand) < k:
                    shortage[sub] = k - len(cand)
            ids = {r["id"] for r in picked}
            picked += [r for r in pool if r["id"] not in ids][: max(0, target - len(picked))]
            final += picked
            if len(picked) < target:
                shortage[cat] = target - len(picked)
        final.sort(key=lambda r: r["id"])
        kept[split] = final

        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in final:
                f.write(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n")

        lens = sorted(r["n_tokens"] for r in final) or [0]
        refs = sorted(r["reference_time"][:10] for r in final) or ["-"]
        stats["splits"][split] = {
            "count": len(final),
            "category": dict(Counter(r["category"] for r in final)),
            "subtype": dict(Counter(r["subtype"] for r in final)),
            "event_type": dict(Counter(str(r["output"]["event_type"]) for r in final)),
            "source": dict(Counter(r.get("source") for r in final)),
            "dropped": dict(drop),
            "shortage": shortage,
            "tokens": {"min": lens[0], "p50": lens[len(lens) // 2], "p95": lens[int(len(lens) * 0.95)], "max": lens[-1]},
            "reference_date_range": [refs[0], refs[-1]],
        }
        print(f"{split}: {len(final)} kept | dropped {dict(drop)} | shortage {shortage} | "
              f"tokens p50={stats['splits'][split]['tokens']['p50']} max={lens[-1]} ({len_mode})")

    json.dump(stats, open(out / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # Preserve existing human review notes when ID and notice text remain unchanged.
    review = out / "review_test.csv"
    prev = {}
    if review.exists():
        import shutil
        from datetime import datetime
        shutil.copy(review, out / f"review_test.bak-{datetime.now():%Y%m%d-%H%M%S}.csv")
        with open(review, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            if len(row) >= 14 and (row[12].strip() or row[13].strip()):
                prev[(row[0], row[4])] = (row[12], row[13])
    with open(review, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "subtype", "reference_time", "notice_text", "is_event", "title", "event_type",
                    "start_time", "end_time", "location", "action_required", "人工结论(ok/fix)", "备注"])
        for r in kept["test"]:
            o = r["output"]
            w.writerow([r["id"], r["category"], r["subtype"], r["reference_time"], r["notice_text"]] +
                       [o[k] for k in ["is_event", "title", "event_type", "start_time", "end_time",
                                       "location", "action_required"]] + list(prev.get((r["id"], r["notice_text"]), ("", ""))))
    kept_marks = sum((r["id"], r["notice_text"]) in prev for r in kept["test"])
    print(f"review sheet: kept {kept_marks}/{len(prev)} existing marks (backup saved)")
    print(f"stats -> {out / 'stats.json'}; review sheet -> {out / 'review_test.csv'}")


if __name__ == "__main__":
    main()
