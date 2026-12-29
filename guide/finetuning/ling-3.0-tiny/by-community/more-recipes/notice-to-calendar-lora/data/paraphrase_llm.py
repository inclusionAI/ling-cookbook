"""第 2 步（可选但推荐）：调用 OpenAI 兼容接口，把骨架改写成风格多样的通知文本。

    （无需额外依赖，只用 Python 标准库）
    export LLM_BASE_URL=...  LLM_API_KEY=...  LLM_MODEL=...   # 例如 Ling-3.0-flash 的服务地址
    python data/paraphrase_llm.py --split train --workers 8

- 改写结果必须通过 checks.check_record（facts 逐字出现、没有额外的时间/地点），最多重试 3 次；
  仍失败则保留模板文本（source=template），保证真值永远正确。
- 支持断点续跑：已写入输出文件的 id 会跳过。
- train/val 与 test 使用互不重叠的风格池。
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from checks import check_record

STYLES = {
    "A": ["微信班级群里班长的口语化通知", "辅导员发的正式通知", "教务处公告的简短摘录", "社团负责人发的活泼通知，可带 emoji",
          "学生会干事转发的通知", "宿舍群里室友顺手转告的消息"],
    "B": ["导师在课题组群里发的消息", "学院官网通知的摘要", "QQ 群里带 @全体成员 的通知", "公众号推文里的活动预告段落",
          "年级群里学委的提醒"],
}

RULES = """硬性要求：
1. 「必须原样出现」中的每个片段都要一字不差地出现在正文里，不能改写、拆开、换同义词或改数字写法。
2. 除这些片段外，不要再写任何日期、星期、钟点、“上午/下午/晚上/今天/明天”之类的时间词，也不要写任何其他地点。
3. 不要添加要素里没有的要求、提醒、安排或联系方式。要素里没有「要求」时，全文不要出现任何让大家做事的话（例如“准时参加”“提前到场”“做好准备”“记得报名”“欢迎参加”都不要写）；有「要求」时，只自然地写那一条，不要再加别的。
4. 不要照抄本说明里的字眼（如“要素”“要求”“必须原样出现”），不要用「」括起事件名。
5. 只输出通知正文，不要标题、解释或引号。"""

# Sample diverse openings/closings per call to avoid repetitive greeting boilerplate.
OPENINGS = ["直接从事件说起，不要称呼语", "用“同学们”开头", "用“@全体成员”开头", "用一句与日程无关的闲话开头",
            "用“通知：”开头", "用“各位”开头", "用“大家好”开头", "用“【提醒】”开头"]
ENDINGS = ["不要结尾客套话", "不要结尾客套话", "结尾加一个表情", "结尾说一句与日程无关的闲话", "结尾用“谢谢”"]
LENGTHS = ["20–50 字，简短", "40–90 字", "80–150 字，可以啰嗦一点"]


def describe(rec) -> str:
    s, sub = rec["slots"], rec["subtype"]
    if sub == "chitchat":
        return f"写一条与任何日程安排都无关的群聊闲聊消息，可参考这个意思：{s['topic']}。不要出现任何时间、日期或地点。"
    if sub == "news":
        return f"写一条转发新闻/资讯的群消息，可参考：{s['topic']}。不要包含任何需要参加的活动安排，不要出现时间、日期或地点。"
    if sub == "cancel":
        return f"通知大家：原定 {s['when']} 的「{s['title']}」已经取消，不再举行。"
    if sub == "past_recap":
        return f"回顾一下 {s['past']} 已经结束的「{s['title']}」（例如感谢参与、分享照片），不要提出新的安排。"
    if sub == "no_date":
        return (f"写一条群通知，可参考这个意思：{s['topic']}。只能说“尽快”“抽空”“近期”这类模糊说法，"
                f"不要出现任何日期、星期、钟点或“今天/明天/本周”，也不要安排需要参加的活动。")
    if sub == "holiday":
        return (f"写一条放假通知：{s['fest']}放假，时间 {s['when']}，共 {s['days']} 天。可以提醒注意安全、"
                f"离校报备之类，但不要安排任何需要参加的活动、会议或补课时间，也不要写其他日期或钟点。")
    lines = [f"事件：{s['title']}"]
    if s.get("old_when"):
        lines.append(f"时间变更：原定 {s['old_when']}，改为 {s['when']}（要表达清楚是改期）")
    elif s.get("deadline"):
        if rec["subtype"] == "deadline_date_only":
            lines.append(f"截止日期：{s['when']}（必须写成“{s['when']}截止”这类说法，不要写“{s['when']}前/之前”）")
        else:
            lines.append(f"截止时间：{s['when']}（要表达清楚这是提交截止，可以写“{s['when']}前”）")
    else:
        lines.append(f"时间：{s['when']}")
    if s.get("duration"):
        lines.append(f"时长：{s['duration']}")
    if s.get("old_location"):
        lines.append(f"地点变更：原 {s['old_location']}，改为 {s['location']}（要表达清楚是换地点）")
    elif s.get("location"):
        lines.append(f"地点：{s['location']}")
    if s.get("action"):
        lines.append(f"要求：{s['action']}")
    if not s.get("location"):
        lines.append("（原文没有地点，不要写地点）")
    return "\n".join(lines)


def build_prompt(rec, style, rng=None) -> str:
    rng = rng or random.Random(0)
    must = "\n".join(f"- {f}" for f in rec["facts"]) or "（无）"
    form = f"写法：{rng.choice(OPENINGS)}；{rng.choice(ENDINGS)}；长度 {rng.choice(LENGTHS)}。"
    return f"请写一条{style}。\n\n要素：\n{describe(rec)}\n\n必须原样出现：\n{must}\n\n{form}\n\n{RULES}"


def make_client(base_url: str, api_key: str):
    """最小的 OpenAI 兼容 Chat Completions 客户端，只用标准库（不依赖 openai 包）。"""
    import time
    import urllib.error
    import urllib.request

    url = base_url.rstrip("/") + "/chat/completions"

    def chat(**payload) -> str:
        body = json.dumps(payload).encode("utf-8")
        for attempt in range(4):
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "ignore")[:300]
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2 ** attempt * 3)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < 3:
                    time.sleep(2 ** attempt * 3)
                    continue
                raise RuntimeError(f"network error: {e}") from None
    return chat


def paraphrase(client, model, rec, rng, max_tries=3):
    group = "B" if rec["split"] == "test" else "A"
    last_err = None
    for _ in range(max_tries):
        style = rng.choice(STYLES[group])
        extra = {}
        if os.environ.get("LLM_DISABLE_REASONING", "1") == "1":
            # Disable thinking mode for OpenRouter-compatible endpoints;
            # some gateways ignore system tags and place text into the reasoning field unless explicitly disabled.
            extra["reasoning"] = {"enabled": False}
        text = client(
            model=model, temperature=0.9, max_tokens=800, **extra,
            messages=[{"role": "system", "content": "detailed thinking off"},
                      {"role": "user", "content": build_prompt(rec, style, rng)}],
        )
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # Strip inline <think> blocks if an upstream provider still emits them.
        text = text.strip().strip("“”\"").strip()
        cand = dict(rec, notice_text=text)
        errs = check_record(cand)
        if not errs:
            return dict(cand, source="llm", style=style)
        last_err = errs
    return dict(rec, llm_reject=last_err)  # Fall back to the deterministic template text.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--raw-dir", default=str(Path(__file__).parent / "raw"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 条，用于试跑")
    args = ap.parse_args()

    client = make_client(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"])
    model = os.environ["LLM_MODEL"]

    src = Path(args.raw_dir) / f"skeletons_{args.split}.jsonl"
    dst = Path(args.raw_dir) / f"paraphrased_{args.split}.jsonl"
    recs = [json.loads(l) for l in open(src, encoding="utf-8")]
    if args.limit:  # Round-robin across subtypes during dry runs so every scenario is covered.
        by_sub = defaultdict(list)
        for r in recs:
            by_sub[r["subtype"]].append(r)
        picked, i = [], 0
        while len(picked) < min(args.limit, len(recs)):
            for lst in by_sub.values():
                if i < len(lst) and len(picked) < args.limit:
                    picked.append(lst[i])
            i += 1
        recs = picked
    done = set()
    if dst.exists():
        done = {json.loads(l)["id"] for l in open(dst, encoding="utf-8")}
    todo = [r for r in recs if r["id"] not in done]
    print(f"{args.split}: {len(todo)} to paraphrase ({len(done)} already done), model={model}")

    ok = fail = 0
    with open(dst, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(paraphrase, client, model, r, random.Random(r["id"])): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                out = fut.result()
            except Exception as e:  # Keep template fallback on transient network errors; delete line to force retry.
                out = dict(futs[fut], llm_error=str(e)[:200])
            ok += out.get("source") == "llm"
            fail += out.get("source") != "llm"
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}  llm={ok} template_fallback={fail}")
    print(f"done: llm={ok} template_fallback={fail} -> {dst}")


if __name__ == "__main__":
    main()
