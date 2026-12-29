#!/usr/bin/env python3
"""单条推理：校园 / 群聊通知 → 日程 JSON（Ling-3.0-tiny BF16 + LoRA adapter）。

    python infer.py --adapter <adapter 目录或 Hugging Face 仓库 id>              # 跑内置示例
    python infer.py --adapter <...> --notice "明天下午3点在教三楼201开班会" --reference-time "2026-12-17T10:30"
    python infer.py --print-prompt --notice "..."                                 # 只打印输入，不加载模型（无需 GPU）

要点（与训练、评测完全一致）：
- 用户输入 = reference_time（带星期几）+ calendar（本周 + 下周日期表）+ notice_text，见 common.build_user_text。
- 必须用 attn_implementation="eager" 加载（model_utils.load_base_model）：默认 sdpa 下 MLA 层不是因果的。
- enable_thinking=False；贪心解码；eos = pad = <|role_end|>（156895）；逐条生成，不做批量填充。
- 输出只做严格解析：json.loads 失败或不符合 schema 时如实报告，不做修补。
- 加 --check-time 会在模型输出之后另起一行，给出用规则核对过时间的结果（time_check.py），模型的原始输出照常打印。
"""
import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import SYS_PROMPT, build_user_text, validate_output  # noqa: E402

MODEL_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
EOS_ID = 156895
WEEKDAYS = "一二三四五六日"

# Built-in synthetic demos (disjoint from test): relative date, deadline, reschedule, vague period, cross-year, non-event.
DEMOS = [
    ("2026-12-17T10:30", "@全体成员 下周三下午3点在教三楼201开班会，请大家准时参加。"),
    ("2026-12-17T10:30", "期末课程报告请于本周五中午12点前提交到学习通，逾期不收。"),
    ("2026-12-28T09:00", "原定周四的组会改到下周一上午10点，地点不变，还是信息楼A座303。"),
    ("2026-12-17T10:30", "社团迎新晚会定在后天晚上，具体节目单另行通知。"),
    ("2026-12-17T10:30", "期末周大家注意休息，图书馆这几天人很多，记得早点去占座哈哈"),
    ("2026-12-17T10:30", "因天气原因，原定本周六上午的校园定向越野赛取消，改期时间另行通知。"),
]


def format_reference_time(s: str) -> str:
    """'2026-12-17T10:30' → '2026-12-17T10:30 周四'（已带星期几时原样返回并校验）。"""
    s = s.strip()
    dt = datetime.strptime(s[:16], "%Y-%m-%dT%H:%M")
    wd = f"周{WEEKDAYS[dt.weekday()]}"
    if len(s) > 16 and s[16:].strip() != wd:
        raise ValueError(f"reference_time 的星期写错了：{s}（应为 {wd}）")
    return f"{dt:%Y-%m-%dT%H:%M} {wd}"


def now_shanghai() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M")


def build_messages(reference_time: str, notice: str):
    return [{"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": build_user_text(format_reference_time(reference_time), notice)}]


def load(adapter: str, merge: bool):
    from transformers import AutoTokenizer
    from model_utils import assert_causal, load_base_model

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, revision=REVISION)
    tok.model_input_names = ["input_ids", "attention_mask"]  # Model forward does not accept token_type_ids.
    model = load_base_model("eager")
    assert_causal(model)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
    if merge:
        model = model.merge_and_unload()
    model.eval()
    model.generation_config.eos_token_id = EOS_ID
    model.generation_config.pad_token_id = EOS_ID
    return tok, model


def extract(tok, model, reference_time: str, notice: str, max_new_tokens: int = 256) -> str:
    import torch
    prompt = tok.apply_chat_template(build_messages(reference_time, notice), add_generation_prompt=True,
                                     enable_thinking=False, tokenize=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                             eos_token_id=EOS_ID, pad_token_id=EOS_ID)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def report(raw: str):
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return f"⚠️ 不是合法 JSON：{raw!r}"
    errs = validate_output(obj)
    line = json.dumps(obj, ensure_ascii=False)
    return line if not errs else f"{line}\n⚠️ 不符合 schema：{'; '.join(errs)}"


def time_report(raw: str, reference_time: str, notice: str) -> str:
    """--check-time：核对时间，返回要追加打印的内容。原始输出不是合法 JSON 对象时跳过。"""
    from time_check import check_time
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return "\n时间校验：跳过（输出不是合法 JSON）"
    if not isinstance(obj, dict):
        return "\n时间校验：跳过（输出不是 JSON 对象）"
    fixed, notes = check_time(obj, notice, reference_time)
    if not notes:
        return "\n时间校验：没有发现问题"
    line = "" if fixed == obj else f"\n校验后：{report(json.dumps(fixed, ensure_ascii=False))}"
    return "\n时间校验：" + "；".join(notes) + line


def main():
    ap = argparse.ArgumentParser(description="Ling-3.0-tiny LoRA：通知 → 日程 JSON")
    ap.add_argument("--adapter", help="LoRA adapter 目录或 Hugging Face 仓库 id")
    ap.add_argument("--notice", help="通知原文；不给则跑内置示例")
    ap.add_argument("--reference-time", default=None,
                    help="基准时间 YYYY-MM-DDTHH:MM（通知发送时间），默认取当前北京时间")
    ap.add_argument("--merge", action="store_true", help="把 LoRA 合并进底座再推理")
    ap.add_argument("--calendar", choices=["none", "grid", "table"], default=None,
                    help="日历行写法，须与 adapter 训练时一致；默认取 common.CALENDAR_STYLE")
    ap.add_argument("--check-time", action="store_true", help="用规则核对输出的日期和钟点：有把握时纠正，否则只提示")
    ap.add_argument("--print-prompt", action="store_true", help="只打印用户输入，不加载模型")
    args = ap.parse_args()
    if args.calendar:
        import common
        common.CALENDAR_STYLE = args.calendar

    cases = [(args.reference_time or now_shanghai(), args.notice)] if args.notice else DEMOS
    if args.print_prompt:
        for ref, notice in cases:
            print(build_messages(ref, notice)[1]["content"], end="\n\n")
        return
    if not args.adapter:
        ap.error("需要 --adapter（或用 --print-prompt 只看输入）")

    tok, model = load(args.adapter, args.merge)
    for ref, notice in cases:
        raw = extract(tok, model, ref, notice)
        extra = time_report(raw, ref, notice) if args.check_time else ""
        print(f"基准时间：{format_reference_time(ref)}\n通知：{notice}\n输出：{report(raw)}{extra}\n")


if __name__ == "__main__":
    main()
