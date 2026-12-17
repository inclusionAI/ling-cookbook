"""Route short Chinese tickets locally. Omit --adapter to use the base model."""

import argparse

from common import LABELS, answer, open_model, predict


def queue(scores):
    key = answer(scores)
    return f"{key} · {LABELS[key]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("tickets", nargs="*", help="Omit to enter interactive mode.")
    args = parser.parse_args()
    if not args.tickets:
        print("本地离线推理，每条输入将逐层读取模型。", flush=True)
    if args.tickets:
        model, tokenizer = open_model(args.model, args.adapter)
        for text, scores in zip(args.tickets, predict(model, tokenizer, args.tickets)):
            print(f"{text}\t{queue(scores)}")
        return

    print("校园 IT 工单分派 · " + ("LoRA 微调版" if args.adapter else "原模型"))
    print("请输入一句校园 IT 故障描述，直接回车退出。")
    print("例如「在图书馆上自习，手机总是连不上学校无线网」。")
    print("每条工单都会从六个队列中选一个，不会提交实际工单。")
    while True:
        try:
            text = input("\n工单 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        try:
            model, tokenizer = open_model(args.model, args.adapter)
            print("建议队列 > " + queue(predict(model, tokenizer, [text])[0]))
        except ValueError as exc:
            if "Prompt exceeds" in str(exc) or "plain ticket" in str(exc):
                print("请用更短的纯文本描述一个故障。")
            else:
                raise


if __name__ == "__main__":
    main()
