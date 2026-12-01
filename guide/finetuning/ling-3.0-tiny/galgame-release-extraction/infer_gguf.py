"""Generate predictions through a local-only llama.cpp chat server."""
import argparse
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

from recipe import messages
from score import compact, read_rows


def run(args):
    rows = read_rows(args.data)
    if args.limit:
        rows = rows[:args.limit]
    opener = build_opener(ProxyHandler({}))
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for idx, row in enumerate(rows, 1):
            payload = {
                "model": args.model, "messages": messages(row),
                "temperature": 0, "seed": args.seed, "max_tokens": args.max_new_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, "stream": False,
            }
            if args.adapter_scale is not None:
                payload["lora"] = [{"id":0, "scale":args.adapter_scale}]
            req = Request(url, data=compact(payload).encode("utf-8"),
                          headers={"Content-Type":"application/json"}, method="POST")
            with opener.open(req, timeout=args.timeout) as result:
                choice = json.load(result)["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise ValueError(f"{row['id']}: expected textual response")
            stream.write(compact({
                "id":row["id"],"output":text.strip(),"finish_reason":choice.get("finish_reason")
            })+"\n")
            stream.flush()
            if idx % 5 == 0 or idx == len(rows):
                print(f"generated {idx}/{len(rows)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=28087)
    p.add_argument("--model", default="ling-base")
    p.add_argument("--adapter-scale", type=float, choices=(0.0, 1.0))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
