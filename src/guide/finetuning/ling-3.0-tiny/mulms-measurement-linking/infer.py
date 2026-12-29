"""Run the real full decoder on new, annotated sentences. No gold relations are read."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from attention import TARGETS
from corpus import COND, RESULT, VALUE, M, P, V, lines, prompt, questions, read, write
from extract import batches, get_inputs
from ling import REVISION, TARGET, Guard, load_model, projection_last
from metrics import distance, proof
from scoring import predict

MARK = re.compile(r"\[(/?)(MEASUREMENT|PROPERTY|VALUE)\]")


def parse(row):
    if "marked" in row:
        if "text" in row or "entities" in row:
            raise ValueError("Use either marked or text + entities")
        buf = ""
        stack = []
        entities = []
        at = 0
        for m in MARK.finditer(row["marked"]):
            buf += row["marked"][at : m.start()]
            at = m.end()
            flag, tag = m.groups()
            if flag:
                if not stack or stack[-1][0] != tag:
                    raise ValueError("Incorrect closing marker")
                _, start = stack.pop()
                entities.append([start, len(buf), tag])
            else:
                stack.append((tag, len(buf)))
        if stack:
            raise ValueError("Unclosed marker")
        text = buf + row["marked"][at:]
        entities.sort()
    else:
        text = row["text"]
        entities = row["entities"]
    doc = row["doc"]
    start = row.get("begin", 0)
    if not isinstance(doc, str) or not doc.strip() or type(start) != int or start < 0:
        raise ValueError("Invalid source")
    if not isinstance(text, str) or not text or len(text) > 10000:
        raise ValueError("Invalid sentence")
    if re.search(r"</?(event|property|value)>|<\|.*?\|>", text):
        raise ValueError("Reserved prompt marker in sentence")
    if not isinstance(entities, list) or len(entities) > 100:
        raise ValueError("Check entity count")
    seen = set()
    for a, b, k in entities:
        if (
            k not in (M, P, V)
            or type(a) != int
            or type(b) != int
            or not 0 <= a < b <= len(text)
            or not text[a:b].strip()
        ):
            raise ValueError("Invalid typed span")
        if (a, b, k) in seen:
            raise ValueError("Duplicate typed span")
        seen.add((a, b, k))
    uid = f"{doc}:{start}:{start+len(text)}"
    if row.get("uid", uid) != uid:
        raise ValueError("Source ID disagrees with text offsets")
    return dict(uid=uid, doc=doc, begin=start, text=text, entities=entities)


def inspect_adapter(target, mode=None):
    f = Path(target)
    if (f / "task_config.json").is_file():
        from corpus import sha

        meta = read(f / "task_config.json")
        if mode is not None and meta["prompt_mode"] != mode:
            raise ValueError("Check --prompt-mode against the adapter task_config.json")
        if meta["adapter_sha"] != sha(f / "adapter_model.safetensors"):
            raise ValueError("Adapter file checksum mismatch")
    cfg = read(f / "adapter_config.json")
    if (
        cfg["revision"] != REVISION
        or set(cfg["target_modules"]) not in ({TARGET}, set(TARGETS))
        or cfg["peft_type"] != "LORA"
    ):
        raise ValueError("Use the adapter matching this base model and projection")
    if not (f / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("Missing adapter weights")
    return str(f.resolve())


def infer(model, guard, tok, xs, budget=3072, mode="context"):
    order = list(questions(xs))
    seq = []
    if [tok.encode(c, add_special_tokens=False) for c in "AB"] != [[32], [33]]:
        raise ValueError("Tokenizer mismatch")
    for item in order:
        msg = tok.apply_chat_template(
            prompt(*item, mode=mode),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        seq.append(tok.encode(msg, add_special_tokens=False))
    lengths = np.array([len(s) for s in seq], dtype=np.int64)
    entries = (
        lengths,
        np.array([w for s in seq for w in s], dtype=np.int64),
        np.r_[0, lengths.cumsum()],
    )
    logits = np.empty((len(order), 2), dtype=np.float32)
    for idx in batches(lengths, budget):
        guard.watch()
        batch, l = get_inputs(entries, idx, model.config.pad_token_id)
        logits[idx] = projection_last(model, batch, l, False)["logits"].cpu().numpy()
    margins = defaultdict(list)
    for (x, i, j, k), diff in zip(order, logits[:, 0] - logits[:, 1], strict=True):
        margins[x["uid"]].append(
            dict(edge=[i, k, j], a_minus_b=float(diff), accepted=bool(diff > 0))
        )
    return predict(xs, order, logits), margins


def record(x, edges, decisions, method):
    owners = Counter(j for i, k, j in edges if k == VALUE)
    roles = Counter((i, j) for i, k, j in edges if k in (RESULT, COND))
    review = [dict(value=j, issue="multiple_owners") for j, n in sorted(owners.items()) if n > 1]
    review.extend(
        dict(pair=list(pair), issue="two_roles") for pair, n in sorted(roles.items()) if n > 1
    )
    result = dict(
        **x,
        method=method,
        edges=[list(e) for e in sorted(edges)],
        review=review,
        evidence=[proof(x, e) for e in sorted(edges)],
    )
    if decisions is not None:
        result["decisions"] = decisions
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Ling-3.0-tiny")
    p.add_argument("--prompt-mode", choices=["plain", "context"], default="context")
    p.add_argument("--input", default="examples.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=int, default=3072)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--adapter")
    options.add_argument(
        "--nearest", action="store_true", help="CPU-only distance demonstration for propertyValue"
    )
    a = p.parse_args()
    if Path(a.input).resolve() == Path(a.out).resolve():
        raise ValueError("Keep the input file")
    xs = [parse(obj) for obj in lines(a.input)]
    if not xs or len(xs) != len({x["uid"] for x in xs}):
        raise ValueError("Empty input or duplicate sentence IDs")
    if a.nearest:
        pred = distance(xs)
        margins = None
        method = "nearest_pv_only"
    else:
        guard = Guard()
        from peft import PeftModel
        from transformers import AutoTokenizer

        model = load_model(a.model, guard)
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
        if a.adapter:
            peft = PeftModel.from_pretrained(
                model,
                inspect_adapter(a.adapter, a.prompt_mode),
                local_files_only=True,
                is_trainable=False,
            ).eval()
            if peft.get_base_model() is not model:
                raise RuntimeError("Unexpected PEFT base")
        method = "ling_lora" if a.adapter else "ling_base"
        pred, margins = infer(model, guard, tok, xs, a.budget, a.prompt_mode)
    res = [
        record(x, pred[x["uid"]], margins[x["uid"]] if margins is not None else None, method)
        for x in xs
    ]
    write(a.out, res)
    print(method, len(xs), "sentences", sum(len(r["edges"]) for r in res), "edges")
    for r in res:
        print(r["text"])
        for e in r["evidence"]:
            print(
                " ",
                e["head"]["text"],
                e["label"],
                e["tail"]["text"],
                "@",
                e["head"]["start"],
                e["tail"]["start"],
            )


if __name__ == "__main__":
    main()
