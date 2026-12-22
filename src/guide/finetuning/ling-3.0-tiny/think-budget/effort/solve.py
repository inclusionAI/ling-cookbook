"""Pass the route.py plan and the same question to Qwen in the solver environment."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from observe import P, check_template, digest, number, observe, prompt, strategy


def validate_plan(question, plan):
    arm = plan["strategy"]
    spec = strategy(arm)
    if digest(question.strip().encode()) != plan["question_sha256"]:
        raise ValueError("Plan belongs to another question")
    if any(plan[k] != v for k, v in spec.items()):
        raise ValueError("Plan is incompatible with the solver protocol")
    return arm, spec


def solve(model, tp, question, plan):
    arm, spec = validate_plan(question, plan)
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=model,
        tensor_parallel_size=tp,
        dtype="bfloat16",
        max_model_len=2048,
        seed=P["seed"],
        enforce_eager=True,
        max_num_seqs=96,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    tok = engine.get_tokenizer()
    check_template(tok)
    text = prompt(tok, question.strip(), arm)
    if len(tok.encode(text, add_special_tokens=False)) + spec["max_tokens"] > 2048:
        raise ValueError("Prompt and requested generation exceed the solver context")
    (close,) = tok.encode("</think>", add_special_tokens=False)
    params = SamplingParams(temperature=0, max_tokens=spec["max_tokens"])
    (result,) = engine.generate([text], params, use_tqdm=False)
    record = observe(result.outputs[0], close, arm, tok)
    numeric = number(record["answer"], arm)
    return dict(strategy=arm, numeric=str(numeric) if numeric is not None else None, **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--model", default=P["model"])
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("answer.json"))
    args = p.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result = solve(
            args.model,
            args.tp,
            args.question,
            json.loads(args.plan.read_text(encoding="utf-8-sig")),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
