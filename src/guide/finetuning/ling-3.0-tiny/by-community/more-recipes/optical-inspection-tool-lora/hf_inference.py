"""Run the recorded tools with Transformers' generate API on the BF16 model, with optional PEFT."""

import argparse
import os
from functools import lru_cache
from pathlib import Path

import torch
from peft import PeftModel
from recipe.model_files import verify
from rx.augment import presentations
from rx.demo import detail, run
from rx.eval import encode, inputs
from rx.tools import HOME, LIMIT, dumps, ensure, hashfile, lines
from rx.train import OUT, C
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


@torch.inference_mode()
def main(ids, adapter, save, orders, paired):
    root = Path(os.environ["LING_HOME"])
    verify(root)
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        root, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, local_files_only=True
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(OUT / "adapter"), local_files_only=True)
    model.eval()
    eos = tokenizer.convert_tokens_to_ids("<|role_end|>")
    config = GenerationConfig(
        do_sample=False, max_new_tokens=LIMIT, use_cache=True, eos_token_id=eos, pad_token_id=eos
    )

    # A single run is greedy. Reuse an answer only for byte-for-byte identical token sequences.
    @lru_cache(maxsize=2048)
    def generate(tokens):
        prompt = torch.tensor([tokens], device=model.device)
        output = model.generate(prompt, attention_mask=torch.ones_like(prompt), generation_config=config)
        ids = output[0, prompt.size(1) :].tolist()
        complete = bool(ids) and ids[-1] == eos
        text = tokenizer.decode(ids[:-1] if complete else ids, clean_up_tokenization_spaces=False)
        return text, complete

    def respond(session):
        return generate(tuple(encode(tokenizer, session)))

    views = inputs()
    arm = "sft" if adapter else "bf16-base"
    if paired:
        if not save:
            raise ValueError("--paired requires --save")
        subset = HOME / "data/paired_views.jsonl"
        ensure(hashfile(subset) == C["paired_sha"], "unexpected measurements for reference pairs")
        views = dict(lines(subset))
    if orders:
        if not save:
            raise ValueError("--orders requires --save")
        views = dict(sorted(presentations(views), key=lambda pair: pair[0][-3:]))
    if save:
        with save.open("x", encoding="utf8", newline="\n") as stream:
            for index, sid in enumerate(views, 1):
                session = run(sid, arm, views, decoder=respond)
                row = {"id": sid, "texts": session.texts, "stop": session.stop}
                print(dumps(row), file=stream, flush=True)
                if index % 10 == 0 or index == len(views):
                    print(arm, index, "of", len(views), "unique prompts", generate.cache_info().misses)
        return
    for sid in ids:
        session = run(sid, arm, views, decoder=respond)
        print(dumps(detail(sid, session)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", action="store_true", help="Apply LoRA on top of BF16")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--paired", action="store_true", help="Use same-alarm, different-reference controls")
    study.add_argument("--orders", action="store_true", help="Test all six permutations of each list")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--save", type=Path, help="Generate every held-out session into a new JSONL file")
    options.add_argument("--ids", nargs="+", default=["f8012eaf33ddd31fcd8e369d", "779c1661eda91d6d7d2850c7"])
    args = parser.parse_args()
    main(args.ids, args.adapter, args.save, args.orders, args.paired)
