#!/usr/bin/env python3
"""4-bit NF4 QLoRA training and single-GPU inference script for MemoryCritic on Ling-3.0-tiny."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_decision(raw: str) -> str:
    try:
        obj = json.loads(raw, object_pairs_hook=tuple)
    except (ValueError, TypeError):
        return "INVALID"
    for label in ("ADD", "SKIP"):
        if obj == (("decision", label),):
            return label
    return "INVALID"


def load_base_and_tokenizer(model_id: str, revision: str | None, trainable: bool = False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        config=cfg,
        trust_remote_code=True,
        quantization_config=quant,
        torch_dtype=compute_dtype,
        device_map={"": 0},
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    if not trainable:
        for mod in model.modules():
            if type(mod).__name__ == "BailingMoeV3KimiDeltaAttention":
                mod.mode = "fused_recurrent"
        model.eval()
    return model, tok, cfg


def run_demo(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel

    model, tok, cfg = load_base_and_tokenizer(args.model, args.revision, trainable=False)
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False).eval()

    rows = [json.loads(line) for line in args.test_file.read_text(encoding="utf-8").splitlines()]
    indices = [178, 226] if len(rows) > 226 else list(range(min(4, len(rows))))
    for idx in indices:
        msgs = rows[idx]["messages"][:2]
        gold = rows[idx]["messages"][2]["content"]
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
        ).to("cuda:0")
        with torch.inference_mode():
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=24,
                eos_token_id=cfg.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
        tail = out[0, ids.shape[1] :].tolist()
        if tail and tail[-1] == cfg.eos_token_id:
            tail.pop()
        raw = tok.decode(tail, skip_special_tokens=False).strip()
        print(f"Line {idx + 1} | gold={gold} | pred={raw} ({parse_decision(raw)})")


def run_train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import get_cosine_schedule_with_warmup

    tcfg = json.loads((ROOT / "config" / "train.json").read_text(encoding="utf-8"))
    model, tok, _ = load_base_and_tokenizer(args.model, args.revision, trainable=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_cfg = LoraConfig(
        r=tcfg["r"],
        lora_alpha=tcfg["alpha"],
        lora_dropout=tcfg["dropout"],
        target_modules=tcfg["targets"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    class ChatSplit(Dataset):
        def __init__(self, path: Path, max_len: int):
            self.items = []
            for line in path.read_text(encoding="utf-8").splitlines():
                msgs = json.loads(line)["messages"]
                p_ids = tok.apply_chat_template(
                    msgs[:2], tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
                f_ids = tok.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False
                )[:max_len]
                labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
                self.items.append((f_ids, labels))

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, i: int):
            return self.items[i]

    def collate(batch):
        max_len = max(72, ((max(len(x[0]) for x in batch) + 7) // 8) * 8)
        ids, mask, lbl = [], [], []
        for f_ids, labels in batch:
            pad = max_len - len(f_ids)
            ids.append(f_ids + [tok.pad_token_id] * pad)
            mask.append([1] * len(f_ids) + [0] * pad)
            lbl.append(labels + [-100] * pad)
        return (
            torch.tensor(ids, dtype=torch.long, device="cuda:0"),
            torch.tensor(mask, dtype=torch.long, device="cuda:0"),
            torch.tensor(lbl, dtype=torch.long, device="cuda:0"),
        )

    ds = ChatSplit(args.train_file, tcfg["max_length"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    accum = max(1, 16 // args.batch_size)
    total_steps = (len(loader) * args.epochs + accum - 1) // accum
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=tcfg["lr"], weight_decay=tcfg["weight_decay"]
    )
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=tcfg["warmup"], num_training_steps=total_steps)

    model.train()
    step = 0
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        for idx, (ids, mask, lbl) in enumerate(loader, 1):
            loss = model(input_ids=ids, attention_mask=mask, labels=lbl).loss / accum
            loss.backward()
            if idx % accum == 0 or idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["max_grad_norm"])
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
        print(f"Completed epoch {epoch}/{args.epochs} (global_step={step})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    print(f"Saved adapter to {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run MemoryCritic QLoRA on Ling-3.0-tiny.")
    parser.add_argument("--mode", choices=("demo", "train"), default="demo")
    parser.add_argument("--model", default="inclusionAI/Ling-3.0-tiny")
    parser.add_argument("--revision", default="9a98e35fe1c9ee255f78dd64771c7ae15a799481")
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "critic" / "train.jsonl")
    parser.add_argument("--test-file", type=Path, default=ROOT / "data" / "critic" / "test.jsonl")
    parser.add_argument("--adapter", type=Path, default=ROOT / "published_adapter")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "memorycritic-qlora")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "demo":
        run_demo(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
