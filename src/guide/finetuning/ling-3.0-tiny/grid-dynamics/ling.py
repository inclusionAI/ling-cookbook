"""Offline Ling-3.0-tiny recipe. Use a reviewed local snapshot on a CUDA host."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import inspect
from itertools import islice
import json
from math import ceil
from pathlib import Path
import time

from evaluate import parse, score
from world import ACTIONS, SEED, compact, examples, generate, messages

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "training.json").read_text(encoding="utf-8"))


def verify_snapshot(directory, expected):
    """Check the snapshot before importing model code or allocating GPU memory."""
    shards = {name for name in expected if name.endswith(".safetensors")}
    if {p.name for p in directory.glob("*.safetensors")} != shards:
        raise ValueError("Missing or unexpected safetensors files")
    if (directory / "adapter_config.json").exists():
        raise ValueError("Expected the base model without an adapter")
    for name, digest in expected.items():
        h = hashlib.sha256()
        with (directory / name).open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"Wrong snapshot file: {name}")


def check_adapter(directory):
    """Catch incomplete downloads before hashing or loading the base model."""
    weights = directory / "adapter_model.safetensors"
    if not weights.is_file() or not weights.stat().st_size:
        raise ValueError(f"Expected a non-empty {weights.name}")
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        raise ValueError("Expected a PEFT LoRA adapter")
    if config.get("revision") not in (None, CONFIG["revision"]):
        raise ValueError("Adapter specifies a different base revision")


def check_kda_support(chunk_kda, fused_recurrent_kda):
    """Older FLA builds accept the gated KDA arguments but ignore them in kwargs."""
    if (
        not {"safe_gate", "lower_bound"} <= set(inspect.signature(chunk_kda).parameters)
        or "lower_bound" not in inspect.signature(fused_recurrent_kda).parameters
    ):
        raise RuntimeError(
            "Ling needs explicit KDA gate bounds. Check fla-core and "
            "flash-linear-attention (tested API: 0.4.2)."
        )


def encode_prompt(tokenizer, chat):
    ids = tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    if isinstance(ids, Mapping):
        ids = ids["input_ids"]
    if not isinstance(ids, list) or not ids or not all(type(x) is int for x in ids):
        raise ValueError("Expected a single unpadded token list")
    return ids


def encode_train(tokenizer, chat, target):
    prefix = encode_prompt(tokenizer, chat)
    answer = tokenizer.encode(target, add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    if len(prefix) + len(answer) > CONFIG["max_length"]:
        raise ValueError(
            "Sample too long. Do not truncate away the state or its target."
        )
    return {
        "input_ids": prefix + answer,
        "labels": [-100] * len(prefix) + answer,
        "attention_mask": [1] * (len(prefix) + len(answer)),
    }


def attach_lora(model):
    import torch
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    names = [
        n
        for n, m in model.named_modules()
        if ".attention." in n
        and n.split(".")[-1] in CONFIG["projections"]
        and isinstance(m, torch.nn.Linear)
    ]
    if len(names) != CONFIG["expected_projections"]:
        raise ValueError(
            f"Unexpected number of Ling attention projections: {len(names)}"
        )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=names,
            bias="none",
            r=CONFIG["rank"],
            lora_alpha=CONFIG["alpha"],
            lora_dropout=0.0,
        ),
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


def accumulation_for(microbatch):
    effective = CONFIG["accumulation"]  # originally microbatch 1
    if microbatch < 1 or effective % microbatch:
        raise ValueError("Microbatch must divide the effective batch size")
    return effective // microbatch


def tune(model, tokenizer, destination, groups, *, smoke=False, microbatch=1):
    import torch
    from transformers import Trainer, TrainingArguments

    model = attach_lora(model)
    rows = examples(groups)
    if smoke:
        rows = islice(rows, CONFIG["accumulation"])
    samples = [encode_train(tokenizer, chat, target) for chat, target in rows]
    if microbatch > 1 and len({len(s["input_ids"]) for s in samples}) != 1:
        raise ValueError("Training requires equal lengths without padding")
    if smoke and microbatch != 1:
        raise ValueError("Smoke always measures eight individual microbatches")
    if smoke:
        if len(samples) != CONFIG["accumulation"]:
            raise ValueError("Need a full accumulation window for the smoke test")
        # Standard PEFT initialization sets LoRA B to zero. Check that it updates.
        b_params = [
            p
            for name, p in model.named_parameters()
            if p.requires_grad and ".lora_B." in name
        ]
        if len(b_params) != CONFIG["expected_projections"] or any(
            torch.count_nonzero(p).item() for p in b_params
        ):
            raise ValueError("Unexpected LoRA B initialization")
    steps = CONFIG["epochs"] * ceil(len(samples) / CONFIG["accumulation"])
    args = TrainingArguments(
        output_dir=str(destination),
        per_device_train_batch_size=microbatch,
        gradient_accumulation_steps=accumulation_for(microbatch),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        num_train_epochs=CONFIG["epochs"],
        learning_rate=CONFIG["lr"],
        max_steps=1 if smoke else -1,
        warmup_steps=0 if smoke else ceil(0.03 * steps),
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        seed=SEED,
        data_seed=SEED,
        bf16=True,
        logging_steps=10,
        logging_nan_inf_filter=False,
        save_strategy="no" if smoke else "steps",
        save_steps=36,
        save_total_limit=2,
        report_to="none",
        push_to_hub=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=samples)
    run = trainer.train()
    if smoke:
        changed = torch.stack([p.detach().abs().max() for p in b_params])
        if (
            run.global_step != 1
            or not torch.isfinite(torch.tensor(run.training_loss)).item()
            or not torch.isfinite(changed).all().item()
            or not (changed > 0).any().item()
        ):
            raise RuntimeError("Expected one finite step and a LoRA update")
        return {
            "updates": run.global_step,
            "microbatches": len(samples),
            "loss": run.training_loss,
            "updated_B_matrices": (changed > 0).sum().item(),
            "seconds": run.metrics["train_runtime"],
        }
    if run.global_step != steps or not torch.isfinite(torch.tensor(run.training_loss)):
        raise RuntimeError("Incomplete or non-finite training")
    model.save_pretrained(destination / "adapter", safe_serialization=True)
    stats = dict(
        steps=run.global_step,
        rows=len(samples),
        epochs=CONFIG["epochs"],
        microbatch=microbatch,
        accumulation=accumulation_for(microbatch),
        seed=SEED,
        revision=CONFIG["revision"],
        loss=run.training_loss,
        seconds=run.metrics["train_runtime"],
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    (destination / "train.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


def generate_text(model, tokenizer, chat):
    return generate_batch(model, tokenizer, [chat])[0]


def generate_batch(model, tokenizer, chats):
    import torch

    tokens = [encode_prompt(tokenizer, chat) for chat in chats]
    if len({len(row) for row in tokens}) != 1:
        raise ValueError("Use equal-length prompts. Ling KDA ignores padding masks.")
    x = torch.tensor(tokens, device=model.device)
    outputs = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        num_beams=1,
        use_cache=False,
        max_new_tokens=24,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return [decode_suffix(tokenizer, row) for row in outputs[:, x.shape[1] :].tolist()]


def decode_suffix(tokenizer, row):
    if tokenizer.eos_token_id in row:
        row = row[: row.index(tokenizer.eos_token_id)]
    return tokenizer.decode(row, skip_special_tokens=False).strip()


def smoke_test(model, tokenizer, destination, groups, load_seconds):
    """Measure dev decoding and a single training update. Never export this adapter."""
    import torch

    def peak():
        return {
            "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }

    report = {
        "mode": "smoke",
        "revision": CONFIG["revision"],
        "gpu": torch.cuda.get_device_name(),
        "load_seconds": load_seconds,
        "load_peak": peak(),
        "dev_seconds": {},
    }
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    board, state, _ = groups["dev"][0]
    with torch.inference_mode():
        for action in ACTIONS:
            torch.cuda.synchronize()
            start = time.perf_counter()
            generate_text(model, tokenizer, messages(board, state, action))
            torch.cuda.synchronize()
            report["dev_seconds"][action] = time.perf_counter() - start
    report["dev_peak"] = peak()
    torch.cuda.reset_peak_memory_stats()
    report["train"] = tune(model, tokenizer, destination, groups["train"], smoke=True)
    report["train_peak"] = peak()
    result = json.dumps(report, indent=2)
    (destination / "smoke.json").write_text(result + "\n", encoding="utf-8")
    print(result)


def batched_predictions(groups, predict_batch, batch_size):
    """Decode in waves, then replay the original score order without gold feedback."""
    rows = [[] for _ in groups]

    def wave(requests):
        for start in range(0, len(requests), batch_size):
            block = requests[start : start + batch_size]
            answers = predict_batch([(b, s, a) for _, b, s, a in block])
            for (i, b, s, a), answer in zip(block, answers, strict=True):
                rows[i].append(((b, s, a), answer))

    if batch_size < 1:
        raise ValueError("Expected a positive evaluation batch size")
    wave([(i, b, s, a) for i, (b, s, _) in enumerate(groups) for a in ACTIONS])
    states = [
        parse(b, rows[i][list(ACTIONS).index(actions[0])][1])
        for i, (b, _, actions) in enumerate(groups)
    ]
    for t in range(1, 5):
        active = [
            (i, b, states[i], actions[t])
            for i, (b, _, actions) in enumerate(groups)
            if states[i] is not None
        ]
        wave(active)
        for i, b, _, _ in active:
            states[i] = parse(b, rows[i][-1][1])
    return (item for group in rows for item in group)


def evaluate(model, tokenizer, destination, groups, split, variant, batch_size=1):
    import torch

    model.eval()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    @torch.inference_mode()
    def predict_batch(requests):
        answers = generate_batch(model, tokenizer, [messages(*r) for r in requests])
        print(f"Decoded {len(requests)} rows for {variant}/{split}", flush=True)
        return answers

    predictions = batched_predictions(groups, predict_batch, batch_size)
    with (destination / "predictions.jsonl").open("x", encoding="utf-8") as log:

        def predict(board, state, action):
            chat = messages(board, state, action)
            request, text = next(predictions)
            if request != (board, state, action):
                raise RuntimeError("Prediction order mismatch")
            log.write(
                compact({"input": json.loads(chat[1]["content"]), "output": text})
                + "\n"
            )
            return text

        results = score(groups, predict)
        if next(predictions, None) is not None:
            raise RuntimeError("Unused predictions")
    results.update(
        split=split,
        variant=variant,
        revision=CONFIG["revision"],
        seed=SEED,
        batch_size=batch_size,
        seconds=time.perf_counter() - started,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    (destination / "metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "eval", "smoke"])
    parser.add_argument(
        "--model", type=Path, required=True, help="Reviewed local snapshot"
    )
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    parser.add_argument("--split", choices=["dev", "test", "large"])
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--reviewed-local-code",
        action="store_true",
        help="Allow Python code from the specified, locally reviewed snapshot",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or (args.mode == "smoke" and args.batch_size != 1):
        parser.error("Use a positive batch size and batch size 1 for smoke")
    if args.mode == "train":
        try:
            accumulation_for(args.batch_size)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.reviewed_local_code or not args.model.is_dir():
        parser.error(
            "This model requires a reviewed local snapshot and --reviewed-local-code"
        )
    if args.mode != "eval" and (args.adapter or args.split):
        parser.error("Only eval accepts --adapter or --split")
    if args.mode == "eval" and not args.split:
        parser.error("Specify an evaluation split")
    if args.output.exists():
        parser.error("Output already exists")
    try:
        if args.adapter:
            check_adapter(args.adapter)
        verify_snapshot(args.model, CONFIG["sha256"])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        parser.error(
            "A CUDA device with native BF16 support is needed for this configuration"
        )
    from fla.ops.kda import chunk_kda, fused_recurrent_kda

    check_kda_support(chunk_kda, fused_recurrent_kda)
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    if tok.eos_token_id != 156895:
        raise ValueError("Unexpected tokenizer EOS")
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        quantization_config=quant,
        device_map={"": 0},
        attn_implementation="eager",
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=False)
    groups = generate()
    if args.mode == "smoke":
        smoke_test(model, tok, args.output, groups, load_seconds)
    elif args.mode == "train":
        torch.cuda.reset_peak_memory_stats()
        tune(model, tok, args.output, groups["train"], microbatch=args.batch_size)
    else:
        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model, str(args.adapter), local_files_only=True
            )
        evaluate(
            model,
            tok,
            args.output,
            groups[args.split],
            args.split,
            "qlora" if args.adapter else "base",
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
