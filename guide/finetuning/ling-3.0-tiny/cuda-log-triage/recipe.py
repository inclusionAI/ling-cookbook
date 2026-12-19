"""Train a Ling QLoRA adapter and compare it with the same frozen base."""

import argparse
import importlib.metadata
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from data import read_jsonl, write_jsonl
from triage import messages, parse_answer, score


def prompt_ids(tokenizer, log):
    prompt = tokenizer.apply_chat_template(
        messages(log), tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def training_sample(tokenizer, row, max_length):
    prompt = prompt_ids(tokenizer, row["log"])
    answer = json.dumps(row["answer"], ensure_ascii=False, separators=(",", ":"))
    completion = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    input_ids = prompt + completion
    if not prompt or len(input_ids) > max_length:
        raise ValueError(f"{row['id']}: invalid prompt length or sample exceeds {max_length} tokens")
    return {"input_ids": input_ids, "labels": [-100] * len(prompt) + completion}


def collate(samples, pad_id):
    import torch

    longest = max(len(row["input_ids"]) for row in samples)
    input_ids, labels, mask = [], [], []
    for row in samples:
        length = len(row["input_ids"])
        padding = longest - length
        input_ids.append(row["input_ids"] + [pad_id] * padding)
        labels.append(row["labels"] + [-100] * padding)
        mask.append([1] * length + [0] * padding)
    return {name: torch.tensor(values, dtype=torch.long) for name, values in (
        ("input_ids", input_ids), ("labels", labels), ("attention_mask", mask),
    )}


def load_model(path, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This recipe requires one CUDA GPU with native BF16 support")
    if not Path(path).is_dir() and not revision:
        raise ValueError("Pin --revision when loading a Hugging Face model by repository ID")
    kwargs = {"revision": revision, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
    if tokenizer.eos_token_id is None:
        raise ValueError("The model tokenizer needs an end-of-sequence token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        path, **kwargs, quantization_config=quantization,
        torch_dtype=torch.bfloat16, device_map={"": 0},
    )
    return model, tokenizer


def train(args, config):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, set_seed

    rows = read_jsonl(args.train_file)
    if not rows:
        raise ValueError("The training data is empty")
    output_dir = args.output_dir
    checkpoint = args.resume_from_checkpoint
    if checkpoint is not None:
        if not checkpoint.is_dir() or checkpoint.resolve().parent != output_dir.resolve():
            raise ValueError("Resume from a checkpoint directory inside --output-dir")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_dir}")
    set_seed(config["seed"])
    model, tokenizer = load_model(args.model, args.revision)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], target_modules=config["target_modules"], bias="none",
    ))
    model.print_trainable_parameters()
    dataset = Dataset.from_list([training_sample(tokenizer, row, config["max_length"]) for row in rows])
    training = TrainingArguments(
        output_dir=str(output_dir), per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_train_epochs=config["epochs"], max_steps=args.max_steps,
        learning_rate=config["learning_rate"], lr_scheduler_type="cosine",
        warmup_steps=4, bf16=True, optim="adamw_torch",
        logging_steps=5, save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500, save_total_limit=2, report_to="none",
        remove_unused_columns=False, seed=config["seed"], data_seed=config["seed"],
        label_names=["labels"],
    )
    trainer = Trainer(
        model=model, args=training, train_dataset=dataset,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    torch.cuda.synchronize()
    metrics = {
        **result.metrics, "seconds": time.perf_counter() - started,
        "optimizer_steps": result.global_step, "samples": len(rows),
        "save_steps": args.save_steps,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "versions": {pkg: importlib.metadata.version(pkg) for pkg in
                     ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "flash-linear-attention")},
        "config": config,
    }
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def generate(model, tokenizer, log, config):
    import torch
    from transformers import GenerationConfig

    ids = prompt_ids(tokenizer, log)
    if len(ids) + config["max_new_tokens"] > config["max_length"]:
        raise ValueError(f"Numbered log exceeds the configured {config['max_length']}-token context")
    input_ids = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
    settings = GenerationConfig(
        max_new_tokens=config["max_new_tokens"], do_sample=False,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
            generation_config=settings, use_cache=True,
        )
    return tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).strip()


def inference_model(args):
    from peft import PeftModel

    model, tokenizer = load_model(args.model, args.revision)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    return model.eval(), tokenizer


def evaluate(args, config):
    model, tokenizer = inference_model(args)
    rows = read_jsonl(args.test_file)
    if not rows:
        raise ValueError("The evaluation data is empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in ("base", "adapter") if args.adapter else ("base",):
        context = model.disable_adapter() if arm == "base" and args.adapter else nullcontext()
        with context:
            responses = []
            for index, row in enumerate(rows, 1):
                responses.append(generate(model, tokenizer, row["log"], config))
                if index % 16 == 0 or index == len(rows):
                    print(f"{arm}: generated {index}/{len(rows)} responses", flush=True)
        results[arm] = score(rows, responses)
        write_jsonl(args.output_dir / f"{arm}.jsonl", (
            {"id": row["id"], "answer": row["answer"], "response": response}
            for row, response in zip(rows, responses, strict=True)
        ))
    (args.output_dir / "scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


def score_predictions(args, config):
    rows = read_jsonl(args.test_file)
    predictions = read_jsonl(args.predictions)
    if [row["id"] for row in rows] != [row["id"] for row in predictions]:
        raise ValueError("Prediction IDs must match the evaluation rows in order")
    results = score(rows, [row["response"] for row in predictions])
    print(json.dumps(results, indent=2))


def infer(args, config):
    model, tokenizer = inference_model(args)
    log = args.log.read_text(encoding="utf-8")
    response = generate(model, tokenizer, log, config)
    valid = parse_answer(response, log)
    if valid is None:
        raise SystemExit(f"Model returned an invalid response: {response}")
    print(json.dumps(valid, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    training.add_argument("--train-file", type=Path, required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--max-steps", type=int, default=-1, help="Positive value for a smoke run")
    training.add_argument("--save-steps", type=int, default=0, help="Save a training checkpoint every N steps")
    training.add_argument("--resume-from-checkpoint", type=Path)
    evaluation = modes.add_parser("eval")
    evaluation.add_argument("--test-file", type=Path, required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    scoring = modes.add_parser("score", help="Score saved predictions without loading a model")
    scoring.add_argument("--test-file", type=Path, required=True)
    scoring.add_argument("--predictions", type=Path, required=True)
    prediction = modes.add_parser("infer")
    prediction.add_argument("--log", type=Path, required=True)
    for mode in (training, evaluation, prediction):
        mode.add_argument("--model", required=True, help="Pinned local snapshot or Hugging Face repo")
        mode.add_argument("--revision", help="Hugging Face revision when using a repo ID")
    for mode in (evaluation, prediction):
        mode.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.mode == "train" and args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    {"train": train, "eval": evaluate, "infer": infer, "score": score_predictions}[args.mode](args, config)


if __name__ == "__main__":
    main()
