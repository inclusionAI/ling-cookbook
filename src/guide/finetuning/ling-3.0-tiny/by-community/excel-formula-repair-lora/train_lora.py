"""Native BF16 Surgical MoE LoRA SFT for Ling-3.0-tiny (completion-only loss masking).

Key safeguards for Ling-3.0-tiny (bailing_hybrid, 7.9B total / 1.3B active):
  1. Loads with `attn_implementation="eager"` and `enable_thinking=False` chat template.
  2. Verifies token-level prompt/completion alignment and masks prompt labels to -100.
  3. Targets the 198 always-active attention (KDA + MLA) and dense/shared MLP linear layers,
     explicitly rejecting all sparse routed experts (`mlp.experts.*`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from time import perf_counter

import torch
from torch.utils.data import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from prompts import render_chat_prompt

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "configs" / "lora_bf16.json"


def render_prompt_and_completion(tokenizer, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("Each SFT sample must end with an assistant message.")
    prompt_text = render_chat_prompt(tokenizer, messages[:-1], add_generation_prompt=True)
    full_text = render_chat_prompt(tokenizer, messages, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ValueError(f"Chat template prefix mismatch:\n{prompt_text[-80:]!r}\nvs\n{full_text[-120:]!r}")
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] == prompt_ids:
        comp_ids = full_ids[len(prompt_ids) :]
    else:
        comp_ids = tokenizer.encode(full_text[len(prompt_text) :], add_special_tokens=False)
    if not comp_ids:
        raise ValueError("Empty completion tokens after chat-template rendering.")
    return prompt_ids, comp_ids


class FormulaSFTDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_seq_len: int = 2048):
        self.samples: list[dict[str, list[int]]] = []
        self.skipped_long = 0
        self.max_seen = 0
        with path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt_ids, comp_ids = render_prompt_and_completion(tokenizer, row["messages"])
                ids = prompt_ids + comp_ids
                self.max_seen = max(self.max_seen, len(ids))
                if len(ids) > max_seq_len:
                    self.skipped_long += 1
                    continue
                self.samples.append({
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": [-100] * len(prompt_ids) + comp_ids,
                })
                if idx < 3 and row["messages"][-1]["content"] not in tokenizer.decode(comp_ids, skip_special_tokens=False):
                    raise ValueError(f"Completion token alignment mismatch on sample {idx}")
        if not self.samples:
            raise ValueError(f"Dataset {path} yielded 0 samples after max_seq_len={max_seq_len} filtering.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


@dataclass
class PadCollator:
    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        max_len = int(math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of)
        input_ids, mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def verify_target_regex(model, pattern: str) -> dict[str, int]:
    matched = [
        name for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and re.fullmatch(pattern, name)
    ]
    if not matched:
        raise RuntimeError("target_modules_regex matched 0 Linear layers.")
    routed = [n for n in matched if ".mlp.experts." in n]
    if routed:
        raise RuntimeError(f"Routed expert layers must not be targeted: {routed[:3]}")
    attn_n = sum(".attention." in n for n in matched)
    mlp_n = sum(".mlp." in n for n in matched)
    if attn_n == 0 or mlp_n == 0:
        raise RuntimeError(f"Expected both attention and shared/dense MLP layers, got attn={attn_n}, mlp={mlp_n}")
    return {"total": len(matched), "attention": attn_n, "shared_or_dense_mlp": mlp_n, "routed_experts": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--valid-file", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--save-total-limit", type=int, default=0, help="0 keeps all checkpoints for execution-based selection.")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    tcfg, lcfg = cfg["training"], cfg["lora"]
    model_id = args.model or cfg["model"]
    epochs = args.epochs if args.epochs is not None else tcfg["epochs"]
    lr = args.lr if args.lr is not None else tcfg["learning_rate"]
    batch_size = args.batch_size if args.batch_size is not None else tcfg["per_device_train_batch_size"]
    grad_accum = args.grad_accum if args.grad_accum is not None else tcfg["gradient_accumulation_steps"]
    attn_impl = cfg.get("attn_implementation", "eager")

    set_seed(tcfg["seed"])
    t0 = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = FormulaSFTDataset(args.train_file, tokenizer, max_seq_len=tcfg["max_seq_len"])
    valid_ds = FormulaSFTDataset(args.valid_file, tokenizer, max_seq_len=tcfg["max_seq_len"])
    print(
        f"Loaded train={len(train_ds)} (skipped={train_ds.skipped_long}, max_len={train_ds.max_seen}), "
        f"valid={len(valid_ds)} (skipped={valid_ds.skipped_long}, max_len={valid_ds.max_seen})"
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation=attn_impl, trust_remote_code=True
    )
    model.config.use_cache = False
    if tcfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    layer_stats = verify_target_regex(model, lcfg["target_modules_regex"])
    print("Target layers:", json.dumps(layer_stats))
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lcfg["r"],
            lora_alpha=lcfg["alpha"],
            lora_dropout=lcfg["dropout"],
            bias=lcfg["bias"],
            target_modules=lcfg["target_modules_regex"],
        ),
    )
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_ratio=tcfg["warmup_ratio"],
        weight_decay=tcfg["weight_decay"],
        max_grad_norm=tcfg["max_grad_norm"],
        bf16=True,
        group_by_length=True,
        ddp_find_unused_parameters=False,
        logging_steps=tcfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=tcfg["eval_steps"],
        save_strategy="steps",
        save_steps=tcfg["save_steps"],
        save_total_limit=(args.save_total_limit or None),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to="none",
        seed=tcfg["seed"],
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    init_eval = trainer.evaluate()
    train_out = trainer.train()
    final_eval = trainer.evaluate()
    if trainer.is_world_process_zero():
        # Export eval_loss-best checkpoint separately; final published adapter is selected via execution accuracy.
        out_name = "best_eval_loss_adapter" if trainer.state.best_model_checkpoint else "final_adapter"
        best_dir = args.output_dir / out_name
        best_dir.mkdir(parents=True, exist_ok=True)
        trainer.accelerator.unwrap_model(trainer.model).save_pretrained(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
        summary = dict(
            model=model_id,
            attn_implementation=attn_impl,
            target_layers=layer_stats,
            train_samples=len(train_ds),
            valid_samples=len(valid_ds),
            init_eval_loss=round(float(init_eval["eval_loss"]), 5),
            best_eval_loss=round(float(final_eval["eval_loss"]), 5),
            best_eval_loss_checkpoint=trainer.state.best_model_checkpoint,
            checkpoint_selection_note=tcfg.get("checkpoint_selection_note"),
            train_loss=round(float(train_out.training_loss), 5),
            global_step=trainer.state.global_step,
            elapsed_seconds=round(perf_counter() - t0, 2),
        )
        (args.output_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
