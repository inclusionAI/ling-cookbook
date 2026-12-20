"""使用 BF16 和 LoRA 训练，示例：python scripts/train_lora.py --max_steps 2"""
import argparse
from pathlib import Path

import yaml

from common import ROOT, encode_chat, read_jsonl


def encode_sample(row, tokenizer, max_length):
    prompt = encode_chat(tokenizer, row["user"])["input_ids"]
    full = encode_chat(tokenizer, row["user"], row["assistant"])
    ids = full["input_ids"]
    if ids[:len(prompt)] != prompt or len(ids) <= len(prompt):
        raise ValueError("请检查聊天模板，提示词前缀不一致或答案为空")
    if len(ids) > max_length:
        raise ValueError(f"样本长度 {len(ids)} 超过 {max_length}，拒绝截断 JSON 答案")
    full["labels"] = [-100] * len(prompt) + ids[len(prompt):]  # 仅答案和结束标记参与损失
    return dict(full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train_lora_bf16.yaml")
    parser.add_argument("--model", "--model_name_or_path", dest="model")
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/lora")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_path = args.model or cfg["model_name_or_path"]
    targets = cfg.pop("target_modules")
    if not targets or any(t.rsplit(".", 1)[-1] in {"gate_proj", "up_proj", "down_proj"} for t in targets):
        parser.error("需指定注意力投影层，禁止适配 MoE 专家投影")
    del cfg["model_name_or_path"]
    max_length = cfg.pop("max_seq_length")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg["seed"])  # 在初始化 Adapter 之前固定种子
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train = Dataset.from_list([encode_sample(row, tokenizer, max_length)
                               for row in read_jsonl(ROOT / "data/train.jsonl")])
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="eager",
    )
    model.config.use_cache = False
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=cfg.pop("lora_r"), lora_alpha=cfg.pop("lora_alpha"),
        lora_dropout=cfg.pop("lora_dropout"), target_modules=targets, bias="none",
    )
    model = get_peft_model(model, lora)
    if cfg["gradient_checkpointing"]:
        model.enable_input_require_grads()  # 冻结嵌入层后仍可向 LoRA 传递梯度
    model.print_trainable_parameters()
    settings = SFTConfig(
        output_dir=str(args.output_dir), max_steps=args.max_steps, max_length=max_length,
        dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False,
        save_strategy="no", report_to="none", **cfg,
    )
    # 保留手工构造的 labels，批次补齐位置同样不计算损失
    trainer = SFTTrainer(
        model=model, args=settings, train_dataset=train, processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    trainer.train()
    if trainer.is_world_process_zero():
        model.save_pretrained(args.output_dir, save_embedding_layers=False)
        tokenizer.save_pretrained(args.output_dir)
        trainer.save_state()  # 只写 trainer_state.json，不保存优化器或基座权重


if __name__ == "__main__":
    main()
