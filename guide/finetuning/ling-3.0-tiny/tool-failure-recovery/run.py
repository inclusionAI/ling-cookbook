"""Single-GPU LoRA training and paired, constrained next-token evaluation."""
import argparse
import json
import random
from pathlib import Path

from recovery import OPTIONS, cases, evaluate

ACTIONS = "ABCDE"


def main():
    recipe = json.loads(Path(__file__).with_name("train_config.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "baseline", "train", "eval", "infer"])
    parser.add_argument("--model", required=True, help="Local reviewed Ling-3.0-tiny snapshot")
    parser.add_argument("--out", type=Path, default=Path("runs/trial"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--epochs", type=int, default=recipe["epochs"])
    parser.add_argument("--seed", type=int, default=recipe["seed"])
    parser.add_argument("--query", help="Failure and tool state, without the action list")
    args = parser.parse_args()
    if args.mode == "infer" and not (args.query and args.query.strip()):
        parser.error("infer requires --query")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    import torch
    import transformers
    import peft

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("This recipe needs a CUDA GPU with native BF16 support.")
    gpu = torch.cuda.get_device_properties(0)
    print(gpu.name, round(gpu.total_memory / 2**30, 1), "GiB")
    transformers.set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    adapter = args.out / "adapter"
    if args.mode == "train" and adapter.exists():
        raise SystemExit("Choose a fresh --out directory for this run.")
    if args.mode in ("eval", "infer") and not (adapter / "adapter_config.json").exists():
        raise SystemExit("Train first, or place the adapter in --out/adapter.")
    if not Path(args.model, "config.json").exists():
        raise SystemExit("Pass a local model directory with config.json.")
    opts = dict(local_files_only=True, trust_remote_code=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model, **opts)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", **opts)
    model.config.use_cache = False
    ids = [tok.encode(x, add_special_tokens=False) for x in ACTIONS]
    if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != 5:
        raise ValueError("Action letters must be distinct single tokens")
    tokens = torch.tensor([x[0] for x in ids], device="cuda")

    def encode(text):
        prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                         add_generation_prompt=True, tokenize=False,
                                         enable_thinking=False)
        return tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()

    def logits(x):
        return model(input_ids=x, use_cache=False).logits[0, -1].float()

    @torch.inference_mode()
    def predict(x):
        values = logits(x)[tokens]
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite action logits")
        return ACTIONS[values.argmax().item()]

    if args.mode == "infer":
        model = peft.PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        print(predict(encode(args.query.strip() + OPTIONS)))
        return

    if args.mode in ("baseline", "eval"):
        groups = ("base", "prompt") if args.mode == "baseline" else ("base", "prompt", "lora")
        for name in groups:
            if name == "lora":
                model = peft.PeftModel.from_pretrained(model, str(adapter))
            model.eval()
            scores = {}
            predictions = []

            def decide(case):
                text = case.prompt(hint=name == "prompt")
                if text not in scores:
                    x = encode(text)
                    action = predict(x)
                    scores[text] = action
                    predictions.append(dict(prompt=text, expected=case.target(),
                                            predicted=action, input_tokens=x.size(1)))
                return scores[text]

            metrics, traces = evaluate(args.split, decide)
            metrics["mean_decision_tokens"] = sum(p["input_tokens"] + 1 for p in predictions) / len(predictions)
            result = dict(metrics=metrics, predictions=predictions, timeout_traces=traces)
            (args.out / f"{args.split}-{name}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(name, metrics, flush=True)
        return

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = peft.LoraConfig(task_type="CAUSAL_LM", **recipe["lora"])
    model = peft.get_peft_model(model, config)
    model.print_trainable_parameters()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=recipe["learning_rate"])
    dataset = list(cases("train"))
    rng = random.Random(args.seed)
    smoke = args.mode == "smoke"
    accum = 2 if smoke else recipe["gradient_accumulation_steps"]
    for epoch in range(1 if smoke else args.epochs):
        rng.shuffle(dataset)
        batch = dataset[:2] if smoke else dataset
        for offset in range(0, len(batch), accum):
            group = batch[offset:offset + accum]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for case in group:
                x = encode(case.prompt())
                y = tokens[ACTIONS.index(case.target())]
                loss = torch.nn.functional.cross_entropy(logits(x), y) / len(group)
                loss.backward()
                total += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, recipe["max_grad_norm"], error_if_nonfinite=True)
            if smoke and norm.item() == 0:
                raise ValueError("No gradient reached the adapter")
            optimizer.step()
            print(epoch, offset, round(total, 4), "peak GiB",
                  round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    if not smoke:
        model.save_pretrained(str(adapter))
        metadata = dict(recipe, **vars(args), gpu=gpu.name, torch=torch.__version__,
                        transformers=transformers.__version__, peft=peft.__version__)
        (args.out / "run.json").write_text(json.dumps(metadata, default=str, indent=2))


if __name__ == "__main__":
    main()
