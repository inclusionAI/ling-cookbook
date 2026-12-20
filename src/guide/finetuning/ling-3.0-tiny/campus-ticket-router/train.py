"""Train last-block MLX LoRA adapters. Only train and valid are read here."""

import argparse
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from common import (
    CLASSES,
    CONFIG,
    batches,
    label_tokens,
    last,
    open_model,
    predict,
    read_rows,
    stream_layers,
    write_json,
)
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters, remove_lora_layers
from report import metrics


def encode_splits(model, tokenizer, train, valid):
    chunks = [list(batches(tokenizer, [r["text"] for r in rows])) for rows in (train, valid)]
    split = len(chunks[0])
    out = stream_layers(model, chunks[0] + chunks[1], len(model.layers) - 1, verbose=True)

    def combine(entries, rows):
        data = (
            mx.concatenate([x for x, _ in entries]),
            mx.concatenate([ends for _, ends in entries]),
            mx.array([CLASSES.index(r["label"]) for r in rows]),
        )
        mx.eval(data)
        return data

    return combine(out[:split], train), combine(out[split:], valid)


def logits(model, x, positions, ids):
    # After the final attention, the MoE and normalisation operate position-wise.
    # Compute just the requested positions. The evaluation script uses the full model.
    layer = model.layers[-1]
    mask = create_attention_mask(x, return_array=True)
    h = last(x + layer.attention(layer.input_layernorm(x), mask), positions)
    h = h + layer.mlp(layer.post_attention_layernorm(h))
    return model.lm_head(model.model.norm(h))[:, ids].astype(mx.float32)


def loss(model, x, positions, y, ids):
    return nn.losses.cross_entropy(logits(model, x, positions, ids), y, reduction="mean")


def validate(model, valid, ids):
    x, pos, y = valid
    size = CONFIG["batch_size"]
    parts = [logits(model, x[i : i + size], pos[i : i + size], ids) for i in range(0, len(y), size)]
    scores = mx.concatenate(parts)
    pred = mx.argmax(scores, axis=-1)
    stats = metrics([CLASSES[i] for i in y.tolist()], [CLASSES[i] for i in pred.tolist()])
    ce = nn.losses.cross_entropy(scores, y, reduction="mean").item()
    if not math.isfinite(ce):
        raise FloatingPointError("Non-finite validation loss")
    return {"accuracy": stats["accuracy"], "macro_f1": stats["macro_f1"], "loss": ce}


def verify_forward(model, rows, valid, ids, directory, adapter=None):
    # Validation only. Tiny score differences can occur when the matrix sizes change.
    fresh, tok = open_model(directory, adapter)
    ordinary = mx.array(predict(fresh, tok, [r["text"] for r in rows]))
    cached = logits(model, valid[0], valid[1], ids)
    agreement = mx.sum(ordinary.argmax(axis=-1) == cached.argmax(axis=-1)).item()
    difference = mx.max(mx.abs(ordinary - cached)).item()
    if not math.isfinite(difference):
        raise FloatingPointError("Non-finite output from validation replay")
    return {"agree": agreement, "total": len(rows), "max_abs_logit_diff": difference}


def install(model, candidate):
    model.freeze()
    params = {
        "rank": CONFIG["rank"],
        "scale": CONFIG["scale"],
        "dropout": 0.0,
        "keys": candidate["keys"],
    }
    linear_to_lora_layers(model, 1, params)
    model.eval()  # No dropout. Keep the inference kernels for frozen layers.
    weights = tree_flatten(model.trainable_parameters())
    expected = {
        f"{key if key == 'lm_head' else 'model.layers.23.' + key}.lora_{ab}"
        for key in params["keys"]
        for ab in ("a", "b")
    }
    if {name for name, _ in weights} != expected:
        raise ValueError("Unexpected trainable tensors; check model and MLX-LM versions")
    return {"fine_tune_type": "lora", "num_layers": 1, "lora_parameters": params}, sum(
        value.size for _, value in weights
    )


def search(model, train, valid, ids, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = None
    for candidate in CONFIG["candidates"]:
        rng = random.Random(CONFIG["seed"])
        mx.random.seed(CONFIG["seed"])
        adapter, count = install(model, candidate)
        opt = optim.AdamW(
            learning_rate=candidate["learning_rate"], weight_decay=CONFIG["weight_decay"]
        )
        step = nn.value_and_grad(model, loss)
        size = CONFIG["batch_size"]
        order = list(range(len(train[2])))
        for epoch in range(1, CONFIG["epochs"] + 1):
            rng.shuffle(order)
            total = 0.0
            for start in range(0, len(order), size):
                idx = mx.array(order[start : start + size])
                value, grads = step(model, *(tensor[idx] for tensor in train), ids)
                grads, norm = optim.clip_grad_norm(grads, CONFIG["clip_norm"])
                opt.update(model, grads)
                mx.eval(model.trainable_parameters(), opt.state, value, norm)
                if not math.isfinite(value.item() + norm.item()):
                    raise FloatingPointError("Non-finite training loss or gradient")
                total += value.item() * len(idx)
            val = validate(model, valid, ids)
            record = {
                "name": candidate["name"],
                "trainable": count,
                "epoch": epoch,
                "train_loss": total / len(order),
                "valid": val,
            }
            print(record, flush=True)
            history.append(record)
            rank = (val["macro_f1"], -val["loss"])
            if best is None or rank > best[0]:
                best = (rank, record)
                write_json(out / "adapter_config.json", adapter)
                mx.save_safetensors(
                    str(out / "adapters.safetensors"),
                    dict(tree_flatten(model.trainable_parameters())),
                )
        remove_lora_layers(model)
    return history, best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="work/adapters")
    parser.add_argument("--results-dir", type=Path, default=Path("work/results"))
    args = parser.parse_args()
    start = time.monotonic()
    model, tokenizer = open_model(args.model)
    ids = label_tokens(tokenizer)
    valid_rows = read_rows("valid")
    train, valid = encode_splits(model, tokenizer, read_rows("train"), valid_rows)
    baseline = validate(model, valid, ids)
    print("Base validation", baseline, flush=True)
    base_replay = verify_forward(model, valid_rows, valid, ids, args.model)
    history, chosen = search(model, train, valid, ids, args.output)
    load_adapters(model, args.output)
    model.eval()
    tuned_replay = verify_forward(model, valid_rows, valid, ids, args.model, args.output)
    replay = {"base": base_replay, "tuned": tuned_replay}
    print("Full vs cached validation", replay, flush=True)
    result = {
        "config": CONFIG,
        "replay": replay,
        "label_tokens": ids.tolist(),
        "base_valid": baseline,
        "epochs": history,
        "selected": chosen,
        "device": mx.device_info()["device_name"],
        "peak_mlx_bytes": mx.get_peak_memory(),
        "seconds": time.monotonic() - start,
    }
    write_json(args.results_dir / "training.json", result)
    print("Selected", chosen, flush=True)


if __name__ == "__main__":
    main()
