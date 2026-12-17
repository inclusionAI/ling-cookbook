"""Shared prompt, scoring and local inference for the campus ticket router."""

import json
from pathlib import Path

import mlx.core as mx
from build_data import LABELS, prompt
from mlx import nn
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

CLASSES = tuple(LABELS)
CONFIG = json.loads(Path("config.json").read_text(encoding="utf-8"))


def read_rows(split):
    lines = Path(f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def open_model(directory, adapter=None):
    if not Path(directory, "model.safetensors.index.json").is_file():
        raise FileNotFoundError("Pass the local directory of the pinned MLX model.")
    mx.set_cache_limit(64 * 1024 * 1024)
    model, tokenizer = load(
        str(directory),
        lazy=True,
        adapter_path=adapter,
        tokenizer_config={"trust_remote_code": False},
    )
    model.freeze()
    model.eval()
    if len(model.layers) != 24 or model.layers[-1].is_linear:
        raise ValueError("Expected Ling-3.0-tiny with a final MLA block")
    return model, tokenizer


def label_tokens(tokenizer):
    ids = [tokenizer.encode(key, add_special_tokens=False) for key in CLASSES]
    if not all(len(v) == 1 for v in ids) or len({v[0] for v in ids}) != len(ids):
        raise ValueError("Each class must map to a unique single token")
    return mx.array([v[0] for v in ids])


def encode(tokenizer, text):
    if not text.strip() or any(mark in text for mark in ("<|", "<role>", "</role>")):
        raise ValueError("Please provide plain ticket text without control tokens")
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt(text)}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
    )
    if len(tokens) > CONFIG["max_length"]:
        raise ValueError(f"Prompt exceeds {CONFIG['max_length']} tokens; shorten the ticket.")
    return list(tokens)


def batches(tokenizer, texts):
    ids = [encode(tokenizer, text) for text in texts]
    width = max(map(len, ids))
    size = CONFIG["encode_batch"]
    for start in range(0, len(ids), size):
        block = ids[start : start + size]
        ends = mx.array([len(x) - 1 for x in block])
        padded = [x + [tokenizer.pad_token_id] * (width - len(x)) for x in block]
        yield mx.array(padded), ends


def last(hidden, ends):
    # Causal attention and right padding keep all real positions independent of padding.
    return hidden[mx.arange(len(ends)), ends]


def stream_layers(model, chunks, depth, verbose=False):
    """One pass, layer by layer, freeing used weights. Consumes the supplied model."""
    outputs = []
    for tokens, ends in chunks:
        h = model.model.word_embeddings(tokens)
        mx.eval(h)
        outputs.append((h, ends))
    model.model.word_embeddings = nn.Identity()
    for i in range(depth):
        layer = model.layers[i]
        for j, (x, ends) in enumerate(outputs):
            mask = None if layer.is_linear else create_attention_mask(x, return_array=True)
            h = layer(x, mask=mask)
            mx.eval(h)
            outputs[j] = (h, ends)
        model.layers[i] = nn.Identity()
        del layer
        mx.clear_cache()
        if verbose and (i == 0 or (i + 1) % 4 == 0 or i + 1 == depth):
            print(
                f"Processed layer {i + 1}/{depth} · peak {mx.get_peak_memory() / 1e9:.2f} GB",
                flush=True,
            )
    return outputs


def predict(model, tokenizer, texts):
    """One full forward pass from text; the caller loads a fresh model for each run."""
    label_ids = label_tokens(tokenizer)
    chunks = stream_layers(model, batches(tokenizer, texts), len(model.layers), len(texts) > 20)
    scores = []
    for h, ends in chunks:
        hidden = model.model.norm(last(h, ends))
        values = model.lm_head(hidden)[:, label_ids].astype(mx.float32)
        scores.extend(values.tolist())
    return scores


def answer(scores):
    return CLASSES[max(range(len(scores)), key=scores.__getitem__)]
