"""Offline regression test with small random weights, never used for scoring."""

import tempfile
from pathlib import Path

import mlx.core as mx
from common import CONFIG, last, stream_layers
from mlx import nn
from mlx_lm.models.bailing_moe_v3 import Model, ModelArgs
from mlx_lm.tuner.utils import load_adapters
from train import logits, search


def main():
    mx.random.seed(10)
    model = Model(
        ModelArgs(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=128,
            moe_intermediate_size=128,
            moe_shared_expert_intermediate_size=128,
            num_attention_heads=1,
            num_experts=4,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            kv_lora_rank=64,
            q_lora_rank=64,
        )
    )
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and model.quant_predicate(p, m),
    )
    model.freeze()
    model.eval()
    tokens = mx.random.randint(0, 128, shape=(12, 17))
    ends = mx.array([16, 15, 11] * 4)
    ids = mx.arange(32, 38)
    y = mx.arange(12) % 6
    # A separate instance is consumed by the layer-by-layer pass.
    clone = Model(model.args)
    clone.eval()
    clone.model.word_embeddings = model.model.word_embeddings
    clone.model.layers = list(model.layers)
    x, _ = stream_layers(clone, [(tokens, ends)], 23)[0]
    expected = last(model(tokens), ends)[:, ids]
    cached = logits(model, x, ends, ids)
    mx.eval(expected, cached)
    assert mx.allclose(cached, expected, atol=1e-4).item()
    with tempfile.TemporaryDirectory() as directory:
        CONFIG["epochs"] = 1
        search(model, (x, ends, y), (x, ends, y), ids, directory)
        assert mx.allclose(last(model(tokens), ends)[:, ids], expected, atol=1e-4).item()
        load_adapters(model, Path(directory))
        model.eval()
        actual = last(model(tokens), ends)[:, ids]
        assert not mx.allclose(actual, expected, atol=1e-6).item()
        assert mx.allclose(logits(model, x, ends, ids), actual, atol=1e-4).item()
    print("PASS: forward equivalence, training, adapter removal and reload")


if __name__ == "__main__":
    main()
