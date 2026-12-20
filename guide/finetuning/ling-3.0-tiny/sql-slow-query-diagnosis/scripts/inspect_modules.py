"""上机核对线性层后缀和数量。"""
import argparse
from collections import Counter

from common import MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="eager", device_map="auto",
    )
    counts = Counter(name.rsplit(".", 1)[-1] for name, layer in model.named_modules()
                     if isinstance(layer, torch.nn.Linear))
    for suffix, count in counts.most_common():
        print(f"{suffix:32} {count:6}")
    print("线性层总数", counts.total())


if __name__ == "__main__":
    main()
