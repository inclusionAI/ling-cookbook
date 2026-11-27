"""Merge a verified F16 GGUF LoRA into stock Q4 GGUF projection tensors locally.

For a matched comparison, export both scale 0 and 1 with the same inputs.
All tensors outside the adapter stay byte-identical in both outputs.
"""
import argparse
from pathlib import Path

import gguf
import numpy as np


def merge(base_path, adapter_path, output, scale):
    if output.exists():
        raise FileExistsError(output)
    base = gguf.GGUFReader(base_path)
    lora = gguf.GGUFReader(adapter_path)
    arch = base.fields["general.architecture"].contents()
    if arch != lora.fields["general.architecture"].contents():
        raise ValueError("Base and adapter architectures differ")
    alpha = lora.fields["adapter.lora.alpha"].contents()
    suffix_a, suffix_b = ".lora_a", ".lora_b"
    a_map = {t.name.removesuffix(suffix_a):t.data for t in lora.tensors if t.name.endswith(suffix_a)}
    b_map = {t.name.removesuffix(suffix_b):t.data for t in lora.tensors if t.name.endswith(suffix_b)}
    if set(a_map) != set(b_map) or 2*len(a_map) != len(lora.tensors) or not a_map:
        raise ValueError("Expected paired LoRA A and B matrices")
    if not set(a_map) <= {t.name for t in base.tensors}:
        raise ValueError("Missing base projection tensor")

    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    writer = gguf.GGUFWriter(partial, arch=arch, endianess=base.endianess)
    for name, field in base.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        if name == "general.alignment":
            writer.data_alignment = field.contents()
        value_type = field.types[0]
        subtype = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), value_type, sub_type=subtype)

    changed_shapes = {}
    for tensor in base.tensors:
        if tensor.name in a_map:
            a, b = a_map[tensor.name], b_map[tensor.name]
            shape = (b.shape[0], a.shape[1])
            if a.shape[0] != b.shape[1] or shape != tuple(reversed(tensor.shape)):
                raise ValueError(f"LoRA shape mismatch for {tensor.name}")
            changed_shapes[tensor.name] = shape
            writer.add_tensor_info(tensor.name, shape, np.dtype("float16"), 2*np.prod(shape),
                                   gguf.GGMLQuantizationType.F16)
        else:
            writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype,
                                   tensor.data.nbytes, tensor.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in base.tensors:
        if tensor.name not in changed_shapes:
            writer.write_tensor_data(tensor.data, tensor_endianess=base.endianess)
            continue
        a, b = a_map[tensor.name], b_map[tensor.name]
        projection = gguf.dequantize(tensor.data, tensor.tensor_type)
        if scale:
            projection = projection + (b.astype(np.float32) @ a.astype(np.float32)) * (scale*alpha/a.shape[0])
        new = np.ascontiguousarray(projection, dtype=np.float16)
        if not np.isfinite(new).all():
            raise ValueError(f"Non-finite merged projection {tensor.name}")
        writer.write_tensor_data(new)
    writer.close()
    partial.rename(output)
    print(f"wrote {output.name} at scale={scale:+g}; {len(changed_shapes)} F16 projections",
          flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scale", type=float, choices=(0.,1.), required=True)
    args=p.parse_args()
    merge(args.base, args.adapter, args.output, args.scale)
