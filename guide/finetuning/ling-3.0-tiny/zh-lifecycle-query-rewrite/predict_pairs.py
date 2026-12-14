"""Generate paired rewrites from dialogue only. No corpus or labels are read."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from time import monotonic

from evaluate import DECODE, digest, generator, read_json, read_jsonl, write_json, write_jsonl


def predict(args):
    from peft import PeftModel
    from train_qlora import MODEL_REVISION, SYSTEM_PROMPT, load_base, prompt_ids, setup_gpu

    selection = read_json(args.selection)
    adapter_hash = digest(args.adapter / 'adapter_model.safetensors')
    if (selection['model_revision'] != MODEL_REVISION or selection['system_prompt'] != SYSTEM_PROMPT
            or selection['model_index_sha256'] != digest(args.model / 'model.safetensors.index.json')
            or selection['adapter_sha256'] != adapter_hash or selection['decode'] != DECODE):
        raise ValueError('Base model, weights or generation protocol differ from selection')
    inputs = read_jsonl(args.inputs)
    if (not inputs or len({row['id'] for row in inputs}) != len(inputs)
            or any(set(row) != {'id', 'history', 'follow_up'} for row in inputs)):
        raise ValueError('Expected unique dialogue IDs, history and follow_up only')
    args.output.mkdir(parents=True, exist_ok=False)
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    device = torch.cuda.get_device_properties(0)
    if torch.cuda.mem_get_info()[0] < 13 * 1024**3:
        raise RuntimeError('Need 13 GiB free including headroom')
    torch.cuda.set_per_process_memory_fraction(11 * 1024**3 / device.total_memory, 0)
    model, tokenizer = load_base(args.model)
    batches = defaultdict(list)
    for row in inputs:
        tokens = prompt_ids(tokenizer, row)
        if not 0 < len(tokens) <= 512:
            raise ValueError(f"Invalid prompt length: {row['id']}")
        batches[len(tokens)].append((row['id'], tokens))
    report = {'inputs_sha256': digest(args.inputs), 'adapter_sha256': adapter_hash,
              'model_revision': MODEL_REVISION, 'model_index_sha256': selection['model_index_sha256'],
              'gpu': device.name, 'decode': DECODE, 'max_input': max(batches), 'n': len(inputs), 'arms': {}}
    for method in ('base', 'v1'):
        if method == 'v1':
            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        model.eval()
        generate = generator(model, tokenizer, torch, DECODE)
        started = monotonic()
        by_id = {}
        for length, group in sorted(batches.items()):
            for start in range(0, len(group), DECODE['batch_size']):
                subset = group[start:start + DECODE['batch_size']]
                outputs = generate([pair[1] for pair in subset])
                for (ident, tokens), query in zip(subset, outputs, strict=True):
                    by_id[ident] = query
            print(method, length, len(by_id), round(monotonic() - started, 1), flush=True)
        target = args.output / f'{method}.jsonl'
        write_jsonl(target, [{'id': row['id'], 'rewrite': by_id[row['id']]} for row in inputs])
        report['arms'][method] = {'sha256': digest(target), 'seconds': round(monotonic() - started, 2),
                                  'peak_reserved_mib': round(torch.cuda.max_memory_reserved() / 1024**2),
                                  'peak_allocated_mib': round(torch.cuda.max_memory_allocated() / 1024**2)}
        write_json(args.output / 'run.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'selection', 'model', 'adapter', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    predict(parser.parse_args())
