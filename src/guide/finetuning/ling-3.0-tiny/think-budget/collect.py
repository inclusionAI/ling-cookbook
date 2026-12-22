"""Collect matched greedy generations under all three strategies."""
import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import random
import re
import time

CFG = json.loads(Path(__file__).with_name('config.json').read_text())


def number(s):
    # Strict numeric answer. Never take a number from an unfinished calculation.
    s = s.strip().replace('−', '-')
    m = re.fullmatch(r'\$?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\.?%?', s)
    if m:
        try:
            return Decimal(m[1].replace(',', ''))
        except InvalidOperation:
            pass


def extract(text, arm):
    if '####' in text:
        text = text.rsplit('####', 1)[-1]
    elif arm:
        return None
    return number(text.strip().replace('**', ''))


def questions(root):
    import pyarrow.parquet as pq
    rng = random.Random(CFG['seed'])
    out = []
    seen = set()
    for split in ('train', 'test'):
        rows = pq.read_table(next((Path(root)/'main').glob(split+'-*.parquet'))).to_pylist()
        order = list(range(len(rows)))
        rng.shuffle(order)
        for j, i in enumerate(order[:CFG[split] + (CFG['val'] if split == 'train' else 0)]):
            q = rows[i]['question'].strip()
            assert q not in seen
            seen.add(q)
            gold = number(rows[i]['answer'].split('####')[-1])
            assert gold is not None
            out.append(dict(id=f'{split}-{i}', split='val' if j>=CFG['train'] else split,
                            question=q, gold=str(gold)))
    return out


def prompt(tok, q, arm):
    return tok.apply_chat_template([{'role':'user','content':q+'\n'+CFG['budgets'][arm][1]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=CFG['solver'])
    p.add_argument('--data', help='GSM8K snapshot root. Run this step once to prepare questions.')
    p.add_argument('--tp', type=int, default=2)
    p.add_argument('--out', type=Path, default=Path('run'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / 'questions.jsonl'
    if args.data:
        source.write_text(''.join(json.dumps(r)+'\n' for r in questions(args.data)))
        return
    from vllm import LLM, SamplingParams
    rows = [json.loads(s) for s in source.read_text().splitlines()]
    engine = LLM(model=args.model, tensor_parallel_size=args.tp, dtype='bfloat16',
                 max_model_len=1024, max_num_seqs=64, seed=CFG['seed'],
                 enable_prefix_caching=False, enforce_eager=True,
                 gpu_memory_utilization=.88, limit_mm_per_prompt={'image':0,'video':0})
    tok = engine.get_tokenizer()
    for arm, (cap, _) in enumerate(CFG['budgets']):
        path = args.out/f'arm{arm}.jsonl'
        done = [json.loads(x)['id'] for x in path.read_text().splitlines()] if path.exists() else []
        assert done == [x['id'] for x in rows[:len(done)]]
        params = SamplingParams(temperature=0, max_tokens=cap)
        with path.open('a',encoding='utf-8') as f:
            for i in range(len(done), len(rows), CFG['batch']):
                batch = rows[i:i+CFG['batch']]
                inputs = [prompt(tok,r['question'],arm) for r in batch]
                t0 = time.perf_counter()
                answers = engine.generate(inputs, params, use_tqdm=False)
                elapsed = time.perf_counter()-t0
                hits = 0
                for r, ans in zip(batch, answers, strict=True):
                    seq = ans.outputs[0]
                    value = extract(seq.text,arm)
                    ok = value == Decimal(r['gold'])
                    hits += ok
                    f.write(json.dumps(dict(**r, arm=arm, text=seq.text, correct=ok,
                                            tokens=len(seq.token_ids), prompt_tokens=len(ans.prompt_token_ids),
                                            batch_seconds=elapsed, capped=seq.finish_reason=='length'))+'\n')
                f.flush()
                print(arm, i+len(batch), hits, round(elapsed,2), flush=True)


if __name__ == '__main__':
    main()
