"""Export the fixed Ling features once, so the small output layer can be retrained on CPU."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

from fit_dialogue import INDEX, encode
from focus_data import digest, dump, lines


def binary_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def generate(model_path, inputs, output):
    from train_qlora import setup_gpu, load_base
    if digest(model_path/'model.safetensors.index.json') != INDEX:
        raise ValueError('Unexpected model snapshot')
    rows = lines(inputs)
    if not rows or any(set(r) != {'id','turns'} for r in rows):
        raise ValueError('Only id and turns are allowed')
    if sys.byteorder != 'little':
        raise ValueError('Little-endian host required')
    torch = setup_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(11*1024**3 / torch.cuda.get_device_properties(0).total_memory,0)
    start = time.monotonic()
    model, tokenizer = load_base(model_path)
    x, m = encode(model, tokenizer, rows, torch)
    if not torch.isfinite(x).all() or not torch.isfinite(m).all() or not torch.equal(x.float().double(),x):
        raise ValueError('Invalid features or unsafe conversion')
    output.mkdir(parents=True, exist_ok=True)
    # No pickle. Row-major, first all signed prompt states and then the original logit margins.
    data = output/'states.bin'
    data.write_bytes(x.float().contiguous().numpy().tobytes() + m.contiguous().numpy().tobytes())
    metadata = dict(issues=len(rows), dim=x.shape[1], inputs=digest(inputs), states=binary_digest(data),
                    encoder=digest(Path(__file__).with_name('fit_dialogue.py')), exporter=digest(Path(__file__)),
                    index=INDEX, seconds=round(time.monotonic()-start,2),
                    peak_mib=round(torch.cuda.max_memory_reserved()/2**20))
    dump(output/'run.json',[metadata])
    print('issues',len(rows),'seconds',metadata['seconds'],'peak_mib',metadata['peak_mib'],flush=True)


def read_cache(folder, inputs, torch):
    meta, = lines(folder/'run.json')
    n, dim = 2*len(lines(inputs)), 3072
    file = folder/'states.bin'
    if (sys.byteorder != 'little' or meta['index'] != INDEX or meta['inputs'] != digest(inputs)
            or meta['issues']*2 != n or meta['dim'] != dim or meta['states'] != binary_digest(file)
            or meta['encoder'] != digest(Path(__file__).with_name('fit_dialogue.py'))
            or meta['exporter'] != digest(Path(__file__)) or file.stat().st_size != n*(dim*4+16)):
        raise ValueError('Data, encoder or feature cache mismatch')
    buf = bytearray(file.read_bytes())
    x = torch.frombuffer(buf,dtype=torch.float32,count=n*dim).reshape(n,dim).double()
    m = torch.frombuffer(buf,dtype=torch.float64,offset=n*dim*4).reshape(n,2).clone()
    if not torch.isfinite(x).all() or not torch.isfinite(m).all():
        raise ValueError('Nonfinite cache')
    return x, m


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','inputs','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    generate(args.model,args.inputs,args.output)
