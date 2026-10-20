"""Independent MLX all48 A/B heads, Softplus and beta; one-position QMV."""
import argparse
import hashlib
import importlib.metadata
import json
import time
import resource
import statistics
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from qwen_q4_checkpoint import QwenQ4Checkpoint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('embedding_corpus',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--full-decay',action='store_true')
    parser.add_argument('--benchmark-repeats',type=int,default=0)
    args=parser.parse_args();
    if args.benchmark_repeats<0:raise ValueError('Invalid repeat count')
    args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.embedding_corpus) as corpus:inputs=corpus['inputs' if 'inputs' in corpus else 'inputF32']
    if inputs.dtype!=np.float32 or inputs.ndim!=2 or inputs.shape[1]!=5120:raise ValueError('Complete original embedding corpus required')
    prefix='language_model.model.layers.0.';expected=[];hashes={}
    with QwenQ4Checkpoint(args.checkpoint) as reader:
        def tensor(name):
            data,start,info=reader.tensors[name];count=int(np.prod(info['shape']));dtype={'U32':'<u4','BF16':'<u2'}[info['dtype']]
            raw=bytes(data[start:start+count*np.dtype(dtype).itemsize]);hashes[name]=hashlib.sha256(raw).hexdigest()
            value=mx.array(np.frombuffer(raw,dtype=dtype).copy().reshape(info['shape']))
            return value.view(mx.bfloat16) if info['dtype']=='BF16' else value
        gamma=tensor(prefix+'input_layernorm.weight');bias=tensor(prefix+'linear_attn.dt_bias')
        alog=tensor(prefix+'linear_attn.A_log') if args.full_decay else None
        matrices={name:tuple(tensor(prefix+'linear_attn.in_proj_'+name+suffix) for suffix in ('.weight','.scales','.biases')) for name in ('a','b')}
        def forward(embedding):
            normalized=mx.fast.rms_norm(mx.array(embedding[None]).astype(mx.bfloat16),gamma,1e-6)
            projected={name:mx.quantized_matmul(normalized,*matrix,transpose=True,bits=4,group_size=64) for name,matrix in matrices.items()}
            if args.full_decay:
                from mlx_lm.models.gated_delta import compute_g
                decay=compute_g(alog,projected['a'],bias)
                return mx.concatenate([decay,mx.sigmoid(projected['b']).astype(mx.float32)],axis=-1).view(mx.uint32)
            return mx.concatenate([nn.softplus(projected['a']+bias),mx.sigmoid(projected['b'])],axis=-1).view(mx.uint16)
        for embedding in inputs:
            output=forward(embedding);mx.eval(output);expected.append(np.array(output).reshape(-1))
        durations=[]
        for repeat in range(args.benchmark_repeats):
            started=time.monotonic()
            for embedding in inputs:
                output=forward(embedding);mx.eval(output)
            durations.append(time.monotonic()-started)
    np.savez(args.output/'reference.npz',inputs=inputs,expected=np.array(expected,dtype=np.uint32 if args.full_decay else np.uint16))
    report={'scope':'Native first-layer full decay and beta from original embeddings; not whole model' if args.full_decay else 'Native first-layer Softplus and beta from original embeddings; not whole model',
        'wholeModelAdmitted':False,'fullDecay':args.full_decay,'backend':'MLX Apple Metal BF16 RMS/QMV/Softplus/sigmoid','mlxVersion':importlib.metadata.version('mlx'),
        'cases':len(inputs),'outputCoordinates':96,'sequenceLength':1,'tensorSha256':hashes,
        'embeddingCorpusSha256':hashlib.sha256(args.embedding_corpus.read_bytes()).hexdigest(),
        'warmBenchmark':{'repeats':args.benchmark_repeats,'batchCaseCount':len(inputs),'seconds':durations,
            'medianSeconds':statistics.median(durations) if durations else None,'scope':'Same one-position gate prefix, no session cache; Python construction and GPU synchronization included, host output copy excluded'},
        'processPeakRssBytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
