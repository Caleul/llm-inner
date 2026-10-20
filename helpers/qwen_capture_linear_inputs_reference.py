"""Native complete first-layer QKV/Z/A/B from original embedding corpus."""
import argparse
import hashlib
import importlib.metadata
import os
import json
import statistics
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from qwen_q4_checkpoint import QwenQ4Checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','corpus','output'):p.add_argument(key,type=Path)
    p.add_argument('--benchmark-repeats',type=int,default=5)
    p.add_argument('--positions',type=int,default=1)
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--context-input',action='store_true')
    p.add_argument('--normalize-qkv',action='store_true')
    p.add_argument('--delta',action='store_true')
    p.add_argument('--attention-output',action='store_true')
    p.add_argument('--complete-layer',action='store_true');a=p.parse_args()
    if a.complete_layer and not a.attention_output:raise ValueError('Complete layer requires complete attention')
    if a.attention_output and not a.delta:raise ValueError('Attention output requires closed delta')
    if a.delta and not a.normalize_qkv:raise ValueError('Delta requires Q/K normalization')
    if a.benchmark_repeats<1:raise ValueError('Repeated benchmark required')
    if not 1<=a.positions<=262144:raise ValueError('Complete context geometry required')
    if not 0<=a.layer<64 or (a.layer+1)%4==0:raise ValueError('Actual linear decoder layer required')
    if a.delta and os.environ.get('MLX_GDN_PACKED')!='0':raise ValueError('Original native delta kernel must be explicitly selected')
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.corpus) as corpus:x=corpus['inputF32' if 'inputF32' in corpus else 'inputs']
    width=a.positions*5120 if a.context_input else 5120
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=width:raise ValueError('Complete input corpus required')
    if a.positions>1 and not a.context_input:
        x=np.stack([np.roll(x,-t,axis=0) for t in range(a.positions)],axis=1).reshape(len(x),-1)
    hashes={};prefix=f'language_model.model.layers.{a.layer}.'
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        def tensor(name):
            data,start,info=reader.tensors[name];raw=bytes(data[start:start+info['data_offsets'][1]-info['data_offsets'][0]])
            hashes[name]=hashlib.sha256(raw).hexdigest();dt={'BF16':'<u2','U32':'<u4'}[info['dtype']]
            v=mx.array(np.frombuffer(raw,dtype=dt).copy().reshape(info['shape']))
            return v.view(mx.bfloat16) if info['dtype']=='BF16' else v
        gamma=tensor(prefix+'input_layernorm.weight')
        matrices=[tuple(tensor(prefix+'linear_attn.in_proj_'+name+'.'+suffix) for suffix in ('weight','scales','biases')) for name in ('qkv','z','a','b')]
        if a.normalize_qkv:
            from mlx_lm.models.gated_delta import normalize_qk
            conv=nn.Conv1d(10240,10240,4,bias=False,groups=10240)
            conv.weight=tensor(prefix+'linear_attn.conv1d.weight')
        if a.delta:
            from mlx_lm.models.gated_delta import gated_delta_update
            alog=tensor(prefix+'linear_attn.A_log');dtbias=tensor(prefix+'linear_attn.dt_bias')
        if a.attention_output:
            from mlx_lm.models.qwen3_next import Qwen3NextRMSNormGated
            gate_norm=Qwen3NextRMSNormGated(128);gate_norm.weight=tensor(prefix+'linear_attn.norm.weight')
            out_matrix=tuple(tensor(prefix+'linear_attn.out_proj.'+suffix) for suffix in ('weight','scales','biases'))
        if a.complete_layer:
            from mlx_lm.models.activations import swiglu
            post_gamma=tensor(prefix+'post_attention_layernorm.weight')
            mlp_matrices={name:tuple(tensor(prefix+'mlp.'+name+'_proj.'+suffix) for suffix in ('weight','scales','biases')) for name in ('gate','up','down')}
        def forward(row):
            norm=mx.fast.rms_norm(mx.array(row.reshape(a.positions,5120)).astype(mx.bfloat16),gamma,1e-6)
            ys=[mx.quantized_matmul(norm,*matrix,transpose=True,bits=4,group_size=64) for matrix in matrices]
            if a.normalize_qkv:
                value=ys[0].reshape(1,a.positions,10240)
                value=nn.silu(conv(mx.concatenate([mx.zeros((1,3,10240),dtype=mx.bfloat16),value],axis=1)))
                q,k,v=mx.split(value,[2048,4096],axis=-1)
                q,k=normalize_qk(q.reshape(1,a.positions,16,128),k.reshape(1,a.positions,16,128),inv_scale=128**-0.5,eps=1e-6)
                if a.delta:
                    out,_=gated_delta_update(q,k,v.reshape(1,a.positions,48,128),ys[2].reshape(1,a.positions,48),ys[3].reshape(1,a.positions,48),alog,dtbias,None,use_kernel=True)
                    if a.attention_output:
                        gated=gate_norm(out,ys[1].reshape(1,a.positions,48,128))
                        ys=[mx.quantized_matmul(gated.reshape(a.positions,6144),*out_matrix,transpose=True,bits=4,group_size=64)]
                    else:
                        ys=[out.reshape(a.positions,6144),ys[1]]
                else:
                    ys[0]=mx.concatenate([q.reshape(a.positions,2048),k.reshape(a.positions,2048),v.reshape(a.positions,6144)],axis=-1)
            if a.complete_layer:
                h=mx.array(row.reshape(a.positions,5120)).astype(mx.bfloat16)+ys[0]
                post=mx.fast.rms_norm(h,post_gamma,1e-6)
                gate=mx.quantized_matmul(post,*mlp_matrices['gate'],transpose=True,bits=4,group_size=64)
                up=mx.quantized_matmul(post,*mlp_matrices['up'],transpose=True,bits=4,group_size=64)
                activated=swiglu(gate,up)
                down=mx.quantized_matmul(activated,*mlp_matrices['down'],transpose=True,bits=4,group_size=64)
                ys=[h+down]
            return mx.concatenate(ys,axis=-1).view(mx.uint16)
        expected=[]
        for row in x:
            y=forward(row);mx.eval(y);expected.append(np.array(y).reshape(-1))
        durations=[]
        for _ in range(a.benchmark_repeats):
            start=time.monotonic()
            for row in x:y=forward(row);mx.eval(y)
            durations.append(time.monotonic()-start)
    np.savez(a.output/'reference.npz',inputF32=x,expected=np.array(expected,dtype=np.uint16))
    report={'scope':'Complete first decoder layer from embeddings, not whole model' if a.complete_layer else ('Complete first linear attention from embeddings, not whole model' if a.attention_output else ('Original-input first linear attention through delta, not whole model' if a.delta else 'Complete first-layer QKV/Z/A/B, not whole model')),'wholeModelAdmitted':False,'normalizedQkv':a.normalize_qkv,'delta':a.delta,'attentionOutput':a.attention_output,'completeLayer':a.complete_layer,'cases':len(x),'outputsPerCase':5120 if a.attention_output else (12288 if a.delta else 16480),'sequenceLength':1,
        'backend':'MLX Metal BF16 RMS/Q4 native shape-selected projection','mlxVersion':importlib.metadata.version('mlx'),'tensorSha256':hashes,
        'corpusSha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),'benchmark':{'seconds':durations,'medianSeconds':statistics.median(durations),'scope':'Python calls and GPU synchronization included; host copies excluded'}}
    report['sequenceLength']=a.positions
    report['layerIndex']=a.layer
    report['inputContextAlreadyAssembled']=a.context_input
    report['outputsPerCase']*=a.positions
    if a.delta:
        import mlx_lm.models.gated_delta as delta_module
        report['originalDeltaKernel']=not getattr(delta_module,'_ENABLE_GDN_PACKED',False)
        report['gatedDeltaSourceSha256']=hashlib.sha256(Path(delta_module.__file__).read_bytes()).hexdigest()
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
