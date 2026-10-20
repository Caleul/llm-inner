"""Capture actual full-attention projections, RoPE and native causal SDPA."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MLX_GDN_PACKED','0')
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models import qwen3_next,base

GPU_LOCK=None


def main():
    global GPU_LOCK
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','prefix_reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--layer',type=int,default=3)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    meta=json.loads(a.prefix_reference.with_suffix('.json').read_text());n=meta['positions']
    if meta['prefixLayers']!=a.layer or meta['gatedDeltaPackedEffective'] is not False:raise ValueError('Actual complete preceding native decoder prefix required')
    with np.load(a.prefix_reference) as r:inputs=(r['expected'].astype(np.uint32)<<16).view(np.float32)
    if hashlib.sha256(a.prefix_reference.read_bytes()).hexdigest()!=meta['referenceSha256']:raise ValueError('Prefix reference changed')
    from qwen_validation_gpu_lock import acquire
    GPU_LOCK,gpu_lock_meta=acquire()
    model,_=load_model(a.checkpoint,lazy=True);text_model=getattr(model,'language_model',model);layer=text_model.model.layers[a.layer]
    if layer.is_linear:raise ValueError('Full attention layer required')
    attn=layer.self_attn;packed=[];outputs=[];scores_list=[];probabilities=[];divergences=0
    def words(value):return np.array(value.view(mx.uint16)).reshape(-1)
    for row in inputs:
        x=layer.input_layernorm(mx.array(row).astype(mx.bfloat16).reshape(1,n,5120))
        q,_=mx.split(attn.q_proj(x).reshape(1,n,24,512),2,axis=-1)
        q=attn.rope(attn.q_norm(q).transpose(0,2,1,3))
        k=attn.rope(attn.k_norm(attn.k_proj(x).reshape(1,n,4,256)).transpose(0,2,1,3))
        v=attn.v_proj(x).reshape(1,n,4,256).transpose(0,2,1,3)
        native=mx.fast.scaled_dot_product_attention(q,k,v,scale=attn.scale,mask='causal')
        scaled=(q*mx.array(attn.scale,dtype=q.dtype)).reshape(1,4,6,n,256)
        scores=scaled@k[:,:,None].swapaxes(-1,-2)
        mask=mx.arange(n)[:,None]>=mx.arange(n)[None,:]
        masked=mx.where(mask,scores,mx.array(mx.finfo(scores.dtype).min,dtype=scores.dtype))
        probabilities_value=mx.softmax(masked,axis=-1,precise=True)
        fallback=(probabilities_value@v[:,:,None]).reshape(1,24,n,256)
        mx.eval(q,k,v,native,scores,probabilities_value,fallback)
        divergences+=int(np.count_nonzero(words(native)!=words(fallback)))
        time_major=mx.concatenate([q.transpose(0,2,1,3).reshape(n,6144),k.transpose(0,2,1,3).reshape(n,1024),v.transpose(0,2,1,3).reshape(n,1024)],axis=-1)
        packed.append(words(time_major));outputs.append(words(native.transpose(0,2,1,3)))
        scores_list.append(words(scores));probabilities.append(words(probabilities_value))
    packed=np.array(packed,dtype=np.uint16);expected=np.array(outputs,dtype=np.uint16)
    np.savez(a.output/'reference.npz',inputF32=(packed.astype(np.uint32)<<16).view(np.float32),expected=expected,scores=np.array(scores_list,dtype=np.uint16),probabilities=np.array(probabilities,dtype=np.uint16))
    report={'scope':'Actual full-attention Q/K/V after real norm, projection and nonzero RoPE; native causal SDPA and fallback equation; component only','wholeModelAdmitted':False,'layer':a.layer,'positions':n,'cases':len(inputs),'outputsPerCase':n*6144,'fallbackComparisons':int(expected.size),'fallbackDivergences':divergences,'mlxVersion':importlib.metadata.version('mlx'),'referenceSources':{m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (qwen3_next,base)},'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),'precedingPrefixReferenceSha256':hashlib.sha256(a.prefix_reference.read_bytes()).hexdigest(),'referenceSha256':hashlib.sha256((a.output/'reference.npz').read_bytes()).hexdigest()}
    report['gpuSerialization']=gpu_lock_meta
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if divergences:raise SystemExit(1)


if __name__=='__main__':main()
