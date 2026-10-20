"""Capture all actual decoder boundaries and original model last-position logits."""
import argparse,hashlib,importlib.metadata,json,os,time
from pathlib import Path
import numpy as np
os.environ.setdefault('MLX_GDN_PACKED','0')
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models import gated_delta,qwen3_5,qwen3_next,base

GPU_LOCK=None


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()


def main():
    global GPU_LOCK
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','output'):p.add_argument(name,type=Path)
    p.add_argument('--positions',type=int,default=13);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if not 1<=a.positions<262144:raise ValueError('Complete supported context required')
    if getattr(gated_delta,'_ENABLE_GDN_PACKED',None) is not False:raise ValueError('Original native GDN kernel required')
    with np.load(a.corpus) as z:x=z['inputF32' if 'inputF32' in z else 'inputs']
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=5120:raise ValueError('Complete embedding corpus required')
    n=a.positions;sequences=np.stack([np.roll(x,-i,axis=0) for i in range(n)],axis=1)
    if n>1:
        probe=sequences[:1].copy();probe[:,-1]=x[1];sequences=np.concatenate([sequences,sequences[:1],probe],axis=0)
    from qwen_validation_gpu_lock import acquire
    GPU_LOCK,gpu_lock_meta=acquire()
    model,_=load_model(a.checkpoint,lazy=True);text_model=getattr(model,"language_model",model);layers=text_model.model.layers
    if len(layers)!=64:raise ValueError('Actual64-layer checkpoint required')
    boundaries=[];logits=[];durations=[];original_check={'comparisons':0,'divergences':0,'cases':0,'scope':'Complete corpus: captured native decoder stages versus actual loaded model __call__'}
    for case,row in enumerate(sequences):
        v=mx.array(row).astype(mx.bfloat16).reshape(1,n,5120);y=v;start=time.monotonic();outputs=[]
        for layer in layers:
            y=layer(y,mask=None if layer.is_linear else base.create_attention_mask(y,cache=None),cache=None)
            mx.eval(y)
            if y.dtype!=mx.bfloat16 or y.shape!=(1,n,5120):raise ValueError('Native decoder geometry/dtype changed')
            outputs.append(np.array(y.view(mx.uint16)).reshape(-1))
        # Original LM projection uses all N vectors before selecting the last.
        complete=text_model.lm_head(text_model.model.norm(y));mx.eval(complete)
        if complete.dtype!=mx.bfloat16 or complete.shape!=(1,n,248320):raise ValueError('Native final projection geometry/dtype changed')
        words=np.array(complete[:,-1,:].view(mx.uint16)).reshape(-1)
        durations.append(time.monotonic()-start);boundaries.append(outputs);logits.append(words)
        original=model(mx.zeros((1,n),dtype=mx.int32),cache=None,input_embeddings=v);mx.eval(original)
        actual=np.array(original[:,-1,:].view(mx.uint16)).reshape(-1)
        original_check['comparisons']+=int(words.size);original_check['divergences']+=int(np.count_nonzero(words!=actual));original_check['cases']+=1
        if original_check['divergences']:raise ValueError('Native boundary pipeline differs from actual model call')
        print(json.dumps({'case':case+1,'cases':len(sequences),'seconds':durations[-1]}),flush=True)
    b=np.array(boundaries,dtype=np.uint16);last=np.array(logits,dtype=np.uint16)
    causal=[bool(np.array_equal(b[-2,i,:-5120],b[-1,i,:-5120])) for i in range(64)] if n>1 else None
    target=a.output/'reference.npz';np.savez_compressed(target,inputF32=sequences.reshape(len(sequences),-1),decoderBoundaries=b,expected=last)
    report={'scope':'All actual64 decoder boundaries and248320 last-position logits, fixed context; native reference only','wholeModelCompiledAdmitted':False,'positions':n,'cases':len(sequences),'decoderLayers':64,'vocabulary':248320,'finalProjectionVectorCount':n,'originalModelCallCrosscheck':original_check,'causalPrefixInvariantPerLayer':causal,'nativeBoundaryCaptureSeconds':durations,'timingScope':'Per-layer synchronization and host boundary extraction; diagnostic, not equivalent throughput benchmark','gatedDeltaPackedEffective':False,'gatedDeltaPackedEnvironment':os.environ.get('MLX_GDN_PACKED'),'checkpointConfigSha256':digest(a.checkpoint/'config.json'),'corpusSha256':digest(a.corpus),'referenceSha256':digest(target),'mlxVersion':importlib.metadata.version('mlx'),'mlxLmVersion':importlib.metadata.version('mlx-lm'),'referenceSources':{m.__name__:{'path':m.__file__,'sha256':digest(Path(m.__file__))} for m in (gated_delta,qwen3_5,qwen3_next,base)},'mlxMemory':{'peakBytes':mx.get_peak_memory(),'activeBytes':mx.get_active_memory(),'cacheBytes':mx.get_cache_memory(),'scope':'MLX allocations, not physical RSS'}}
    report['gpuSerialization']=gpu_lock_meta
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'reference':str(target),'cases':len(sequences),'positions':n,'originalModelCallCrosscheck':original_check,'allDecoderCausalProbes':all(causal) if causal is not None else None}),flush=True)

if __name__=='__main__':main()
