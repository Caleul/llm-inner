"""Measure the actual native all64 model on a pinned embedding corpus."""
import argparse,hashlib,importlib.metadata,json,os,time
from pathlib import Path
import numpy as np
os.environ.setdefault('MLX_GDN_PACKED','0')
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models import gated_delta,qwen3_5,qwen3_next,base


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(1024*1024):h.update(block)
    return h.hexdigest()


GPU_LOCK=None

def main():
    global GPU_LOCK
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference','output'):p.add_argument(name,type=Path)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--case-indices',type=int,nargs='+');a=p.parse_args()
    if a.repeats<2:raise ValueError('Cold and repeated complete forwards required')
    r=json.loads(a.reference.with_suffix('.json').read_text())
    if digest(a.reference)!=r['referenceSha256'] or digest(a.checkpoint/'config.json')!=r['checkpointConfigSha256']:raise ValueError('Pinned reference/checkpoint required')
    if r['decoderLayers']!=64 or r['vocabulary']!=248320 or r['originalModelCallCrosscheck']['divergences'] or getattr(gated_delta,'_ENABLE_GDN_PACKED',None) is not False:raise ValueError('Original actual64-layer reference required')
    for module in (gated_delta,qwen3_5,qwen3_next,base):
        if digest(module.__file__)!=r['referenceSources'][module.__name__]['sha256']:raise ValueError('Native reference backend changed')
    with np.load(a.reference) as z:x=z['inputF32'];gold=z['expected']
    n=r['positions'];cases=r['cases']
    if x.dtype!=np.float32 or x.shape!=(cases,n*5120) or gold.dtype!=np.uint16 or gold.shape!=(cases,248320):raise ValueError('Complete original embedding corpus required')
    from qwen_benchmark_cases import select
    x,gold,case_scope=select(x,gold,a.case_indices);cases=len(x)
    a.output.mkdir(parents=True,exist_ok=True)
    from qwen_validation_gpu_lock import acquire
    GPU_LOCK,gpu_lock_meta=acquire()
    model,_=load_model(a.checkpoint,lazy=True);seconds=[];outputs=[];errors=0
    for case,row in enumerate(x):
        samples=[];values=[]
        for repeat in range(a.repeats):
            start=time.monotonic()
            embedding=mx.array(row.reshape(1,n,5120)).astype(mx.bfloat16)
            result=model(mx.zeros((1,n),dtype=mx.int32),cache=None,input_embeddings=embedding)[:,-1,:]
            mx.eval(result)
            if result.dtype!=mx.bfloat16 or result.shape!=(1,248320):raise ValueError('Actual model output contract changed')
            words=np.array(result.view(mx.uint16)).reshape(-1);host_f32_words=words.astype(np.uint32)<<16;samples.append(time.monotonic()-start);errors+=int(np.count_nonzero(words!=gold[case]));values.append(words)
        seconds.append(samples);outputs.append(values)
    actual=np.array(outputs,dtype=np.uint16);np.savez_compressed(a.output/'actual.npz',inputF32=x,actualF32Words=actual.astype(np.uint32)<<16)
    report={'scope':'Actual native model __call__, all64 layers and all last-position logits; fixed context, no session cache','positions':n,'decoderLayers':64,'vocabulary':248320,'cases':cases,'repeats':a.repeats,'forwardSeconds':seconds,'comparisons':int(actual.size),'divergences':errors,'inputF32WordsSha256':hashlib.sha256(x.view(np.uint32).tobytes()).hexdigest(),'referenceSha256':r['referenceSha256'],'checkpointConfigSha256':r['checkpointConfigSha256'],'gatedDeltaPackedEffective':False,'gatedDeltaPackedEnvironment':os.environ.get('MLX_GDN_PACKED'),'mlxVersion':importlib.metadata.version('mlx'),'mlxLmVersion':importlib.metadata.version('mlx-lm'),'referenceSources':r['referenceSources'],'gpuSerialization':gpu_lock_meta,'hostF32OutputReadbackIncluded':True,'timingScope':'Host F32 embeddings to host F32 last-position logits: includes upload/cast, complete actual model call, synchronization, host readback and BF16-to-F32 word expansion; excludes input parsing and stdout serialization','mlxMemory':{'peakBytes':mx.get_peak_memory(),'activeBytes':mx.get_active_memory(),'cacheBytes':mx.get_cache_memory(),'scope':'MLX allocation accounting, not physical RSS'}}
    report.update(case_scope)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'comparisons':report['comparisons'],'divergences':errors,'firstForwardSeconds':seconds[0][0],'warmMedianSeconds':float(np.median(np.array(seconds)[:,1:]))}))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
