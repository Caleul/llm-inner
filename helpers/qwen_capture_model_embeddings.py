"""Capture the actual entire loaded model from original BF16 embeddings."""
import argparse,hashlib,importlib.metadata,json,time,os,resource,platform
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model
from mlx_lm.models import gated_delta,qwen3_5
from qwen_metal_memory import allocated_bytes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','corpus','output'):p.add_argument(key,type=Path)
    p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);mx.set_default_device(mx.gpu);model,_=load_model(a.checkpoint,lazy=True)
    with np.load(a.corpus) as r:x=r['inputF32']
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=5120:raise ValueError('Complete original5120 embedding inputs required')
    if a.repeats<1:raise ValueError('Positive corpus repeat count required')
    original_cases=len(x);x=np.tile(x,(a.repeats,1))
    expected=[];seconds=[];host_seconds=[];metal_bytes=[];dummy=mx.zeros((1,1),dtype=mx.int32)
    for i,row in enumerate(x):
        values=mx.array(row).astype(mx.bfloat16).reshape(1,1,5120);start=time.monotonic();out=model(dummy,cache=None,input_embeddings=values);mx.eval(out);seconds.append(time.monotonic()-start)
        if out.shape!=(1,1,248320) or out.dtype!=mx.bfloat16:raise ValueError('Complete actual model output geometry/dtype changed')
        words=np.array(out.view(mx.uint16)).reshape(248320)
        host_words=words.astype(np.uint32)<<16
        if host_words.shape!=(248320,):raise ValueError('Complete host output required')
        expected.append(words);host_seconds.append(time.monotonic()-start);metal_bytes.append(allocated_bytes())
        print(json.dumps({'case':i+1,'total':len(x),'seconds':seconds[-1]}),flush=True)
    np.savez(a.output/'reference.npz',inputF32=x,expected=np.array(expected,dtype=np.uint16))
    report={'scope':'Actual entire loaded Qwen3.8-27B Q4 Model __call__, original embedding inputs, one position','wholeContextAdmitted':False,'cases':len(x),'coordinates':248320,'layers':64,'dtype':'BF16','backend':'MLX Metal actual loaded Model __call__, cache=None','mlxVersion':importlib.metadata.version('mlx'),'mlxLmVersion':importlib.metadata.version('mlx-lm'),'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),'corpusSha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),'nativeSeconds':seconds,'referenceSha256':hashlib.sha256((a.output/'reference.npz').read_bytes()).hexdigest()}
    report['referenceSources']={module.__name__:{'path':module.__file__,'sha256':hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()} for module in (gated_delta,qwen3_5)}
    report['gatedDeltaPackedEnvironment']=os.environ.get('MLX_GDN_PACKED','1')
    report['gatedDeltaPackedEffective']=getattr(gated_delta,'_ENABLE_GDN_PACKED',None)
    report['originalCases']=original_cases;report['corpusRepeats']=a.repeats
    report['nativeHostOutputSeconds']=host_seconds
    report['metalAllocatedBytesAfterForward']=metal_bytes
    report['metalAllocationScope']='Metal device currentAllocatedSize sampled after each complete forward; resources, not physical residency or peak'
    report['peakRssBytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024)
    report['mlxMemory']={'peakBytes':mx.get_peak_memory(),'activeBytes':mx.get_active_memory(),'cacheBytes':mx.get_cache_memory(),'scope':'MLX allocator resources; not process RSS'}
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'captured','cases':len(x),'coordinates':248320,'scope':report['scope']}))

if __name__=='__main__':main()
