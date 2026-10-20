"""Replay the actual loaded Qwen decoder module, not a rebuilt operator list."""
import argparse,hashlib,importlib.metadata,json,time,os
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models import gated_delta,qwen3_5,qwen3_next,base


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','corpus','output'):p.add_argument(key,type=Path)
    p.add_argument('--layer',type=int,default=0);p.add_argument('--prefix-layers',type=int)
    p.add_argument('--positions',type=int,default=1)
    p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if not 1<=a.positions<=262144:raise ValueError('Complete causal context required')
    if a.repeats<1:raise ValueError('Positive complete corpus repetitions required')
    mx.set_default_device(mx.gpu);model,_=load_model(a.checkpoint,lazy=True)
    if not 0<=a.layer<len(model.model.layers):raise ValueError('Actual decoder index required')
    if a.prefix_layers is not None and (a.layer!=0 or not 1<=a.prefix_layers<=len(model.model.layers)):raise ValueError('Complete original ordered decoder prefix required')
    layers=model.model.layers[:a.prefix_layers] if a.prefix_layers is not None else [model.model.layers[a.layer]]
    with np.load(a.corpus) as ref:x=ref['inputF32' if 'inputF32' in ref else 'inputs'];frozen=ref['expected'] if 'expected' in ref else None
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=5120:raise ValueError('Complete one-position embedding corpus required')
    causal_check=None
    if a.positions>1:
        sequences=np.stack([np.roll(x,-position,axis=0) for position in range(a.positions)],axis=1)
        probe=sequences[:1].copy();probe[:,-1,:]=x[1]
        sequences=np.concatenate([sequences,sequences[:1],probe],axis=0)
        causal_check=(len(sequences)-2,len(sequences)-1)
        x=sequences.reshape(len(sequences),-1)
    expected=[];durations=[];host_word_durations=[]
    for row in x:
        v=mx.array(row).astype(mx.bfloat16).reshape(1,a.positions,5120);start=time.monotonic();y=v
        for layer in layers:
            mask=None if layer.is_linear else base.create_attention_mask(y,cache=None)
            y=layer(y,mask=mask,cache=None)
        mx.eval(y);durations.append(time.monotonic()-start)
        if y.dtype!=mx.bfloat16 or y.shape!=(1,a.positions,5120):raise ValueError('Actual decoder result geometry/dtype changed')
        words=np.array(y.view(mx.uint16)).reshape(-1)
        host_words=words.astype(np.uint32)<<16
        host_word_durations.append(time.monotonic()-start)
        expected.append(words)
    expected=np.array(expected,dtype=np.uint16)
    for repeat in range(1,a.repeats):
        for index,row in enumerate(x):
            v=mx.array(row).astype(mx.bfloat16).reshape(1,a.positions,5120);start=time.monotonic();y=v
            for layer in layers:
                mask=None if layer.is_linear else base.create_attention_mask(y,cache=None)
                y=layer(y,mask=mask,cache=None)
            mx.eval(y);durations.append(time.monotonic()-start)
            words=np.array(y.view(mx.uint16)).reshape(-1)
            host_words=words.astype(np.uint32)<<16
            host_word_durations.append(time.monotonic()-start)
            if not np.array_equal(words,expected[index]):raise ValueError('Repeated native decoder changed output words')
    if causal_check and not np.array_equal(expected[causal_check[0],:-5120],expected[causal_check[1],:-5120]):raise ValueError('Actual decoder violated causal prefix invariance')
    np.savez(a.output/'reference.npz',inputF32=x,expected=expected)
    report={'scope':f'Actual checkpoint ordered decoder prefix, {a.positions} positions; not whole model' if a.prefix_layers is not None else f'Actual checkpoint decoder module, selected layer, {a.positions} positions; not whole model','wholeModelAdmitted':False,'layer':a.layer,'prefixLayers':a.prefix_layers,'cases':len(x),'coordinates':a.positions*5120,'positions':a.positions,'causalPrefixInvariant':causal_check is not None,'dtype':'BF16','backend':'MLX Metal actual loaded DecoderLayer __call__',
        'mlxVersion':importlib.metadata.version('mlx'),'mlxLmVersion':importlib.metadata.version('mlx-lm'),'nativeSeconds':durations,'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),'corpusSha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),'frozenReferenceDivergences':int(np.count_nonzero(expected!=frozen)) if frozen is not None and frozen.shape==expected.shape else None}
    report['referenceSources']={module.__name__:{'path':module.__file__,'sha256':hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()} for module in (gated_delta,qwen3_5,qwen3_next,base)}
    report['gatedDeltaPackedEnvironment']=os.environ.get('MLX_GDN_PACKED','1')
    report['gatedDeltaPackedEffective']=getattr(gated_delta,'_ENABLE_GDN_PACKED',None)
    report['repeats']=a.repeats
    report['nativeHostWithF32WordsSeconds']=host_word_durations
    report['nativeHostTimingScope']='Actual native decoder and GPU synchronization through complete32bit host output words; input wire decoding excluded'
    report['mlxMemory']={'peakBytes':mx.get_peak_memory(),'activeBytes':mx.get_active_memory(),'cacheBytes':mx.get_cache_memory(),'scope':'MLX allocated GPU resources; not physical residency or process RSS'}
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
