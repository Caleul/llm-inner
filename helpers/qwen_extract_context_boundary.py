"""Export a pinned actual model boundary for incremental context compilation."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_self_contained_run import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','reference','output'):p.add_argument(key,type=Path)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--layer',type=int);group.add_argument('--prefix-layers',type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);m=json.loads(a.reference.with_suffix('.json').read_text())
    check=m['originalModelCallCrosscheck']
    if m['referenceSha256']!=digest(a.reference) or m['gatedDeltaPackedEffective'] is not False or check['cases']!=m['cases'] or check['divergences'] or check['comparisons']!=m['cases']*248320:raise ValueError('Complete actual model crosscheck and pinned boundary reference required')
    if digest(a.checkpoint/'config.json')!=m['checkpointConfigSha256']:raise ValueError('Checkpoint config changed')
    n=m['positions'];cases=m['cases']
    with np.load(a.reference) as z:
        original=z['inputF32'];b=z['decoderBoundaries']
        if original.dtype!=np.float32 or original.shape!=(cases,n*5120) or b.dtype!=np.uint16 or b.shape!=(cases,64,n*5120):raise ValueError('Complete original embeddings and all64 boundaries required')
        if a.layer is not None:
            index=a.layer
            if not 0<=index<64 or index%4==3:raise ValueError('Actual linear layer index required')
            x=original if index==0 else (b[:,index-1].astype(np.uint32)<<16).view(np.float32);expected=b[:,index]
            report={'scope':'Actual loaded linear decoder input and output extracted from original model context replay','layerIndex':index,'sequenceLength':n,'normalizedQkv':True,'delta':True,'attentionOutput':True,'completeLayer':True,'originalDeltaKernel':True,'tensorSha256':{}}
            with QwenQ4Checkpoint(a.checkpoint) as reader:
                prefix=f'language_model.model.layers.{index}.'
                for tensor,(data,start,info) in reader.tensors.items():
                    if tensor.startswith(prefix):
                        size=info['data_offsets'][1]-info['data_offsets'][0];report['tensorSha256'][tensor]=hashlib.sha256(memoryview(data)[start:start+size]).hexdigest()
            causal=m['causalPrefixInvariantPerLayer'][index] if n>1 else False
        else:
            count=a.prefix_layers
            if not 1<=count<=64:raise ValueError('Complete ordered prefix required')
            x=original;expected=b[:,count-1];index=count-1;causal=m['causalPrefixInvariantPerLayer'][index] if n>1 else False
            report={'scope':'Actual ordered decoder prefix extracted from complete original model replay; not benchmark','layer':0,'prefixLayers':count,'repeats':1,'nativeSeconds':[],'nativeHostWithF32WordsSeconds':[],'causalPrefixInvariant':causal}
        target=a.output/'reference.npz';np.savez(target,inputF32=x,expected=expected)
    report.update(causalPrefixInvariant=causal,wholeModelAdmitted=False,positions=n,cases=cases,gatedDeltaPackedEffective=False,checkpointConfigSha256=m['checkpointConfigSha256'],referenceSources=m['referenceSources'],parentReferenceSha256=m['referenceSha256'],referenceSha256=digest(target),backend='MLX Metal actual loaded DecoderLayer, from original model checked complete corpus',mlxVersion=m['mlxVersion'],mlxLmVersion=m['mlxLmVersion'])
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'layer':a.layer,'prefixLayers':a.prefix_layers,'positions':n,'cases':cases,'parentReferenceSha256':m['referenceSha256']}))

if __name__=='__main__':main()
