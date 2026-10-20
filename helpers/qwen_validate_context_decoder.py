"""Replay a context executable against the actual native decoder and causal probes."""
import argparse
import json
import statistics
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.repeats<1:raise ValueError('Positive complete corpus repetitions required')
    metadata=json.loads(a.reference.with_suffix('.json').read_text())
    if metadata['referenceSha256']!=digest(a.reference):raise ValueError('Pinned original layer reference changed')
    if metadata['gatedDeltaPackedEffective'] is not False:raise ValueError('Original native decoder reference required')
    with np.load(a.reference) as data:x=data['inputF32'];gold=data['expected'].astype(np.uint32)<<16
    n=metadata['positions'];cases=len(x)
    if x.dtype!=np.float32 or x.shape!=(cases,n*5120) or gold.shape!=(cases,n*5120):raise ValueError('Complete original input and decoder output required')
    output,run=timed([str(a.binary.resolve())],data=np.tile(x,(a.repeats,1)).astype('<f4').tobytes(),stderr_path=a.output/'run.log',timeout=900)
    actual=np.frombuffer(output,dtype='<u4').reshape(a.repeats,cases,n*5120)
    expected=np.broadcast_to(gold,actual.shape);bad=actual!=expected
    causal=None
    if metadata['causalPrefixInvariant']:
        causal=bool(np.array_equal(actual[:,-2,:-5120],actual[:,-1,:-5120]))
        if not causal:raise ValueError('Compiled decoder violated causal prefix invariance')
    durations=[]
    for line in (a.output/'run.log').read_text().splitlines():
        if line.startswith('{'):
            record=json.loads(line)
            if 'forwardSeconds' in record:durations.append(record['forwardSeconds'])
    if durations and len(durations)!=a.repeats*cases:raise ValueError('Incomplete forward duration trace')
    warm=durations[cases:]
    report={'scope':'Actual selected decoder layer or ordered prefix; not full model','wholeModelAdmitted':False,'positions':n,'layer':metadata.get('layer',metadata.get('layerIndex')),'prefixLayers':metadata.get('prefixLayers'),'cases':cases,'repeats':a.repeats,'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'causalPrefixInvariant':causal,'binarySha256':digest(a.binary),'binaryBytes':a.binary.stat().st_size,'referenceSha256':digest(a.reference),'referenceSources':metadata['referenceSources'],'run':run,'forwardSeconds':durations,'warmupCompleteCorpora':1 if durations else 0,'warmMedianSeconds':statistics.median(warm) if warm else None,'firstForwardSeconds':durations[0] if durations else None,'timingScope':'One complete selected decoder call, GPU synchronization included; wire encode/decode excluded'}
    np.savez(a.output/'actual.npz',inputF32=x,actualF32Words=actual,expectedF32Words=gold)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('positions','comparisons','divergences','causalPrefixInvariant','warmMedianSeconds','firstForwardSeconds','run')}))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()
