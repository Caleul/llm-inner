"""Compare exact, complete context decoder outputs and separately captured timings."""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen_compare_forward_metrics import statistics
from qwen_self_contained_run import digest


def compare(compiled,reference):
    c=json.loads((compiled/'result.json').read_text());r=json.loads((reference/'reference.json').read_text())
    if c['divergences'] or r['gatedDeltaPackedEffective'] is not False:raise ValueError('Compiled parity and original native backend required')
    for key in ('positions','layer','prefixLayers','cases','repeats'):
        if c[key]!=r[key]:raise ValueError('Measured scope differs: '+key)
    if c['referenceSources']!=r['referenceSources']:raise ValueError('Native reference implementation differs')
    with np.load(compiled/'actual.npz') as a,np.load(reference/'reference.npz') as b:
        shape=(c['cases'],c['positions']*5120)
        if a['inputF32'].dtype!=np.float32 or b['inputF32'].dtype!=np.float32 or a['inputF32'].shape!=shape or b['inputF32'].shape!=shape or b['expected'].dtype!=np.uint16 or b['expected'].shape!=shape:raise ValueError('Complete input and output context geometry required')
        if not np.array_equal(a['inputF32'].view(np.uint32),b['inputF32'].view(np.uint32)):raise ValueError('Measured original inputs differ')
        gold=b['expected'].astype(np.uint32)<<16
        actual=a['actualF32Words']
        if actual.shape!=(c['repeats'],*gold.shape) or not np.array_equal(actual,np.broadcast_to(gold,actual.shape)):raise ValueError('Complete measured output words differ')
    ct=c['forwardSeconds'];rt=r['nativeHostWithF32WordsSeconds'];warmup=c['cases']
    if len(ct)!=len(rt) or len(ct)!=c['cases']*c['repeats'] or c['repeats']<2:raise ValueError('Complete warmup and matching timing traces required')
    cs=statistics(ct[warmup:]);rs=statistics(rt[warmup:])
    return {'scope':'Complete selected context decoder/prefix, all positions; not whole model logits or chat','wholeModelAdmitted':False,'positions':c['positions'],'layer':c['layer'],'prefixLayers':c['prefixLayers'],'sameInputSequence':True,'comparisonBits':32,'comparisons':int(actual.size),'divergences':0,'warmupForwards':warmup,'compiledWarm':cs,'nativeWarm':rs,'compiledOverNativeMedianRatio':cs['medianSeconds']/rs['medianSeconds'],'compiledFirstForwardSeconds':ct[0],'nativeFirstForwardSeconds':rt[0],'compiledBinaryBytes':c['binaryBytes'],'compiledBinarySha256':c['binarySha256'],'compiledProcessMetrics':c['run'],'nativeProcessMetrics':json.loads((reference/'process-metrics.json').read_text()),'nativeAllocatorMetrics':r['mlxMemory'],'memoryComparable':False,'memoryReason':'Process RSS/footprint and MLX allocated GPU resources have different scopes; no physical RAM advantage inferred','referenceSources':r['referenceSources'],'conditions':'Goal GPU processes and compilation run sequentially; ordinary OS background activity remains','evidenceSha256':{'compiledResult':digest(compiled/'result.json'),'nativeResult':digest(reference/'reference.json')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('compiled','reference','output'):p.add_argument(key,type=Path)
    a=p.parse_args();report=compare(a.compiled,a.reference);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
