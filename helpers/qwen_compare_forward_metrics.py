"""Compare independently captured, parity-checked T1 forward measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import digest


def statistics(values):
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=1 or not len(a) or not np.all(np.isfinite(a)) or np.any(a<=0):
        raise ValueError('Positive finite inference durations required')
    return {'count':len(a),'medianSeconds':float(np.median(a)),
            'meanSeconds':float(a.mean()),'p95Seconds':float(np.percentile(a,95)),
            'minimumSeconds':float(a.min()),'maximumSeconds':float(a.max())}


def compare(compiled,reference,warmup):
    c=json.loads((compiled/'result.json').read_text());r=json.loads((reference/'reference.json').read_text())
    if c['divergences'] or c['comparisonBits']!=32 or c['nonBf16OutputWords']:
        raise ValueError('Complete32-bit compiled parity required')
    if r.get('gatedDeltaPackedEffective') is not False:
        raise ValueError('Original reference gated-delta kernel must be selected explicitly')
    with np.load(compiled/'actual.npz') as a,np.load(reference/'reference.npz') as b:
        if not np.array_equal(a['inputF32'].view(np.uint32),b['inputF32'].view(np.uint32)):
            raise ValueError('Measured input sequences differ')
        expected=b['expected'].astype(np.uint32)<<16
        if expected.shape[1]!=248320 or not np.array_equal(a['actualF32Words'],expected):
            raise ValueError('All original-reference output words must match')
        forwards=len(expected);comparisons=int(expected.size)
    ct=c['forwardSeconds'];rt=r['nativeHostOutputSeconds']
    if len(ct)!=forwards or len(rt)!=forwards or warmup<1 or warmup>=forwards:
        raise ValueError('Matching forward traces with a separate warmup section required')
    cs=statistics(ct[warmup:]);rs=statistics(rt[warmup:])
    report={'scope':'T1 stateless original embeddings; all248320 outputs on host; not prefill or generation throughput',
            'wholeContextAdmitted':False,'independentLogitFunctionsAdmitted':False,
            'sameInputSequence':True,'comparisonBits':32,'comparisons':comparisons,'divergences':0,
            'warmupForwards':warmup,'compiledFirstForwardSeconds':ct[0],
            'nativeFirstForwardSeconds':rt[0],'compiledWarm':cs,'nativeWarm':rs,
            'compiledOverNativeMedianRatio':cs['medianSeconds']/rs['medianSeconds'],
            'compiledProcessMetrics':c['metrics'],'nativeAllocatorMetrics':r['mlxMemory'],
            'memoryComparable':False,'memoryReason':'Process RSS/footprint excludes some GPU and file-backed accounting; MLX allocator bytes describe another scope. No RAM advantage admitted.',
            'compiledBinaryBytes':c['binaryBytes'],'compiledBinarySha256':c['binarySha256'],
            'referenceSources':r['referenceSources'],
            'inputCorpusSha256':r['corpusSha256'],
            'evidenceSha256':{'compiledResult':digest(compiled/'result.json'),'referenceResult':digest(reference/'reference.json')},
            'conditions':'Goal GPU jobs and compilation were run sequentially; ordinary OS/application background activity remains.'}
    if 'metalAllocatedBytesAfterForward' in c and 'metalAllocatedBytesAfterForward' in r:
        ca=c['metalAllocatedBytesAfterForward'];ra=r['metalAllocatedBytesAfterForward']
        if len(ca)!=forwards or len(ra)!=forwards or any(v<1 for v in ca+ra):
            raise ValueError('Matching positive system resource allocation traces required')
        report['sameMetalResourceMetric']={'compiledWarmMedianBytes':float(np.median(ca[warmup:])),
            'nativeWarmMedianBytes':float(np.median(ra[warmup:])),
            'compiledMaximumAfterForwardBytes':max(ca),'nativeMaximumAfterForwardBytes':max(ra),
            'scope':'Same Metal currentAllocatedSize property after a complete forward; allocated resources, not physical residency or peak'}
    if 'peakRssBytes' in r:report['nativePeakRssBytes']=r['peakRssBytes']
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('compiled','reference','output'):p.add_argument(name,type=Path)
    p.add_argument('--warmup-forwards',type=int,default=43)
    a=p.parse_args();report=compare(a.compiled,a.reference,a.warmup_forwards)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
