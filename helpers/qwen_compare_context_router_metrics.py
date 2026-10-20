"""Compare actual public compiled router calls with original native model calls."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_compare_forward_metrics import statistics
from qwen_self_contained_run import digest


def compare(compiled,native,n,candidate):
    whole=json.loads((compiled/'result.json').read_text());c=whole['lengths'][str(n)];r=json.loads((native/'result.json').read_text());meta=json.loads((candidate/'emission.json').read_text())
    if c['jointDivergences'] or r['divergences'] or not c['hostF32OutputReadbackIncluded'] or not r.get('hostF32OutputReadbackIncluded') or r['gatedDeltaPackedEffective'] is not False:raise ValueError('Matching host-output scope and executable parity required')
    for key in ('positions','cases','repeats','decoderLayers','vocabulary','referenceSha256'):
        if c[key]!=r[key]:raise ValueError('Measured scope differs: '+key)
    if c.get('selectedCaseIndices',list(range(c['cases'])))!=r.get('selectedCaseIndices',list(range(r['cases']))):raise ValueError('Measured corpus selection differs')
    if c['inputWordsSha256']!=r['inputF32WordsSha256'] or meta['checkpointConfigSha256']!=r['checkpointConfigSha256'] or whole['binarySha256']!=meta['binarySha256'] or c['repeats']<2:raise ValueError('Pinned repeated original-input model scope required')
    shape=(c['cases']*c['repeats'],248320)
    with np.load(compiled/f'n{n}'/'joint.npz') as a,np.load(native/'actual.npz') as b:
        x=a['inputF32'];y=b['inputF32']
        if x.dtype!=np.float32 or y.dtype!=np.float32 or x.shape!=(c['cases'],n*5120) or y.shape!=x.shape or not np.array_equal(x.view(np.uint32),y.view(np.uint32)) or hashlib.sha256(x.view(np.uint32).tobytes()).hexdigest()!=c['inputWordsSha256']:raise ValueError('Actual original input words differ')
        actual=a['actualF32Words'];gold=a['expectedF32Words'];original=b['actualF32Words'].reshape(shape)
        if actual.dtype!=np.uint32 or original.dtype!=np.uint32 or actual.shape!=shape or gold.shape!=shape or not np.array_equal(actual,gold) or not np.array_equal(actual,original):raise ValueError('Every measured output word must match')
    ct=np.array(c['forwardSeconds']).reshape(c['cases'],c['repeats']);rt=np.array(r['forwardSeconds'])
    if rt.shape!=ct.shape or not np.isfinite(ct).all() or not np.isfinite(rt).all() or (ct<=0).any() or (rt<=0).any():raise ValueError('Matching complete forward durations required')
    cs=statistics(ct[:,1:].ravel().tolist());rs=statistics(rt[:,1:].ravel().tolist())
    return {'processWallTimingsComparable':False,'nativeProcessWallIncludesGpuLockWaitSeconds':r.get('gpuSerialization',{}).get('waitSeconds',0),'nativeProcessWallScope':'Includes input loading, GPU lock wait, model call corpus and compressed result serialization; compare only forward timings','compiledProcessWallScope':'Includes executable startup, wire input/output and complete call corpus; compare only forward timings','selectedCaseIndices':c.get('selectedCaseIndices',list(range(c['cases']))),'sourceCorpusCases':c.get('sourceCorpusCases',c['cases']),'sampledPerformanceCorpus':c.get('sampledPerformanceCorpus',False),'scope':'Complete actual public compiled router versus original model __call__: host F32 embeddings to host F32 all248320 last-position logits; no session state or boundary tracing','positions':n,'cases':c['cases'],'repeats':c['repeats'],'comparisons':int(actual.size),'divergences':0,'compiledWarm':cs,'nativeWarm':rs,'compiledOverNativeMedianRatio':cs['medianSeconds']/rs['medianSeconds'],'compiledFirstForwardSeconds':float(ct[0,0]),'nativeFirstForwardSeconds':float(rt[0,0]),'fixedContextProcessingTokensPerSecond':{'compiled':n/cs['medianSeconds'],'native':n/rs['medianSeconds'],'scope':'Full fixed-N recomputation; not incremental generation or sampled autoregressive throughput'},'compiledBinaryBytes':(candidate/'context').stat().st_size,'compiledBinarySha256':meta['binarySha256'],'compiledProcessMetrics':c['run'],'nativeProcessMetrics':json.loads((native/'process-metrics.json').read_text()),'nativeAllocatorMetrics':r['mlxMemory'],'physicalMemoryAdvantageAdmitted':False,'fullContextDomainAdmitted':False,'generationMetricsAvailable':False,'referenceSources':r['referenceSources'],'referenceSha256':r['referenceSha256'],'checkpointConfigSha256':r['checkpointConfigSha256'],'inputWordsSha256':c['inputWordsSha256'],'evidenceSha256':{'compiledResult':digest(compiled/'result.json'),'nativeResult':digest(native/'result.json')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('compiled','native','candidate','output'):p.add_argument(name,type=Path)
    p.add_argument('--positions',type=int,required=True);a=p.parse_args();report=compare(a.compiled,a.native,a.positions,a.candidate);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
