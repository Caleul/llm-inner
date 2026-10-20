"""Compare complete all-logit fixed-context forwards with matching native runs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_compare_forward_metrics import statistics
from qwen_self_contained_run import digest


def compare(compiled,native):
    c=json.loads((compiled/'result.json').read_text());r=json.loads((native/'result.json').read_text())
    if c['divergences'] or r['divergences'] or c['traceBoundaries'] or r['gatedDeltaPackedEffective'] is not False:raise ValueError('Untraced executable parity and original native backend required')
    for key in ('positions','decoderLayers','cases','repeats','vocabulary','referenceSha256','checkpointConfigSha256','inputF32WordsSha256','referenceSources'):
        if c[key]!=r[key]:raise ValueError('Complete measured scope differs: '+key)
    if c['decoderLayers']!=64 or c['vocabulary']!=248320 or c['repeats']<2:raise ValueError('Repeated all-logit forwards required')
    shape=(c['cases']*c['repeats'],248320)
    with np.load(compiled/'actual.npz') as a,np.load(native/'actual.npz') as b:
        x=a['inputF32'];y=b['inputF32']
        input_shape=(c['cases'],c['positions']*5120)
        if x.dtype!=np.float32 or y.dtype!=np.float32 or x.shape!=input_shape or y.shape!=input_shape or not np.array_equal(x.view(np.uint32),y.view(np.uint32)) or hashlib.sha256(x.view(np.uint32).tobytes()).hexdigest()!=c['inputF32WordsSha256']:raise ValueError('Actual measured original input words differ')
        actual=a['actualF32Words'];expected=a['expectedF32Words'];original=b['actualF32Words'].reshape(shape)
        if actual.shape!=shape or expected.shape!=shape or actual.dtype!=np.uint32 or original.dtype!=np.uint32 or not np.array_equal(actual,expected) or not np.array_equal(actual,original):raise ValueError('Every measured output word must match')
    ct=np.array(c['forwardSeconds']).reshape(c['cases'],c['repeats']);rt=np.array(r['forwardSeconds'])
    if ct.shape!=rt.shape or not np.isfinite(ct).all() or not np.isfinite(rt).all() or (ct<=0).any() or (rt<=0).any():raise ValueError('Matching positive complete forward durations required')
    cs=statistics(ct[:,1:].ravel().tolist());rs=statistics(rt[:,1:].ravel().tolist())
    return {'scope':'All64 layers, all248320 last-position logits, original embeddings; fixed context without session cache or boundary tracing','positions':c['positions'],'cases':c['cases'],'repeats':c['repeats'],'comparisons':int(actual.size),'divergences':0,'compiledWarm':cs,'nativeWarm':rs,'compiledOverNativeMedianRatio':cs['medianSeconds']/rs['medianSeconds'],'compiledFirstForwardSeconds':float(ct[0,0]),'nativeFirstForwardSeconds':float(rt[0,0]),'compiledBinaryBytes':c['binaryBytes'],'compiledBinarySha256':c['binarySha256'],'compiledProcessMetrics':c['run'],'nativeProcessMetrics':json.loads((native/'process-metrics.json').read_text()),'nativeAllocatorMetrics':r['mlxMemory'],'memoryComparable':False,'memoryReason':'Process RSS and footprint versus native GPU allocation accounting are distinct; no physical RAM advantage inferred','throughputScope':'Complete fixed-context forwards only; no autoregressive tokens/s or isolated prefill claim','fullContextDomainAdmitted':False,'allIndependentEntriesAdmitted':False,'referenceSources':c['referenceSources'],'evidenceSha256':{'compiledResult':digest(compiled/'result.json'),'nativeResult':digest(native/'result.json')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('compiled','native','output'):p.add_argument(name,type=Path)
    a=p.parse_args();report=compare(a.compiled,a.native);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
