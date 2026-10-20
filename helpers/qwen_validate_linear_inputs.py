"""Replay all first linear-layer projections from original inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--logits',type=int,nargs='+',help='Invoke independently bound entries in a multi-entry executable')
    a=p.parse_args()
    if a.repeats<1:raise ValueError('Positive repeat count required')
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.reference) as ref:x=ref['inputF32'].astype('<f4');expected=ref['expected'].astype(np.uint16)
    emission=json.loads((a.binary.parent/'emission.json').read_text())
    coordinates=emission['outputCoordinates']
    selected=emission.get('selectedLogitIndices')
    arguments=[]
    if a.logits is not None:
        if emission.get('independentEntries')!=248320 or selected is not None:
            raise ValueError('Independent entry selection requires the complete multi-entry executable')
        selected=a.logits;coordinates=len(selected)
        arguments=['--logits',','.join(map(str,selected))]
    if selected is not None:
        if coordinates!=len(selected) or not selected or len(set(selected))!=len(selected) or any(not isinstance(i,int) or not 0<=i<248320 for i in selected) or expected.shape!=(len(x),248320):
            raise ValueError('Selected logit functions require the complete native all-logit golden')
        expected=expected[:,selected]
    if (coordinates not in (16480,12288,5120,248320) and selected is None) or x.ndim!=2 or x.shape[1]!=5120 or expected.shape!=(len(x),coordinates):raise ValueError('Complete emitted component geometry required')
    x=np.tile(x,(a.repeats,1));expected=np.tile(expected,(a.repeats,1))
    raw,metrics=timed([str(a.binary.resolve()),*arguments],data=x.tobytes(),stderr_path=a.output/'run.log',timeout=900)
    actual=np.frombuffer(raw,dtype='<f4').reshape(expected.shape);actual_bits=actual.view(np.uint32);words=(actual_bits>>16).astype(np.uint16);bad=actual_bits!=(expected.astype(np.uint32)<<16)
    reference_metadata=a.reference.with_suffix('.json')
    normalized=json.loads(reference_metadata.read_text()).get('normalizedQkv',False) if reference_metadata.exists() else False
    report={'scope':emission['scope'],'normalizedQkv':normalized,'wholeModelAdmitted':False,
        'comparisons':int(bad.size),'divergences':int(bad.sum()),'comparisonBits':32,'nonBf16OutputWords':int(np.count_nonzero(actual_bits&0xffff)),'firstDivergences':np.argwhere(bad)[:10].tolist(),
        'sameProcessForwards':len(x),'metrics':metrics,'binaryBytes':a.binary.stat().st_size,
        'binarySha256':digest(a.binary),'referenceSha256':digest(a.reference)}
    if selected is not None:
        report['selectedLogitIndices']=selected
        report['scope']='Independent original-embedding entries for selected logits only; single position'
    if emission.get('measureForwards'):
        traces=[]
        for line in (a.output/'run.log').read_text().splitlines():
            if line.startswith('{'):
                item=json.loads(line)
                if 'forwardSeconds' in item:traces.append(float(item['forwardSeconds']))
        if len(traces)!=len(x) or any(not np.isfinite(t) or t<=0 for t in traces):
            raise ValueError('Complete positive per-forward timing required')
        report['forwardSeconds']=traces
        report['forwardTimingScope']='Owning inference function through all F32 host output words; excludes harness input conversion and output serialization'
    if emission.get('measureMetalMemory'):
        allocated=[]
        for line in (a.output/'run.log').read_text().splitlines():
            if line.startswith('{'):
                item=json.loads(line)
                if 'metalAllocatedBytes' in item:allocated.append(int(item['metalAllocatedBytes']))
        if len(allocated)!=len(x) or any(v<1 for v in allocated):
            raise ValueError('Complete positive Metal allocation trace required')
        report['metalAllocatedBytesAfterForward']=allocated
        report['metalAllocationScope']='Metal device currentAllocatedSize sampled after each complete forward; resources, not physical residency or peak'
    np.savez(a.output/'actual.npz',inputF32=x,actual=words,actualF32Words=actual_bits,expected=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()
