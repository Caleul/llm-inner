"""Validate compiled original-input all64 model and optional decoder boundary trace."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','reference','output'):p.add_argument(name,type=Path)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--case-indices',type=int,nargs='+')
    a=p.parse_args()
    if a.repeats<1:raise ValueError('Positive complete-forward repeat count required')
    a.output.mkdir(parents=True,exist_ok=True);m=json.loads((a.candidate/'emission.json').read_text());r=json.loads(a.reference.with_suffix('.json').read_text())
    if m['status']!='compiled-unvalidated' or m['decoderLayers']!=64 or m['positions']!=r['positions'] or m['checkpointConfigSha256']!=r['checkpointConfigSha256']:raise ValueError('Complete compatible executable model required')
    if digest(a.candidate/'context')!=m['binarySha256'] or digest(a.reference)!=r['referenceSha256'] or r['gatedDeltaPackedEffective'] is not False or r['originalModelCallCrosscheck']['divergences']:raise ValueError('Pinned candidate and original native reference required')
    with np.load(a.reference) as z:
        x=z['inputF32'];gold=z['expected'].astype(np.uint32)<<16
        boundaries=z['decoderBoundaries'].astype(np.uint32)<<16 if m['traceBoundaries'] else None
    n=r['positions'];cases=r['cases'];width=n*5120
    if x.dtype!=np.float32 or x.shape!=(cases,width) or gold.shape!=(cases,248320):raise ValueError('Complete embeddings and all248320 logits required')
    expected=np.concatenate([boundaries.reshape(cases,-1),gold],axis=1) if boundaries is not None else gold
    from qwen_benchmark_cases import select
    x,expected,case_scope=select(x,expected,a.case_indices)
    gold=gold[case_scope['selectedCaseIndices']];cases=len(x)
    from qwen_validation_gpu_lock import acquire
    gpu_lock,gpu_lock_meta=acquire()
    original_input=x
    if a.repeats>1:
        x=np.repeat(x,a.repeats,axis=0);expected=np.repeat(expected,a.repeats,axis=0)
    raw,run=timed([str((a.candidate/'context').resolve())],data=x.tobytes(),stderr_path=a.output/'run.log',timeout=900)
    actual=np.frombuffer(raw,dtype=np.uint32).reshape(expected.shape);bad=actual!=expected
    layer_errors=[int(bad[:,i*width:(i+1)*width].sum()) for i in range(64)] if boundaries is not None else None
    offset=64*width if boundaries is not None else 0;logit_errors=int(bad[:,offset:].sum())
    durations=[]
    for line in (a.output/'run.log').read_text().splitlines():
        if line.startswith('{'):durations.append(json.loads(line)['forwardSeconds'])
    report={'scope':'All64 compiled decoder layers and every last-position logit from original embeddings; fixed context only','positions':n,'decoderLayers':64,'cases':cases,'repeats':a.repeats,'vocabulary':248320,'traceBoundaries':m['traceBoundaries'],'comparisons':int(bad.size),'divergences':int(bad.sum()),'decoderDivergencesPerLayer':layer_errors,'logitComparisons':int(gold.size)*a.repeats,'logitDivergences':logit_errors,'firstDivergences':np.argwhere(bad)[:12].tolist(),'compiledFixedContextAdmitted':not bool(bad.any()),'fullContextDomainAdmitted':False,'allIndependentEntriesAdmitted':False,'binaryBytes':(a.candidate/'context').stat().st_size,'binarySha256':m['binarySha256'],'inputF32WordsSha256':hashlib.sha256(original_input.view(np.uint32).tobytes()).hexdigest(),'referenceSources':r['referenceSources'],'referenceSha256':r['referenceSha256'],'checkpointConfigSha256':m['checkpointConfigSha256'],'run':run,'forwardSeconds':durations,'gpuSerialization':gpu_lock_meta,'timingScope':'Diagnostic traced/untraced complete model call; one corpus, not equivalent throughput comparison'}
    report.update(case_scope,hostF32OutputReadbackIncluded=True)
    np.savez_compressed(a.output/'actual.npz',inputF32=original_input,actualF32Words=actual,expectedF32Words=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('positions','comparisons','divergences','logitComparisons','logitDivergences','decoderDivergencesPerLayer','run')}))
    if bad.any():raise SystemExit(1)

if __name__=='__main__':main()
