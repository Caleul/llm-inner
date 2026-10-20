"""Execute a standalone closed all-entry owner against its original fixed-N model."""
import argparse,json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import digest,timed
from qwen_validation_gpu_lock import acquire
from qwen_independent_selection_certificate import certify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','reference','output'):p.add_argument(name,type=Path)
    p.add_argument('--rows',type=int,nargs='+',default=[0,1,17,12345,65535,65536,131072,248319]);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.candidate/'emission.json').read_text());reference=json.loads(a.reference.with_suffix('.json').read_text());binary=a.candidate/'context'
    if meta['status']!='compiled-unvalidated' or meta['independentEntries']!=248320 or meta['positions']!=reference['positions'] or meta['checkpointConfigSha256']!=reference['checkpointConfigSha256'] or digest(binary)!=meta['binarySha256'] or digest(a.reference)!=reference['referenceSha256'] or digest(a.candidate/'context.rs')!=meta['sourceSha256'] or reference['originalModelCallCrosscheck']['divergences'] or reference['gatedDeltaPackedEffective'] is not False:raise ValueError('Pinned all-entry executable and actual original-model reference required')
    if len(set(a.rows))!=len(a.rows) or any(not 0<=row<248320 for row in a.rows):raise ValueError('Distinct valid scalar entries required')
    certificate=certify((a.candidate/'context.rs').read_text(),'qwen_math_owner')
    with np.load(a.reference) as z:x=z['inputF32'];gold=z['expected'].astype(np.uint32)<<16
    n=meta['positions'];cases=reference['cases']
    if x.dtype!=np.float32 or x.shape!=(cases,n*5120) or gold.shape!=(cases,248320):raise ValueError('Complete original same-N embedding corpus required')
    gpu_lock,serialization=acquire()
    raw,joint_run=timed([str(binary.resolve())],data=x.tobytes(),stderr_path=a.output/'joint.log',timeout=1800)
    actual=np.frombuffer(raw,dtype=np.uint32).reshape(gold.shape);errors=int(np.count_nonzero(actual!=gold));np.savez_compressed(a.output/'joint.npz',inputF32=x,actualF32Words=actual,expectedF32Words=gold)
    report={'scope':'Actual standalone joint all-coordinate execution and independent entry replays, original same-N corpus; partial context domain only','positions':n,'cases':cases,'vocabulary':248320,'decoderLayers':64,'jointComparisons':int(gold.size),'jointDivergences':errors,'binarySha256':meta['binarySha256'],'referenceSha256':reference['referenceSha256'],'checkpointConfigSha256':meta['checkpointConfigSha256'],'jointRun':joint_run,'gpuSerialization':serialization,'conditionalEntryEquivalenceCertificate':certificate,'allIndependentEntriesReexecuted':False,'fullContextDomainAdmitted':False}
    result=a.output/'result.json';result.write_text(json.dumps(report,indent=2)+'\n')
    if errors:raise ValueError('Actual joint owner diverges; scalar entry admission prohibited')
    # Select two genuinely different finite reference outputs, then revisit A.
    finite=np.isfinite(gold.view(np.float32)).all(axis=1)
    candidates=[i for i in range(cases) if finite[i] and len(np.unique(gold[i,a.rows]))>1]
    if len(candidates)<2:raise ValueError('Two distinct finite scalar-output cases required')
    first=candidates[0];second=next((i for i in candidates[1:] if not np.array_equal(gold[i,a.rows],gold[first,a.rows])),None)
    if second is None:raise ValueError('Different actual independent outputs required')
    indices=[first,second,first]
    raw,scalar_run=timed([str(binary.resolve()),'--logits',','.join(map(str,a.rows))],data=x[indices].tobytes(),stderr_path=a.output/'scalar.log',timeout=1800)
    scalar=np.frombuffer(raw,dtype=np.uint32).reshape(len(indices),len(a.rows));expected=gold[indices][:,a.rows]
    scalar_errors=int(np.count_nonzero(scalar!=expected));np.savez_compressed(a.output/'scalar.npz',inputF32=x[indices],actualF32Words=scalar,expectedF32Words=expected)
    report.update(independentRows=a.rows,independentCaseIndices=indices,independentComparisons=int(scalar.size),independentDivergences=scalar_errors,independentRun=scalar_run,independentInputChangeAndRevisitPassed=scalar_errors==0,allEntryCoordinatesCertifiedForTestedCorpus=scalar_errors==0 and meta['entryMachineAudit']['everyRowConstantCorrect'])
    result.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({key:report[key] for key in ('positions','jointComparisons','jointDivergences','independentCaseIndices','independentComparisons','independentDivergences','allEntryCoordinatesCertifiedForTestedCorpus')}))
    if scalar_errors:raise ValueError('Actual independent entry diverges')


if __name__=='__main__':main()
