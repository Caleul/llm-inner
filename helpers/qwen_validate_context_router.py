"""Replay the actual direct router against original references at each bound N."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed,digest
from qwen_validation_gpu_lock import acquire


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('references',type=Path);p.add_argument('output',type=Path);p.add_argument('--lengths',type=int,nargs='+',required=True);p.add_argument('--independent-cases',type=int,nargs='*',default=[0]);p.add_argument('--rows',type=int,nargs='*',default=[0,1,17,12345,65535,65536,131072,248319]);p.add_argument('--repeats',type=int,default=1);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--joint-case-indices',type=int,nargs='+');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.candidate/'emission.json').read_text());binary=a.candidate/'context'
    if m['status']!='compiled-unvalidated' or digest(binary)!=m['binarySha256'] or sorted(a.lengths)!=m['routing']['boundLengths']:raise ValueError('Exact compiled route bindings required')
    from qwen_independent_selection_certificate import certify
    source=(a.candidate/'context.rs').read_text()
    if digest(a.candidate/'context.rs')!=m['sourceSha256']:raise ValueError('Compiled owning source changed')
    selection={str(n):certify(source,f'qwen_n{n}_math_owner') for n in a.lengths}
    report={'independentSelectionCertificates':selection,'scope':'Actual direct router, all joint logits and sampled independently replayed entries; partial fixed-context coverage only','fullDomainAdmitted':False,'allIndependentEntriesNumericallyValidated':False,'binarySha256':m['binarySha256'],'routing':m['routing'],'lengths':{}}
    GPU_LOCK,serialization=acquire();report['gpuSerialization']=serialization
    for n in a.lengths:
        ref=a.references/f'n{n}'/'native'/'reference.npz';rm=json.loads(ref.with_suffix('.json').read_text())
        if rm['positions']!=n or digest(ref)!=rm['referenceSha256'] or rm['checkpointConfigSha256']!=m['checkpointConfigSha256'] or rm['originalModelCallCrosscheck']['divergences']:raise ValueError('Exact original-model reference required')
        with np.load(ref) as z:x=z['inputF32'];gold=z['expected'].astype(np.uint32)<<16
        if x.dtype!=np.float32 or x.shape!=(rm['cases'],n*5120):raise ValueError('Complete actual embeddings required')
        if a.joint_case_indices is not None and a.independent_cases and a.rows:raise ValueError('Performance sampling must not relabel independent certification cases')
        from qwen_benchmark_cases import select
        x,gold,case_scope=select(x,gold,a.joint_case_indices)
        folder=a.output/f'n{n}';folder.mkdir(exist_ok=True)
        measured_input=np.repeat(x,a.repeats,axis=0);measured_gold=np.repeat(gold,a.repeats,axis=0)
        raw,metrics=timed([str(binary.resolve()),str(n)],data=measured_input.tobytes(),stderr_path=folder/'joint.log',timeout=a.timeout)
        actual=np.frombuffer(raw,dtype=np.uint32).reshape(measured_gold.shape);bad=actual!=measured_gold
        durations=[json.loads(line)['forwardSeconds'] for line in (folder/'joint.log').read_text().splitlines() if line.startswith('{')]
        if a.repeats<1 or len(durations)!=len(measured_input):raise ValueError('Every complete repeated forward timing required')
        result={'cases':len(x),'repeats':a.repeats,'positions':n,'decoderLayers':64,'vocabulary':248320,'forwardSeconds':durations,'hostF32OutputReadbackIncluded':True,'jointComparisons':int(bad.size),'jointDivergences':int(bad.sum()),'jointFirstDivergences':np.argwhere(bad)[:12].tolist(),'run':metrics,'referenceSha256':rm['referenceSha256'],'inputWordsSha256':hashlib.sha256(x.view(np.uint32).tobytes()).hexdigest(),'independentCases':a.independent_cases,'independentRows':a.rows,'independentComparisons':0,'independentDivergences':0,'independentRuns':{}}
        np.savez_compressed(folder/'joint.npz',inputF32=x,actualF32Words=actual,expectedF32Words=measured_gold)
        for row in a.rows:
            if not 0<=row<248320 or any(not 0<=case<rm['cases'] for case in a.independent_cases):raise ValueError('Actual valid entry/case required')
            raw,metrics=timed([str(binary.resolve()),str(n),'--logit',str(row)],data=x[a.independent_cases].tobytes(),stderr_path=folder/f'row{row}.log',timeout=a.timeout)
            words=np.frombuffer(raw,dtype=np.uint32);expected=gold[a.independent_cases,row]
            if words.shape!=expected.shape:raise ValueError('Every independent case required')
            result['independentComparisons']+=int(words.size);result['independentDivergences']+=int((words!=expected).sum());result['independentRuns'][str(row)]={'run':metrics,'actualWords':words.tolist(),'expectedWords':expected.tolist()}
        result['fixedLengthAdmitted']=result['jointDivergences']==result['independentDivergences']==0
        result.update(case_scope)
        result['allEntryCoordinatesCertifiedForTestedCorpus']=result['fixedLengthAdmitted'] and m['entryMachineAuditPerLength'][str(n)]['everyRowConstantCorrect']
        result['certificateScope']='Joint all-coordinate execution plus input-only machine bindings and identical mathematical prefix; sampled independent replays are additional checks, not exhaustive row reexecution';report['lengths'][str(n)]=result
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'positions':n,'jointComparisons':result['jointComparisons'],'jointDivergences':result['jointDivergences'],'independentComparisons':result['independentComparisons'],'independentDivergences':result['independentDivergences']}),flush=True)
        if not result['fixedLengthAdmitted']:raise SystemExit(1)

if __name__=='__main__':main()
