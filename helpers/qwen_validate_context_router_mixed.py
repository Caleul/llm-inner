"""Exercise the compiled public Rust router across lengths in one native process.

A test-only C bridge calls pinned mathematical regions and entry tables
after normal executable runtime initialization. The standalone model binary is not
modified and does not require this test bridge in normal execution.
"""
import argparse,hashlib,json,os,re,struct,subprocess
from pathlib import Path
import numpy as np
from qwen_self_contained_run import digest,timed
from qwen_validation_gpu_lock import acquire
from qwen_independent_selection_certificate import certify


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('references',type=Path);p.add_argument('output',type=Path);p.add_argument('--full-corpus',action='store_true');p.add_argument('--timeout',type=int,default=3600);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.candidate/'emission.json').read_text());binary=a.candidate/'context';source=a.candidate/'context.rs'
    if meta['status']!='compiled-unvalidated' or not meta.get('immutableWeightBuffersSharedAcrossLengths') or digest(binary)!=meta['binarySha256'] or digest(source)!=meta['sourceSha256']:raise ValueError('Pinned complete router with shared immutable weights required')
    symbols=subprocess.run(['nm',str(binary)],capture_output=True,text=True,check=True).stdout;addresses={}
    addresses={}
    for n in meta['routing']['boundLengths']:
        addresses[n]={}
        for label,part in ((f'qwen_n{n}_joint_region','joint'),(f'qwen_n{n}_logit_entries','entries')):
            matches=re.findall(r'^([0-9a-f]+) [A-Za-z] _'+label+r'$',symbols,re.M)
            if len(matches)!=1:raise ValueError('Exact compiled mathematical region/table required: '+label)
            addresses[n][part]=int(matches[0],16)
    from qwen_context_mixed_c_bridge import source as bridge_source
    rust=a.output/'native-test-bridge.c';library=a.output/'native-test-c-bridge.dylib'
    rust.write_text(bridge_source(addresses))
    _,compile=timed(['clang','-dynamiclib','-O2',str(rust),'-o',str(library)],stderr_path=a.output/'bridge-compile.log',timeout=120)
    frames=[];references={};arrays={};selection={}
    for n in meta['routing']['boundLengths']:
        ref=a.references/f'n{n}'/'native'/'reference.npz';rm=json.loads(ref.with_suffix('.json').read_text())
        if rm['positions']!=n or rm['checkpointConfigSha256']!=meta['checkpointConfigSha256'] or rm['originalModelCallCrosscheck']['divergences'] or digest(ref)!=rm['referenceSha256']:raise ValueError('Exact original-model same-N reference required')
        with np.load(ref) as z:x=z['inputF32'].copy();gold=z['expected'].astype(np.uint32)<<16
        arrays[n]=(x,gold);references[str(n)]={'sha256':rm['referenceSha256'],'originalModelCrosscheck':rm['originalModelCallCrosscheck']};selection[str(n)]=certify(source.read_text(),f'qwen_n{n}_math_owner')
        cases=range(len(x)) if a.full_corpus else [0]
        for case in cases:frames.append({'n':n,'case':case,'row':None,'input':x[case],'gold':gold[case]})
    for n in reversed(meta['routing']['boundLengths']):
        x,gold=arrays[n];case=4;frames.append({'n':n,'case':case,'row':None,'input':x[case],'gold':gold[case]})
        for row in (0,65535,65536,248319):frames.append({'n':n,'case':case,'row':row,'input':x[case],'gold':gold[case,row:row+1]})
    packet=b''.join(struct.pack('<III',int(f['row'] is not None),len(f['input']),f['row'] or 0)+f['input'].tobytes() for f in frames)
    GPU_LOCK,serialization=acquire();env=['env','DYLD_INSERT_LIBRARIES='+str(library.resolve())]
    raw,metrics=timed([*env,str(binary.resolve()),'1'],data=packet,stderr_path=a.output/'mixed-run.log',timeout=a.timeout)
    at=0;comparisons=0;divergences=0;results=[];actuals=[]
    for frame in frames:
        status,count=struct.unpack_from('<II',raw,at);at+=8
        item={k:frame[k] for k in ('n','case','row')}
        if 'error' in frame:
            item.update(errorStatus=status,errorCode=count,expectedError=frame['error']);bad=status!=1 or count!=frame['error'];divergences+=int(bad)
        else:
            if status!=0 or count!=len(frame['gold']):raise ValueError('Complete routed output required')
            words=np.frombuffer(raw,dtype='<u4',count=count,offset=at);at+=count*4;bad=words!=frame['gold'];comparisons+=count;divergences+=int(bad.sum());item.update(comparisons=count,divergences=int(bad.sum()));actuals.append(words.copy())
        results.append(item)
    if at!=len(raw):raise ValueError('Unexpected trailing routed output')
    report={'scope':'Actual fixed-context C ABI mathematical regions and native entry tables, mixed lengths in one process; public router separately validated, corpus only','testBridgeOnly':True,'standaloneExecutableRequiresBridge':False,'nativeBridgeAbi':'Stable C ABI matching emitted owners and entries; test-only read interposition after normal runtime initialization','binarySha256':meta['binarySha256'],'sourceSha256':meta['sourceSha256'],'bridgeSha256':digest(library),'bridgeSourceSha256':digest(rust),'functionAddresses':addresses,'fullCorpus':a.full_corpus,'comparisons':comparisons,'divergences':divergences,'frames':results,'references':references,'independentSelectionCertificates':selection,'sharedImmutableWeights':True,'persistentActivationCache':False,'compiledMixedContextExecutionAdmitted':divergences==0,'fullContextDomainAdmitted':False,'allIndependentEntriesReexecuted':False,'run':metrics,'bridgeCompile':compile,'gpuSerialization':serialization,'inputPacketSha256':hashlib.sha256(packet).hexdigest()}
    np.savez_compressed(a.output/'mixed-actual.npz',actualF32Words=np.concatenate(actuals))
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'comparisons':comparisons,'divergences':divergences,'run':metrics,'frames':len(frames)}),flush=True)
    if divergences:raise SystemExit(1)

if __name__=='__main__':main()
