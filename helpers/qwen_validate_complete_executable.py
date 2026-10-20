"""Replay complete joint and independent entries from the final compiled owner.

Corpus parity never establishes parity for unseen lengths or arbitrary inputs.
No layer/component diagnostic is run until a whole output divergence exists.
"""
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from qwen_build_complete_executable import sha
from qwen_validation_process_metrics import run as measured_run


def compare_words(raw,expected):
    expected=np.asarray(expected,dtype='<u4').reshape(-1)
    if not expected.size:raise ValueError('Empty corpus cannot demonstrate parity')
    actual=np.frombuffer(raw,dtype='<u4')
    if actual.size!=2*expected.size:raise ValueError('Joint and every independent output required')
    joint=actual[:expected.size];independent=actual[expected.size:]
    joint_indices=np.flatnonzero(joint!=expected)
    independent_indices=np.flatnonzero(independent!=expected)
    def details(values,indices):
        return [{'logit':int(index),'expectedWord':f'{int(expected[index]):08x}',
                 'actualWord':f'{int(values[index]):08x}'} for index in indices[:12]]
    return {'jointComparisons':int(expected.size),'jointDivergences':int(np.count_nonzero(joint!=expected)),
            'independentComparisons':int(expected.size),'independentDivergences':int(np.count_nonzero(independent!=expected)),
            'firstJointDivergences':joint_indices[:12].tolist(),
            'firstIndependentDivergences':independent_indices[:12].tolist(),
            'jointDivergenceWords':details(joint,joint_indices),
            'independentDivergenceWords':details(independent,independent_indices),
            'jointIndependentDivergences':int(np.count_nonzero(joint!=independent))}


def reference_metadata(reference):
    """Reuse verified direct whole-model captures without fabricating crosschecks."""
    import importlib.metadata
    reference=Path(reference)
    meta=json.loads(reference.with_suffix('.json').read_text())
    direct_scope='Actual entire loaded Qwen3.8-27B Q4 Model __call__, original embedding inputs, one position'
    if meta.get('scope')!=direct_scope:return meta,False
    if (meta.get('layers')!=64 or meta.get('coordinates')!=248320 or meta.get('dtype')!='BF16' or
        meta.get('backend')!='MLX Metal actual loaded Model __call__, cache=None' or
        meta.get('gatedDeltaPackedEffective') is not False or sha(reference)!=meta.get('referenceSha256')):
        raise ValueError('Original whole-model capture provenance changed')
    for package,key in (('mlx','mlxVersion'),('mlx-lm','mlxLmVersion')):
        if importlib.metadata.version(package)!=meta.get(key):
            raise ValueError('Original whole-model reference package compatibility unverified')
    sources=meta.get('referenceSources',{})
    if set(sources)!={'mlx_lm.models.gated_delta','mlx_lm.models.qwen3_5'}:
        raise ValueError('Original model implementation identities absent')
    if any(sha(value['path'])!=value['sha256'] for value in sources.values()):
        raise ValueError('Original model implementation changed')
    with np.load(reference) as data:
        if (data['inputF32'].dtype!=np.float32 or data['inputF32'].shape!=(meta['cases'],5120) or
            data['expected'].dtype!=np.uint16 or data['expected'].shape!=(meta['cases'],248320)):
            raise ValueError('Original complete model reference geometry changed')
    result=dict(meta,positions=1,decoderLayers=meta['layers'],vocabulary=meta['coordinates'])
    result['referenceMetadataSha256']=sha(reference.with_suffix('.json'))
    result['referenceCaptureKind']='directOriginalModelCall'
    return result,True


def validate(build_directory,reference,output,*,timeout=86400):
    root=Path(build_directory);reference=Path(reference);output=Path(output)
    built=json.loads((root/'executable-build-report.json').read_text())
    provenance_path=root/'build-provenance.json'
    if sha(provenance_path)!=built['buildProvenanceSha256']:raise ValueError('Compiled build provenance changed')
    provenance=json.loads(provenance_path.read_text())
    if (sha(provenance['source'])!=built['sourceSha256'] or sha(root/'Cargo.lock')!=built['dependencyLockSha256'] or
        any(sha(path)!=expected for path,expected in provenance['fixedFiles'].items())):
        raise ValueError('Compiled source or dependency identity changed')
    binary=Path(built['binary']);validator=Path(built['validationOnlyExecutable'])
    if sha(binary)!=built['binarySha256'] or sha(validator)!=built['validationExecutableSha256']:
        raise ValueError('Compiled complete executable identity changed')
    meta,direct_original_call=reference_metadata(reference)
    if (meta.get('checkpointConfigSha256')!=built.get('checkpointConfigSha256') or
        type(meta.get('cases')) is not int or meta['cases']<1 or
        type(meta.get('positions')) is not int or not 1<=meta['positions']<262144 or
        sha(reference)!=meta['referenceSha256'] or meta.get('decoderLayers')!=64 or
        meta.get('vocabulary')!=248320 or meta.get('gatedDeltaPackedEffective') is not False or
        (not direct_original_call and meta.get('originalModelCallCrosscheck',{}).get('divergences')!=0)):
        raise ValueError('Complete pinned original model reference required')
    with np.load(reference) as data:
        inputs=data['inputF32'];expected=data['expected']
    if inputs.dtype!=np.float32 or inputs.shape!=(meta['cases'],meta['positions']*5120) or expected.dtype!=np.uint16 or expected.shape!=(meta['cases'],248320):
        raise ValueError('Complete embeddings and all last-position reference logits required')
    output.mkdir(parents=True,exist_ok=True);cases=[]
    for index,(embedding,words) in enumerate(zip(inputs,expected)):
        started=time.monotonic()
        log=output/f'case-{index}.log'
        raw,metrics=measured_run([str(validator.resolve())],data=embedding.astype('<f4').tobytes(),stderr_path=log,timeout=timeout)
        if metrics['exitCode']:raise RuntimeError(f'Complete executable failed for case {index}; see {log}')
        compared=compare_words(raw,words.astype(np.uint32)<<16)
        compared['processMetrics']=metrics
        import re
        timing=re.search(r'jointSeconds=([0-9.eE+-]+) independentTotalSeconds=([0-9.eE+-]+) independentCalls=(\d+)',log.read_text())
        if not timing:raise ValueError('Separate joint and independent measurements absent')
        compared['jointSeconds']=float(timing[1]);compared['independentTotalSeconds']=float(timing[2]);compared['independentCalls']=int(timing[3])
        if compared['independentCalls']!=248320:raise ValueError('Incomplete independent-logit metrics')
        compared.update(case=index,wallSeconds=time.monotonic()-started,stderrLog=str(log),
                        outputSha256=__import__('hashlib').sha256(raw).hexdigest())
        (output/f'case-{index}.words').write_bytes(raw);cases.append(compared)
    report={'scope':'Complete model joint and every independent logit on this fixed-context corpus',
            'positions':meta['positions'],'cases':cases,'binarySha256':built['binarySha256'],
            'referenceSha256':meta['referenceSha256'],'referenceCaptureKind':meta.get('referenceCaptureKind','crosscheckedReference'),
            'referenceMetadataSha256':sha(reference.with_suffix('.json')),'binaryLogicalBytes':binary.stat().st_size,
            'binaryAllocatedBytes':binary.stat().st_blocks*512,'fullContextDomainAdmitted':False,
            'wholeTextFlowParity':False,'wholeModelParity':False,
            'corpusLogitParity':all(not case['jointDivergences'] and not case['independentDivergences'] for case in cases)}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['corpusLogitParity']:raise ValueError('Complete model divergence; localize and correct before admission')
    return report
