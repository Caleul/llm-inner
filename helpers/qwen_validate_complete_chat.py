"""Compare the final stdin/stdout executable with a pinned whole-chat corpus."""
import hashlib
import json
import math
from pathlib import Path
from qwen_build_complete_executable import sha
from qwen_validation_process_metrics import run as measured_run


def chat_metrics(log):
    rows=[line.split('|')[1:] for line in log.splitlines() if line.startswith('QWEN_CHAT_METRICS|')]
    if len(rows)!=1 or len(rows[0])!=8:raise ValueError('One complete chat metric record required')
    prompt,steps,emitted=map(int,rows[0][:3])
    encode,forward,first,subsequent,total=map(float,rows[0][3:])
    if (prompt<1 or steps<0 or emitted<0 or emitted>steps or steps-emitted>1 or
        any(not math.isfinite(value) or value<0 for value in (encode,forward,first,subsequent,total)) or
        first>total or encode>total or (steps==0 and (forward!=0 or first!=0 or subsequent!=0))):
        raise ValueError('Invalid complete chat metrics')
    return {'promptTokens':prompt,'sampledSteps':steps,'emittedTokens':emitted,
        'encodeSeconds':encode,'firstForwardSeconds':forward,'firstTokenSeconds':first if steps else None,
        'subsequentGenerationSeconds':subsequent,'textFlowSeconds':total,
        'prefillTokensPerSecond':prompt/forward if steps and forward>0 else None,
        'subsequentSampledTokensPerSecond':(steps-1)/subsequent if steps>1 and subsequent>0 else None,
        'timingScope':'Stateless full-context recomputation; first forward includes embedding lookup, subsequent steps include lookup, full forward and sampling; EOS sampling counts as a step'}


def validate(build_directory,reference,output,*,timeout=86400):
    root=Path(build_directory);reference=Path(reference);output=Path(output)
    built=json.loads((root/'executable-build-report.json').read_text())
    provenance_path=root/'build-provenance.json'
    if sha(provenance_path)!=built['buildProvenanceSha256']:
        raise ValueError('Compiled build provenance changed')
    provenance=json.loads(provenance_path.read_text())
    if (sha(provenance['source'])!=built['sourceSha256'] or
        sha(root/'Cargo.lock')!=built['dependencyLockSha256'] or
        any(sha(path)!=expected for path,expected in provenance['fixedFiles'].items())):
        raise ValueError('Compiled source or dependency identity changed')
    binary=Path(built['binary'])
    if sha(binary)!=built['binarySha256']:raise ValueError('Complete executable changed')
    meta=json.loads(reference.with_suffix('.metadata.json').read_text())
    if (meta.get('referenceSha256')!=sha(reference) or
        meta.get('checkpointConfigSha256')!=built['checkpointConfigSha256'] or
        meta.get('generationOptions')!=built['generationOptions'] or
        meta.get('scope')!='original complete model text-to-text' or
        meta.get('gatedDeltaPackedEffective') is not False or
        meta.get('backend')!='MLX Metal' or meta.get('architecture')!='applegpu_g15s'):
        raise ValueError('Pinned original whole-chat reference with identical fixed options required')
    corpus=json.loads(reference.read_text())
    if not isinstance(corpus,list) or not corpus:raise ValueError('Nonempty whole-chat corpus required')
    if any(set(case)!={'input','output'} or any(type(value) is not str for value in case.values()) for case in corpus):
        raise ValueError('Each reference case requires exact input and output UTF-8 text')
    output.mkdir(parents=True,exist_ok=True);results=[]
    for index,case in enumerate(corpus):
        raw,metrics=measured_run([str(binary.resolve())],data=case['input'].encode(),
            stderr_path=output/f'case-{index}.log',timeout=timeout)
        metrics['timingScope']='Complete text-to-text execution; tokenizer, generation, decode and host transport included'
        expected=case['output'].encode()
        generation_metrics=chat_metrics((output/f'case-{index}.log').read_text())
        (output/f'case-{index}.output').write_bytes(raw)
        mismatch=next((i for i,(a,b) in enumerate(zip(raw,expected)) if a!=b),None)
        if mismatch is None and len(raw)!=len(expected):mismatch=min(len(raw),len(expected))
        results.append({'case':index,'outputBytes':len(raw),'expectedBytes':len(expected),
            'outputSha256':hashlib.sha256(raw).hexdigest(),'firstDivergentByte':mismatch,
            'equalBytes':raw==expected,'processMetrics':metrics,'generationMetrics':generation_metrics})
    report={'scope':'Final executable text-to-text on pinned corpus','cases':results,
        'binarySha256':built['binarySha256'],'referenceSha256':meta['referenceSha256'],
        'corpusTextFlowParity':all(case['equalBytes'] and case['processMetrics']['exitCode']==0 for case in results),
        'wholeModelParity':False,'fullContextDomainAdmitted':False}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['corpusTextFlowParity']:raise ValueError('Whole-chat divergence; correct and replay the complete executable')
    return report
