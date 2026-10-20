"""Recompile a numerically validated closed owner with immutable own-ROM GPU views."""
import argparse,json
from pathlib import Path
from qwen_executable_payload import layout
from qwen_context_payload import finish
from qwen_no_copy_context_weights import lower
from qwen_inline_stage_compilation import audit_file
from qwen_self_contained_run import digest,timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','base','output'):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    parent=json.loads((a.candidate/'emission.json').read_text());proof=json.loads((a.candidate/'actual-native-replay/result.json').read_text())
    if parent['status']!='compiled-unvalidated' or proof['divergences'] or proof['binarySha256']!=parent['binarySha256'] or proof['positions']!=parent['positions'] or proof['logitComparisons']!=proof['cases']*proof['repeats']*248320 or digest(a.candidate/'context.rs')!=parent['sourceSha256']:raise ValueError('Pinned executable all-coordinate parent parity required')
    base=json.loads((a.base.parent/'emission.json').read_text());records,size=layout(base['nativeConstants'])
    if base['checkpointConfigSha256']!=parent['checkpointConfigSha256'] or size!=parent['payload']['payloadBytes']:raise ValueError('Compatible own coefficient payload required')
    source,lowering=lower((a.candidate/'context.rs').read_text(),records,size)
    rust=a.output/'context.rs';rust.write_text(source);binary=a.output/'context'
    report={**parent,'status':'emitted-unvalidated','sourceSha256':digest(rust),'rawSourceSha256':None,'parentBinarySha256':parent['binarySha256'],'parentNumericalEvidenceSha256':digest(a.candidate/'actual-native-replay/result.json'),'immutableOwnRomGpuViews':lowering}
    for key in ('compile','binarySha256','binaryBytes','ownExecutablePayload','stageElimination'):report.pop(key,None)
    meta=a.output/'emission.json';meta.write_text(json.dumps(report,indent=2)+'\n')
    try:
        _,metrics=timed(['rustc','--edition=2021','--cap-lints','allow','-Copt-level=0','-Ccodegen-units=1','--emit=asm,link',str(rust),'-o',str(binary)],stderr_path=a.output/'compile.log',timeout=1800)
        report.update(status='compiled-machine-audit-pending',compile=metrics);meta.write_text(json.dumps(report,indent=2)+'\n')
        report['stageElimination']=audit_file(rust.with_suffix('.s'),65,source=source)
        report['ownExecutablePayload']=finish(binary,records,size,a.base)
        report.update(status='compiled-unvalidated',binarySha256=digest(binary),binaryBytes=binary.stat().st_size)
    except Exception as error:
        report.update(status='compile-or-audit-failed',error=str(error));raise
    finally:meta.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'positions':report['positions'],'status':report['status'],'compile':metrics}))


if __name__=='__main__':main()
