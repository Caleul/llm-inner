"""Compile/read back immutable native sampler assets before final binary linkage."""
import hashlib
import json
import subprocess
from pathlib import Path


def compile_assets(directory,compiler):
    directory=Path(directory);reports={}
    for stage,archive in [('normalization','normalization.archive'),('top-p','top-p.archive'),('categorical','categorical.archive')]:
        manifest=directory/f'sampling-{stage}-report.json'
        definition=json.loads(manifest.read_text());source=Path(definition['source'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=definition['sourceSha256']:
            raise ValueError('Frozen sampler source changed before native compilation')
        target=directory/archive
        run=subprocess.run([str(compiler),str(source),str(target),str(manifest)],capture_output=True,text=True,check=True)
        compiled=json.loads(run.stdout)
        if (compiled.get('nativeLibraryCompiled') is not True or
            compiled.get('compiledFunctionNamesReadBack') is not True or
            compiled.get('compiledEntryCount')!=len(definition['entries']) or
            compiled.get('fastMathEnabled') is not False or compiled.get('simdWidth')!=32):
            raise ValueError('Frozen numerical sampler library not fully read back')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=definition['sourceSha256']:
            raise ValueError('Frozen sampler source changed during native compilation')
        compiled.update(sourceSha256=definition['sourceSha256'],library=str(target.resolve()),
                        librarySha256=hashlib.sha256(target.read_bytes()).hexdigest(),wholeModelParity=False)
        reports[stage]=compiled
    report={'nativeSamplingLibrariesCompiled':True,'compiledStages':reports,
            'numericalSamplerSourceIntegrated':True,'wholeModelParity':False,
            'samplingParityAdmitted':False}
    (directory/'sampling-native-build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
