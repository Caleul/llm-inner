"""Connect completed whole-model closures to bounded native scalar emission.

This consumes compiler descriptors, not model checkpoints at inference time.
Native source emission is an intermediate stage, never final binary admission.
"""
import hashlib
import json
from pathlib import Path
from qwen_structural_metal import write_from_store


def output_interface(descriptor):
    # The pinned exporter writes expression pairs, then this root interface,
    # then typedProgram. JSON string quotes are escaped, so the root separator
    # cannot occur inside a scalar expression string.
    marker=b'],"outputs":'
    with Path(descriptor).open('rb') as stream:
        pending=b''
        while True:
            block=stream.read(256*1024)
            if not block:raise ValueError('Resolved root output interface absent')
            pending+=block
            index=pending.find(marker)
            if index>=0:
                pending=pending[index+len(marker):];break
            pending=pending[-len(marker):]
        if not pending.startswith(b'['):raise ValueError('Exporter output schema changed')
        interface=bytearray();quoted=False;escaped=False;complete=False
        while not complete:
            for byte in pending:
                interface.append(byte)
                if quoted:
                    if escaped:escaped=False
                    elif byte==92:escaped=True
                    elif byte==34:quoted=False
                elif byte==34:quoted=True
                elif byte==93:complete=True;break
            if not complete:
                pending=stream.read(256*1024)
                if not pending:raise ValueError('Incomplete root output interface')
        outputs=json.loads(interface)
        if not isinstance(outputs,list) or any(not isinstance(value,str) for value in outputs):
            raise ValueError('Resolved scalar output strings required')
        return outputs


def emit_complete_context(descriptor,closure_report,directory,positions,*,shared_constants_directory=None):
    descriptor=Path(descriptor);directory=Path(directory)
    report=closure_report
    if report.get('fixedContext')!=positions or report.get('allDecoderLayersResolved') is not True:
        raise ValueError('Complete architecture closure required before native emission')
    outputs=output_interface(descriptor)
    if len(outputs)!=report['logits']:raise ValueError('Complete last-position vocabulary required')
    from qwen_shared_constants import SharedConstants
    identity={'checkpointConfigSha256':report['provenance']['checkpointConfigSha256'],
              'backend':'applegpu_g15s','representation':'F32 bit words; stable append-only indices'}
    pool_directory=Path(shared_constants_directory) if shared_constants_directory is not None else directory
    with SharedConstants(pool_directory/'shared-constants.sqlite',identity) as pool:
        result=write_from_store(directory/'compiler.sqlite',outputs,directory/'complete-model.metal',positions,constant_pool=pool,shared_frontier=report.get('sharedHeadInputFrontier'))
        result['sharedConstantsBuffer']=pool.export(pool_directory/'shared-constants.bin')
    from qwen_complete_binary_source import digest
    result.update(completeArchitectureClosure=True,logits=len(outputs),
                  nativeSourceSha256=digest(directory/'complete-model.metal'),
                  sourceSha256=hashlib.sha256(Path(__file__).with_name('qwen_structural_metal.py').read_bytes()).hexdigest(),
                  nativeLibraryCompiled=False,singleCompleteBinaryGenerated=False)
    (directory/'metal-emission-report.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def compile_complete_context(directory,closure_report,emission_report,native_compiler):
    """Invoke the native build tool; admit compilation only after readback."""
    import subprocess
    from qwen_complete_binary_source import digest
    directory=Path(directory);compiler=Path(native_compiler)
    if not compiler.is_file():raise RuntimeError('Native Metal complete-entry compiler unavailable in this build environment')
    if emission_report.get('requiresCompiledConstantsBuffer'):
        from qwen_shared_constants import verify_prefix
        verify_prefix(emission_report['sharedConstantsBuffer'])
    n=closure_report['fixedContext'];vocab=closure_report['logits']
    if closure_report.get('allDecoderLayersResolved') is not True:
        raise ValueError('Complete architecture closure required')
    if emission_report.get('fixedContext')!=n or emission_report.get('independentFunctions')!=vocab:
        raise ValueError('Every complete-context source entry required')
    source=directory/'complete-model.metal';archive=directory/'complete-model.archive'
    source_hash=digest(source)
    if source_hash!=emission_report.get('nativeSourceSha256'):raise ValueError('Emitted native source changed before compilation')
    compiler_hash=digest(compiler)
    if archive.exists():
        saved=directory/'native-library-report.json'
        if not saved.is_file():raise ValueError('Existing unverified native library preserved')
        previous=json.loads(saved.read_text());provenance=closure_report['provenance']
        if (previous.get('nativeLibraryCompiled') is not True or previous.get('compiledFunctionNamesReadBack') is not True or
            previous.get('threadsPerThreadgroup')!=32 or previous.get('simdWidth')!=32 or
            previous.get('compiledEntryCount')!=vocab+1 or previous.get('fixedContext')!=n or
            previous.get('sourceSha256')!=source_hash or previous.get('nativeCompilerSha256')!=compiler_hash or
            previous.get('checkpointConfigSha256')!=provenance['checkpointConfigSha256'] or
            previous.get('generationOptions')!=provenance['generationOptions'] or
            previous.get('librarySha256')!=digest(archive)):
            raise ValueError('Existing native library provenance changed; artifact preserved')
        if bool(previous.get('requiresCompiledConstantsBuffer'))!=bool(emission_report.get('requiresCompiledConstantsBuffer')):
            raise ValueError('Existing native constant buffer ABI changed')
        if previous.get('requiresCompiledConstantsBuffer'):
            from qwen_shared_constants import verify_prefix
            verify_prefix(dict(previous['sharedConstantsBuffer'],binary=emission_report['sharedConstantsBuffer']['binary']))
            if previous['sharedConstantsBuffer']['poolIdentity']!=emission_report['sharedConstantsBuffer']['poolIdentity']:
                raise ValueError('Native constant pool identity changed')
        return previous
    result=subprocess.run([str(compiler.resolve()),str(source.resolve()),str(archive.resolve()),str(n),str(vocab)],capture_output=True,text=True)
    (directory/'native-library-compile.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Complete native library compilation failed: '+result.stderr[-2000:]+result.stdout[-2000:])
    report=json.loads(result.stdout)
    if (report.get('nativeLibraryCompiled') is not True or report.get('compiledFunctionNamesReadBack') is not True or
        report.get('threadsPerThreadgroup')!=32 or report.get('simdWidth')!=32 or
        report.get('compiledEntryCount')!=vocab+1 or report.get('fixedContext')!=n or not archive.is_file()):
        raise ValueError('Native compiled-entry readback incomplete')
    if digest(source)!=source_hash:raise ValueError('Native source changed during compilation')
    if emission_report.get('requiresCompiledConstantsBuffer'):
        from qwen_shared_constants import verify_prefix
        verify_prefix(emission_report['sharedConstantsBuffer'])
    provenance=closure_report['provenance']
    report.update(originalInputs=emission_report['originalInputs'],logits=vocab,independentFunctions=vocab,
                  librarySha256=digest(archive),sourceSha256=source_hash,nativeCompilerSha256=compiler_hash,
                  checkpointConfigSha256=provenance['checkpointConfigSha256'],
                  generationOptions=provenance['generationOptions'],automaticWholeClosureCompilation=True,
                  requiresCompiledConstantsBuffer=emission_report.get('requiresCompiledConstantsBuffer',False),
                  sharedConstantsBuffer=emission_report.get('sharedConstantsBuffer'),
                  sharedClosedProducerFunctionEmitted=emission_report.get('sharedClosedProducerFunctionEmitted',False),
                  sharedFrontierScalars=emission_report.get('sharedFrontierScalars',0),
                  emittedProducerOccurrences=emission_report['emittedProducerOccurrences'],
                  sharedProducerOccurrences=emission_report.get('sharedProducerOccurrences',0),
                  singleCompleteBinaryGenerated=False,wholeModelParity=False)
    (directory/'native-library-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
