"""Stream a complete-domain Rust owner of compiled scalar Metal entries.

This generates linkage source, not numerical admission. Compiled context
libraries must originate from complete automatically transformed closures.
No missing context is filled with another length or a generic executor.
"""
import hashlib
import json
from pathlib import Path


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def emit_lines(records,*,hidden,vocabulary,context,transport,frontend_source=None,constant_buffer=None):
    if any(type(value) is not int or value<1 for value in (hidden,vocabulary,context)) or context<2:
        raise ValueError('Actual complete checkpoint geometry required')
    if set(records)!=set(range(1,context)):raise ValueError('Every context must be compiled before binary linkage')
    yield transport
    if constant_buffer is not None:
        yield 'static COMPILED_CONSTANTS:&[u8]=include_bytes!('+json.dumps(str(Path(constant_buffer).resolve()))+');'
    if frontend_source is not None:yield frontend_source
    yield 'type Joint=fn(&[f32])->Vec<f32>;type Logit=fn(&[f32])->f32;'
    yield f'struct Specialization{{joint:Joint,logits:&\'static [Logit;{vocabulary}]}}'
    yield '#[derive(Debug,PartialEq)]pub enum InputError{InvalidEmbeddings,InvalidLogit}'
    shared_libraries={}
    for n in range(1,context):
        identity=records[n].get('sha256') or digest(records[n]['library'])
        owner=shared_libraries.setdefault(identity,n)
        library=json.dumps(str(Path(records[n]['library']).resolve()))
        if owner==n:
            yield f'static LIBRARY_N{n}:&[u8]=include_bytes!({library});'
        else:
            yield f'static LIBRARY_N{n}:&[u8]=LIBRARY_N{owner};'
        evaluation='evaluate_owned_with_constants' if constant_buffer is not None else 'evaluate_owned'
        extra=',COMPILED_CONSTANTS' if constant_buffer is not None else ''
        yield f'pub fn predict_N{n}(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{n*hidden});{evaluation}(input,LIBRARY_N{n},"qwen_N{n}_all",{vocabulary}{extra})}}'
        for row in range(vocabulary):
            yield f'pub fn logit_N{n}_{row}(input:&[f32])->f32{{assert_eq!(input.len(),{n*hidden});{evaluation}(input,LIBRARY_N{n},"qwen_N{n}_logit_{row}",1{extra})[0]}}'
        yield f'static LOGITS_N{n}:[Logit;{vocabulary}]=['
        for row in range(vocabulary):yield f'logit_N{n}_{row},'
        yield '];'
        yield f'static SPEC_N{n}:Specialization=Specialization{{joint:predict_N{n},logits:&LOGITS_N{n}}};'
    yield f'static CONTEXTS:[Option<&Specialization>;{context}]=[None,'
    for n in range(1,context):yield f'Some(&SPEC_N{n}),'
    yield '];'
    yield f'fn specialization(input:&[f32])->Result<&\'static Specialization,InputError>{{if input.is_empty()||input.len()%{hidden}!=0{{return Err(InputError::InvalidEmbeddings)}}let n=input.len()/{hidden};CONTEXTS.get(n).and_then(|value|*value).ok_or(InputError::InvalidEmbeddings)}}'
    yield 'pub fn predict_all(input:&[f32])->Result<Vec<f32>,InputError>{Ok((specialization(input)?.joint)(input))}'
    yield f'pub fn predict_logit(input:&[f32],row:usize)->Result<f32,InputError>{{if row>={vocabulary}{{return Err(InputError::InvalidLogit)}}Ok((specialization(input)?.logits[row])(input))}}'


def write(root,output,*,hidden,vocabulary,context,checkpoint_sha256,generation_options,frontend_source=None):
    root=Path(root);output=Path(output)
    records={}
    # The records hold immutable build paths/hashes, never runtime activations.
    for n in range(1,context):
        report_path=root/f'N{n}'/'native-library-report.json'
        if not report_path.exists():raise ValueError(f'Complete compiled context N={n} missing')
        report=json.loads(report_path.read_text());library=root/f'N{n}'/'complete-model.archive'
        if (report.get('nativeLibraryCompiled') is not True or report.get('compiledFunctionNamesReadBack') is not True or
            report.get('threadsPerThreadgroup')!=32 or report.get('simdWidth')!=32 or report.get('fixedContext')!=n or
            report.get('originalInputs')!=n*hidden or report.get('logits')!=vocabulary or
            report.get('independentFunctions')!=vocabulary or report.get('compiledEntryCount')!=vocabulary+1 or
            report.get('checkpointConfigSha256')!=checkpoint_sha256 or report.get('generationOptions')!=generation_options or
            report.get('automaticWholeClosureCompilation') is not True):
            raise ValueError(f'Compiled context N={n} lacks compatible complete-closure provenance')
        if digest(library)!=report['librarySha256']:raise ValueError('Compiled library identity changed')
        records[n]={'library':library,'sha256':report['librarySha256'],
                    'requiresConstants':report.get('requiresCompiledConstantsBuffer',False),
                    'constants':report.get('sharedConstantsBuffer')}
    pooled=[record for record in records.values() if record['requiresConstants']]
    constant_buffer=None
    if pooled:
        if len(pooled)!=len(records):raise ValueError('Mixed native constant ABIs are not admitted')
        from qwen_shared_constants import verify_prefix
        owner=pooled[0]['constants']
        for record in pooled:
            constant=record['constants']
            if constant['poolIdentity']!=owner['poolIdentity'] or Path(constant['binary']).resolve()!=Path(owner['binary']).resolve():
                raise ValueError('All contexts must use one compatible compiled constant pool')
            verify_prefix(constant)
        constant_buffer=Path(owner['binary'])
        if constant_buffer.stat().st_size!=max(record['constants']['prefixWords'] for record in pooled)*4:
            raise ValueError('Uncovered compiled constant tail')
    transport=Path(__file__).with_name('qwen_complete_owned_metal.rs').read_text()
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_suffix(output.suffix+'.tmp')
    with temporary.open('w') as stream:
        for line in emit_lines(records,hidden=hidden,vocabulary=vocabulary,context=context,transport=transport,frontend_source=frontend_source,constant_buffer=constant_buffer):stream.write(line+'\n')
    temporary.replace(output)
    unique_libraries={record['sha256']:record['library'] for record in records.values()}
    archive_bytes=sum(record['library'].stat().st_size for record in records.values())
    unique_archive_bytes=sum(path.stat().st_size for path in unique_libraries.values())
    report={'completeDomainSourceBindings':True,'checkpointConfigSha256':checkpoint_sha256,
            'generationOptions':generation_options,'contextCount':context-1,
            'compiledArchiveCount':len(records),'uniqueEmbeddedArchiveCount':len(unique_libraries),
            'compiledArchiveLogicalBytesBeforeSharing':archive_bytes,
            'embeddedArchiveLogicalBytesAfterSharing':unique_archive_bytes,
            'sharedCompiledConstantBufferLinked':constant_buffer is not None,
            'sharedCompiledConstantBufferPath':str(constant_buffer.resolve()) if constant_buffer is not None else None,
            'sharedCompiledConstantBufferSha256':digest(constant_buffer) if constant_buffer is not None else None,
            'sharedCompiledConstantBufferBytes':constant_buffer.stat().st_size if constant_buffer is not None else 0,
            'identicalCompiledArchivesShared':True,'commonWeightsAcrossDistinctArchivesSharingProven':False,
            'independentFunctions':(context-1)*vocabulary,'sourceBytes':output.stat().st_size,
            'sourceSha256':digest(output),'runtimeShaderCompilation':False,
            'persistentActivationCache':False,'absentEmbeddingPadding':False,
            'directLengthIndexedMapping':True,'singleCompleteBinaryGenerated':False,
            'wholeModelParity':False,'chatCompiled':False,
            'frozenTemplateAndGenerationSourceLinked':frontend_source is not None,
            'scope':'Complete embedding-only linkage source; binary compilation, weight sharing audit and whole-executable parity remain required'}
    output.with_suffix('.linkage.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
