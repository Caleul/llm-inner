"""Integrated complete-checkpoint compiler job; launch through Access Broker.

Domain requests are never shortened to supported lengths. Missing generators
and unlowered boundaries are recorded as incomplete compilation, not success.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from qwen_complete_architecture import generate_context
from qwen_complete_schedules import CompleteScheduleRegistry
from qwen_complete_rope import RopeConstants
from qwen_complete_metal_emission import emit_complete_context,compile_complete_context
from qwen_complete_binary_source import write as write_binary_source
from qwen_build_frozen_chat_frontend import build as build_frozen_frontend
from qwen_build_complete_sampler import compile_assets as compile_sampling_assets
from qwen_build_complete_executable import build as build_complete_executable
from qwen_validate_complete_executable import validate as validate_complete_executable, reference_metadata
from qwen_validate_complete_chat import validate as validate_complete_chat


SHARDS={
    'model-00001-of-00003.safetensors':'6cc1508e96fb5d0865dfd5753a79f4ec60651bf3e2a82844a7e8ae9c60528c0d',
    'model-00002-of-00003.safetensors':'83f2a20ca8058f486a3634a27faf99587f4cd3c156a83dee34fb99e6ac178670',
    'model-00003-of-00003.safetensors':'31b8c91ef899f79efaaa69e3d2c096f6e2ebeb2ff20e29222abbd9ebc79e560a',
}


def preserve_previous_progress(path,domain):
    """Keep exact prior evidence; coverage is reverified by compilation, not trusted."""
    path=Path(path)
    if not path.exists():return None
    raw=path.read_bytes();previous=json.loads(raw)
    if not isinstance(previous,dict) or previous.get('requestedContextDomain')!=domain:
        raise ValueError('Existing progress has an incompatible context domain; preserved')
    digest=hashlib.sha256(raw).hexdigest()
    history=path.parent/'progress-history';history.mkdir(exist_ok=True)
    snapshot=history/(digest+'.json')
    if snapshot.exists():
        if snapshot.read_bytes()!=raw:raise ValueError('Prior progress snapshot identity changed')
    else:
        with snapshot.open('xb') as stream:stream.write(raw)
    return {'path':str(snapshot.resolve()),'sha256':digest,
            'previousCoverageUsedWithoutVerification':False}



def summarize_complete_validation(context, vocabulary, reports, chat, built):
    """Aggregate final-executable evidence without extending a corpus certificate."""
    if type(context) is not int or context < 2 or type(vocabulary) is not int or vocabulary < 1:
        raise ValueError('Actual compiled domain and vocabulary required')
    if len(reports) != context - 1:
        raise ValueError('Every context must have a final executable comparison')
    binary = built['binarySha256']
    joint = independent = 0
    peak_rss = 0
    for positions, report in enumerate(reports, 1):
        if (report.get('positions') != positions or report.get('binarySha256') != binary
                or report.get('corpusLogitParity') is not True or not report.get('cases')):
            raise ValueError('Complete validation routing, binary identity or parity changed')
        for case in report['cases']:
            metrics = case['processMetrics']
            if (case['jointComparisons'] != vocabulary or case['independentComparisons'] != vocabulary
                    or case['independentCalls'] != vocabulary or case['jointDivergences'] != 0
                    or case['independentDivergences'] != 0 or metrics['exitCode'] != 0):
                raise ValueError('Missing or divergent complete joint/independent outputs')
            timings = (case['jointSeconds'], case['independentTotalSeconds'], metrics['wallSeconds'])
            if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in timings):
                raise ValueError('Invalid complete executable timing')
            rss = metrics.get('peakRssBytes')
            if type(rss) is not int or rss <= 0:
                raise ValueError('Complete executable memory measurement missing')
            peak_rss = max(peak_rss, rss)
            joint += case['jointComparisons']; independent += case['independentComparisons']
    if (chat.get('binarySha256') != binary or chat.get('corpusTextFlowParity') is not True
            or not chat.get('cases')):
        raise ValueError('Same complete executable text-flow comparison required')
    for case in chat['cases']:
        if case['equalBytes'] is not True or case['processMetrics']['exitCode'] != 0:
            raise ValueError('Complete text-flow divergence')
        process = case['processMetrics']
        rss = process.get('peakRssBytes')
        wall = process.get('wallSeconds')
        if (type(rss) is not int or rss <= 0 or type(wall) not in (int, float)
                or not math.isfinite(wall) or wall < 0):
            raise ValueError('Complete text-flow process metrics missing')
        generation = case.get('generationMetrics', {})
        for key in ('promptTokens', 'sampledSteps', 'emittedTokens'):
            if type(generation.get(key)) is not int or generation[key] < (1 if key == 'promptTokens' else 0):
                raise ValueError('Complete text-flow token metrics missing')
        if not 0 <= generation['sampledSteps'] - generation['emittedTokens'] <= 1:
            raise ValueError('Complete text-flow token metrics inconsistent')
        for key in ('encodeSeconds', 'firstForwardSeconds', 'subsequentGenerationSeconds', 'textFlowSeconds'):
            value = generation.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('Complete text-flow generation timings missing')
        if generation['sampledSteps']:
            value = generation.get('firstTokenSeconds')
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= generation['textFlowSeconds']:
                raise ValueError('Complete text-flow first token measurement missing')
    return {'scope':'Same final executable, every compiled length, complete logits and whole text-flow corpora',
            'binarySha256':binary, 'contextDomain':{'first':1,'exclusiveLimit':context,'count':context-1},
            'validatedContexts':list(range(1,context)), 'jointComparisons':joint,
            'independentComparisons':independent, 'jointDivergences':0, 'independentDivergences':0,
            'peakLogitValidationRssBytes':peak_rss, 'wholeExecutableCorpusParity':True,
            'peakChatValidationRssBytes':max(case['processMetrics']['peakRssBytes'] for case in chat['cases']),
            'fullContextDomainAdmitted':False, 'wholeModelParity':False,
            'unseenInputsCertified':False,
            'logitReports':reports, 'textFlowReport':chat,
            'remainingAdmission':'Corpus comparisons do not prove all numerical input domains; numerical certificates and full performance comparisons remain required'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','output','dispatcher','rotary_constants'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--native-sampling-compiler',type=Path,default=Path(__file__).with_name('qwen-compile-frozen-sampling'))
    parser.add_argument('--native-compiler',type=Path,default=Path(__file__).with_name('qwen-compile-complete-metal'))
    parser.add_argument('--chat-reference',type=Path,help='Pinned original complete-model UTF-8 input/output corpus')
    parser.add_argument('--reference-manifest',type=Path,help='Pinned complete-model reference corpus for every context')
    parser.add_argument('--compiled-embedding-directory',type=Path,help='Verified prior compiler output reused only during compilation')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    config=json.loads((args.checkpoint/'config.json').read_text())['text_config']
    context=config['max_position_embeddings']
    if type(context) is not int or context<2:raise ValueError('Actual checkpoint context domain required')
    state={'requestedContextDomain':{'first':1,'exclusiveLimit':context,'count':context-1},
           'completedModelClosures':[],'compiledContexts':[],'validatedContexts':[],
           'singleCompleteBinaryGenerated':False,'wholeModelParity':False,
           'status':'checkpoint-verification','startedAt':time.time()}
    path=args.output/'progress.json'
    previous=preserve_previous_progress(path,state['requestedContextDomain'])
    if previous is not None:state['preservedPreviousProgress']=previous
    def save():
        state['updatedAt']=time.time()
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(path)
    save()
    try:
        frontend_source,frontend_report=build_frozen_frontend(args.checkpoint,args.output/'chat',include_embeddings=True,embedding_directory=args.compiled_embedding_directory)
        state['frozenChatFrontend']=frontend_report;save()
        state['verifiedShardHashes']={}
        for name,expected in SHARDS.items():
            digest=hashlib.sha256()
            with (args.checkpoint/name).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
            actual=digest.hexdigest()
            if actual!=expected:raise ValueError('Checkpoint shard identity changed: '+name)
            state['verifiedShardHashes'][name]=actual;save()
        constants=RopeConstants(args.rotary_constants)
        state['rotaryConstantsSha256']=constants.metadata['sha256']
        state['status']='complete-model-closure-generation';save()
        last_progress=0.
        def progress(event):
            nonlocal last_progress
            now=time.monotonic()
            if now-last_progress>=30 or 'completedLayers' in event:
                state['lastProducerProgress']=event;save()
                print(json.dumps(event),flush=True);last_progress=now
        try:
            for positions in range(1,context):
                state['currentFixedContext']=positions;save()
                registry=CompleteScheduleRegistry(args.dispatcher,architecture='applegpu_g15s',
                                                 rope_constants=constants)
                descriptor,report=generate_context(args.checkpoint,args.output/f'N{positions}',
                                                   positions,registry,progress=progress)
                state['completedModelClosures'].append(positions)
                state['lastClosureReport']=report
                save()
                state['status']='complete-model-native-source-emission';save()
                state['lastNativeEmissionReport']=emit_complete_context(
                    descriptor,report,args.output/f'N{positions}',positions,shared_constants_directory=args.output)
                state.setdefault('nativeSourceContexts',[]).append(positions)
                state['status']='complete-model-closure-generation';save()
            # CPU compilation/emission covers the entire domain before invoking
            # platform-specific native compilation. Linux workers must not stop
            # generating contexts at N1 because Apple's compiler is unavailable.
            for positions in range(1,context):
                directory=args.output/f'N{positions}'
                report=json.loads((directory/'closure-report.json').read_text())
                emission=json.loads((directory/'metal-emission-report.json').read_text())
                state['currentFixedContext']=positions
                state['status']='complete-model-native-library-compilation';save()
                state['lastNativeLibraryReport']=compile_complete_context(
                    directory,report,emission,args.native_compiler)
                state['compiledContexts'].append(positions);save()
            state['status']='complete-chat-native-sampling-compilation';save()
            state['lastNativeSamplingBuildReport']=compile_sampling_assets(args.output/'chat'/'sampling',args.native_sampling_compiler)
            state['status']='complete-domain-binary-source-linkage';save()
            state['lastBinaryLinkageReport']=write_binary_source(
                args.output,args.output/'complete-owner.rs',hidden=config['hidden_size'],
                vocabulary=config['vocab_size'],context=config['max_position_embeddings'],
                checkpoint_sha256=report['provenance']['checkpointConfigSha256'],
                generation_options=report['provenance']['generationOptions'],frontend_source=frontend_source)
            state['status']='complete-domain-executable-compilation';save()
            state['lastExecutableBuildReport']=build_complete_executable(args.output/'complete-owner.rs',args.output/'executable')
            state['singleCompleteBinaryGenerated']=True
            state['status']='complete-domain-executable-validation-pending'
            save()
            if args.reference_manifest is None:
                raise ValueError('Complete executable reference manifest required before numerical admission')
            references=json.loads(args.reference_manifest.read_text())
            if set(references)!=set(map(str,range(1,context))):
                raise ValueError('Reference corpus coverage must include every compiled context')
            final_validations=[]
            for positions in range(1,context):
                reference=Path(references[str(positions)])
                metadata,_=reference_metadata(reference)
                if metadata.get('positions')!=positions:raise ValueError('Reference context routing mismatch')
                validation=validate_complete_executable(args.output/'executable',reference,args.output/'validation'/f'N{positions}')
                state['validatedContexts'].append(positions)
                final_validations.append(validation)
                state['lastWholeLogitValidation']=validation;save()
            if args.chat_reference is None:
                raise ValueError('Pinned whole-chat reference required after complete logit validation')
            state['status']='complete-executable-text-flow-validation';save()
            state['lastWholeChatValidation']=validate_complete_chat(
                args.output/'executable',args.chat_reference,args.output/'validation'/'chat')
            save()
            summary=summarize_complete_validation(context,config['vocab_size'],final_validations,
                state['lastWholeChatValidation'],state['lastExecutableBuildReport'])
            summary_path=args.output/'validation'/'complete-executable-summary.json'
            summary_path.write_text(json.dumps(summary,indent=2)+'\n')
            state['completeExecutableValidationSummary']=str(summary_path.resolve())
            state['wholeExecutableCorpusParity']=summary['wholeExecutableCorpusParity']
            state['status']='complete-domain-executable-corpus-validated-not-admitted'
            state['remainingAdmission']=summary['remainingAdmission']
            save()
        finally:constants.close()
    except Exception as error:
        state['status']='incomplete'
        state['failure']={'type':type(error).__name__,'message':str(error)}
        save();raise
    save();print(json.dumps(state),flush=True)


if __name__=='__main__':main()
