"""Compile checkpoint template and authorized generation choices into constants.

This is a build stage of the complete chat artifact. Encoder, embeddings,
sampling and final executable parity remain separate required integrations.
"""
import hashlib
import json
import math
from pathlib import Path
from qwen_frozen_generation import freeze
from qwen_compile_chat_template import compile_rust
from qwen_compile_tokenizer_frontend import build as build_tokenizer
from qwen_compile_embedding_lookup import build as build_embeddings
from qwen_compile_sampling_key import emit as emit_sampling_key
from qwen_compile_sampling_top_k import emit as emit_sampling_top_k
from qwen_compile_sampling_normalization import write as emit_sampling_normalization
from qwen_compile_sampling_top_p import write as emit_sampling_top_p
from qwen_compile_sampling_categorical import write as emit_sampling_categorical
from qwen_compile_complete_sampler import emit as emit_complete_sampler
from qwen_compile_chat_driver import emit as emit_chat_driver


def generation_constants(options):
    required={'do_sample','temperature','top_k','top_p','eos_token_id','pad_token_id','bos_token_id',
              'enable_thinking','seed','max_new_tokens','exclusive_context_limit'}
    if set(options)!=required:raise ValueError('All frozen generation options must be consumed')
    if type(options['do_sample']) is not bool or type(options['enable_thinking']) is not bool:
        raise ValueError('Fixed Boolean generation choices required')
    for key in ('seed','max_new_tokens','exclusive_context_limit','top_k','pad_token_id','bos_token_id'):
        if type(options[key]) is not int or options[key]<0:raise ValueError('Fixed unsigned choice required: '+key)
    if options['seed']>=2**64 or not 1<=options['max_new_tokens']<options['exclusive_context_limit']:
        raise ValueError('Frozen seed/generation/context bounds invalid')
    for key in ('temperature','top_p'):
        if type(options[key]) not in (int,float) or not math.isfinite(options[key]):raise ValueError('Finite sampling constants required')
    if options['temperature']<=0 or not 0<options['top_p']<=1:raise ValueError('Checkpoint sampling domain changed')
    eos=options['eos_token_id']
    if not isinstance(eos,list) or not eos or any(type(value) is not int or not 0<=value<2**32 for value in eos):
        raise ValueError('Fixed EOS IDs required')
    types={'do_sample':'bool','enable_thinking':'bool','temperature':'f64','top_p':'f64','seed':'u64',
           'top_k':'usize','max_new_tokens':'usize','exclusive_context_limit':'usize','bos_token_id':'u32','pad_token_id':'u32'}
    source=[]
    for key,dtype in types.items():
        value=options[key]
        text=str(value).lower() if dtype=='bool' else repr(float(value)) if dtype=='f64' else str(value)
        source.append(f'const {key.upper()}:{dtype}={text};')
    source.append('const EOS_TOKEN_IDS:&[u32]=&['+','.join(str(value) for value in eos)+'];')
    return '\n'.join(source)+'\n'


def build(checkpoint,directory,*,include_embeddings=False,embedding_directory=None,progress=None):
    checkpoint=Path(checkpoint);directory=Path(directory)
    frozen=freeze(checkpoint,thinking=True,seed=42,max_new_tokens=8192)
    template,report=compile_rust(frozen['chatTemplate'],thinking=frozen['options']['enable_thinking'])
    tokenizer_source,tokenizer_report=build_tokenizer(checkpoint,directory)
    embedding_source='';embedding_report={}
    if embedding_directory is not None and not include_embeddings:
        raise ValueError('Embedding reuse requires inclusion in the integrated frontend')
    if include_embeddings:
        # Reuse is a build input, never an inference option. The existing builder
        # verifies checkpoint identity and every committed byte before admission.
        embedding_path=Path(embedding_directory) if embedding_directory is not None else directory/'embeddings'
        embedding_source,embedding_report=build_embeddings(checkpoint,embedding_path,progress=progress)
    vocabulary=json.loads((checkpoint/'config.json').read_text())['text_config']['vocab_size']
    normalization_report=emit_sampling_normalization(vocabulary,directory/'sampling')
    top_p_report=emit_sampling_top_p(vocabulary,frozen['options']['top_p'],directory/'sampling')
    categorical_report=emit_sampling_categorical(vocabulary,directory/'sampling')
    source=generation_constants(frozen['options'])+template+tokenizer_source+embedding_source+emit_sampling_key()+emit_sampling_top_k(vocabulary,frozen['options']['top_k'])+emit_complete_sampler(directory/'sampling',vocabulary)+emit_chat_driver()
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'frozen-chat.rs';temporary=path.with_suffix('.tmp');temporary.write_text(source);temporary.replace(path)
    report.update(tokenizer_report)
    report.update(embedding_report)
    report.update(generationOptions=frozen['options'],sourceHashes=frozen['sourceHashes'],
                  optionsProvenance=frozen['provenance'],sourceSha256=hashlib.sha256(source.encode()).hexdigest(),
                  templateSourceEmitted=True,generationConstantsEmitted=True,chatDriverSourceEmitted=True,
                  fixedTopKSourceEmitted=True,completeNumericalSamplerSourceEmitted=True,samplingNormalization=normalization_report,samplingTopP=top_p_report,samplingCategorical=categorical_report,
                  requiredNumericalSamplerFunction="sample_next_token",tokenizerCompiled=False,
                  embeddingsCompiled=False,samplingCompiled=False,chatCompiled=False,
                  singleCompleteBinaryGenerated=False,wholeModelParity=False)
    (directory/'frozen-chat-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return source,report
