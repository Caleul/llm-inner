"""Emit fixed-vocabulary native normalization for the frozen chat sampler.

The looped MLX BF16 logsumexp schedule is specialized at generation time.
Native fast-exp/log and SIMD reductions still require executable certification.
This source alone does not admit sampling or model parity.
"""
import hashlib

def emit(vocabulary,threads=1024):
    if type(vocabulary) is not int or vocabulary<=4096 or threads!=1024:
        raise ValueError('Pinned looped vocabulary and M3 Max SIMD32/1024 schedule required')
    lines=['#include <metal_stdlib>','using namespace metal;',
        'kernel void frozen_sampling_logsumexp(device const float* logits [[buffer(0)]], device float* output [[buffer(1)]], uint lane [[thread_position_in_threadgroup]], uint s [[thread_index_in_simdgroup]], uint g [[simdgroup_index_in_threadgroup]]){',
        'threadgroup float group_max[32];threadgroup float group_sum[32];',
        'float maximum=-FLT_MAX;float total=0.0f;float previous;']
    for start in range(0,vocabulary,threads*4):
        lines+=['{',f'uint offset={start}u+lane*4u;']
        for i in range(4):
            lines.append(f'float a{i}=offset+{i}u<{vocabulary}u?logits[offset+{i}u]:-INFINITY;')
        lines.append('previous=maximum;')
        lines += [f'maximum=maximum<a{i}?a{i}:maximum;' for i in range(4)]
        lines.append('total*=metal::fast::exp(previous-maximum);')
        lines += [f'total+=metal::fast::exp(a{i}-maximum);' for i in range(4)]
        lines.append('}')
    lines += ['previous=maximum;maximum=simd_max(maximum);',
        'total*=metal::fast::exp(previous-maximum);total=simd_sum(total);',
        'previous=maximum;if(s==0u){group_max[g]=maximum;}',
        'threadgroup_barrier(mem_flags::mem_threadgroup);',
        'maximum=simd_max(group_max[s]);total*=metal::fast::exp(previous-maximum);',
        'if(s==0u){group_sum[g]=total;}',
        'threadgroup_barrier(mem_flags::mem_threadgroup);',
        'total=simd_sum(group_sum[s]);',
        'if(lane==0u){output[0]=float(bfloat(isinf(maximum)?maximum:metal::log(total)+maximum));}',
        '}',
        'kernel void frozen_sampling_logprobs(device const float* input [[buffer(0)]], device float* output [[buffer(1)]], uint lane [[thread_position_in_threadgroup]]){',
        f'float normalizer=input[{vocabulary}];']
    for start in range(0,vocabulary,threads):
        lines.append(f'{{uint index={start}u+lane;if(index<{vocabulary}u){{output[index]=float(bfloat(input[index]-normalizer));}}}}')
    lines.append('}')
    return '\n'.join(lines)+'\n'


def write(vocabulary,directory):
    from pathlib import Path
    import json
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source=emit(vocabulary);path=directory/'sampling-normalization.metal';path.write_text(source)
    report={'vocabulary':vocabulary,'source':str(path.resolve()),'sourceSha256':hashlib.sha256(source.encode()).hexdigest(),
        'entries':[{'name':'frozen_sampling_logsumexp','threadsPerThreadgroup':1024,'outputScalars':1},
                   {'name':'frozen_sampling_logprobs','threadsPerThreadgroup':1024,'outputScalars':vocabulary}],
        'inputDtype':'BF16 represented exactly in F32 words','accumulatorDtype':'F32','normalizerBoundary':'BF16',
        'compiledVocabulary':True,'runtimeVocabularyOption':False,'nativeLibraryCompiled':False,
        'samplingCompiled':False,'wholeModelParity':False}
    (directory/'sampling-normalization-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
