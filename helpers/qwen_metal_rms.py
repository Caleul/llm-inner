"""Fixed geometry RMS shader; numerical admission requires native replay.

The two BF16 boundaries and the native SIMD/threadgroup reduction are
preserved. All tiles are expanded during emission, not iterated at inference.
"""


def source(gamma, *, eps=1e-6, threads=1024, reads=4,heads=1):
    width=len(gamma)
    if width<1 or threads<32 or threads>1024 or threads%32 or reads!=4:
        raise ValueError('Complete SIMD32 RMS geometry required')
    if any(type(v) is not int or not 0<=v<=65535 for v in gamma):
        raise ValueError('Exact BF16 gamma words required')
    if type(heads) is not int or heads<1:raise ValueError('Complete positive RMS head geometry required')
    lines=['#include <metal_stdlib>','using namespace metal;',
           'constant ushort gamma_words[]={'+','.join(str(v) for v in gamma)+'};',
           'kernel void qwen_fixed_rms(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint lid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint group [[simdgroup_index_in_threadgroup]],uint3 row [[threadgroup_position_in_grid]]){',
           f'if(row.x>={heads}u)return;input+=row.x*{width}u;output+=row.x*{width}u;',
           'threadgroup float partial[32];threadgroup float inverse;',
           'float acc=0.0f;']
    offsets=[]
    for tile in range(0,width,threads*reads):
        for i in range(reads):
            name=f'x{tile}_{i}';index=f'{tile+i}u+lid*4u'
            lines.extend([f'float {name}=0.0f;',f'if({index}<{width}u){{{name}=input[{index}];acc=acc+({name}*{name});}}'])
            offsets.append((name,index))
    lines.extend(['acc=simd_sum(acc);', 'if(group==0u)partial[lane]=0.0f;',
                  'threadgroup_barrier(mem_flags::mem_threadgroup);',
                  'if(lane==0u)partial[group]=acc;',
                  'threadgroup_barrier(mem_flags::mem_threadgroup);',
                  f'if(group==0u){{float sum=simd_sum(partial[lane]);if(lane==0u)inverse=metal::precise::rsqrt(sum/{width}.0f+{eps:.17g}f);}}',
                  'threadgroup_barrier(mem_flags::mem_threadgroup);'])
    for name,index in offsets:
        lines.extend([f'if({index}<{width}u){{float normalized={name}*inverse;',
                      'uint word=as_type<uint>(normalized);',
                      'word=((word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((word+0x7fffu+((word>>16)&1u))&0xffff0000u);',
                      f'float product=as_type<float>(word)*as_type<float>(uint(gamma_words[{index}])<<16);',
                      'word=as_type<uint>(product);',
                      f'output[{index}]=as_type<float>(((word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((word+0x7fffu+((word>>16)&1u))&0xffff0000u));}}'])
    return '\n'.join(lines+['}'])+'\n'
