"""Fixed causal mask and native precise BF16 softmax, with four reads/lane."""


def source(positions):
    if type(positions) is not int or not 1<=positions<=128:raise ValueError('One SIMD32 four-read softmax geometry required')
    n=positions
    # Bind every query/key validity and causal decision before GPU emission.
    offsets=','.join(str(query*n+key)+'u' if key<n and key<=query else '0xffffffffu' for query in range(n) for key in range(128))
    fallback=','.join('0xff7f0000u' if key<n else '0xff800000u' for query in range(n) for key in range(128))
    lines=['#include <metal_stdlib>','using namespace metal;',
           f'constant uint causal_offsets[{n*128}]={{{offsets}}};',
           f'constant uint causal_fallback[{n*128}]={{{fallback}}};',
           'kernel void qwen_fixed_causal_softmax(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){',
           f'uint query=row%{n}u;threadgroup float partial_max[32];threadgroup float partial_sum[32];',
           'partial_max[lane]=-INFINITY;partial_sum[lane]=0.0f;threadgroup_barrier(mem_flags::mem_threadgroup);float maximum=-FLT_MAX;']
    for i in range(4):
        lines+=[f'uint k{i}=lane*4u+{i}u;',f'uint offset{i}=causal_offsets[query*128u+k{i}];',f'float x{i}=offset{i}!=0xffffffffu?input[(row/{n}u)*{n*n}u+offset{i}]:as_type<float>(causal_fallback[query*128u+k{i}]);',f'maximum=maximum<x{i}?x{i}:maximum;']
    lines+=['maximum=simd_max(maximum);if(lane==0u)partial_max[0]=maximum;threadgroup_barrier(mem_flags::mem_threadgroup);maximum=simd_max(partial_max[lane]);if(lane==0u)partial_max[0]=maximum;threadgroup_barrier(mem_flags::mem_threadgroup);maximum=partial_max[0];float sum=0.0f;']
    for i in range(4):lines+=[f'x{i}=metal::fast::exp(x{i}-maximum);',f'sum+=x{i};']
    lines+=['sum=simd_sum(sum);if(lane==0u)partial_sum[0]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);sum=simd_sum(partial_sum[lane]);if(lane==0u)partial_sum[0]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);float inverse=1.0f/partial_sum[0];']
    for i in range(4):lines.append(f'if(k{i}<{n}u){{uint word=as_type<uint>(x{i}*inverse);output[row*{n}u+k{i}]=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}')
    return '\n'.join(lines+['}'])+'\n'
