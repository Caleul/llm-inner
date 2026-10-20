"""Candidate unrolled single-position24/4-head attention, width256.

Queries/keys remain dependencies even for one key: nonfinite scores propagate.
This is a bounded component and does not narrow the final context contract.
"""


def source():
    lines=['#include <metal_stdlib>','using namespace metal;',
        'kernel void qwen_single_attention(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){',
        'uint head=group;uint kv=head/6u;float sum=0.0f;']
    for block in range(8):
        lines += [f'{{uint d=lane+{block*32}u;float q=input[head*256u+d]*0.0625f;float k=input[6144u+kv*256u+d];sum=metal::fma(q,k,sum);}}']
    for shift in (1,2,4,8,16):lines += [f'sum+=simd_shuffle_xor(sum,{shift}u);']
    lines += ['bool finite=isfinite(sum);']
    for block in range(8):
        lines += [f'{{uint d=lane+{block*32}u;float v=input[7168u+kv*256u+d];float y=finite?metal::fma(v,1.0f,0.0f):as_type<float>(0x7fc00000u);uint word=as_type<uint>(y);word=((word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:(((word&0x7fffffffu)<0x00800000u)?(word&0x80000000u):word);output[head*256u+d]=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}']
    return '\n'.join(lines+['}'])+'\n'
