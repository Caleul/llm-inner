"""Compile-time chronological Dk128 recurrence with local state only.

Projection and sequence iterations are expanded by the compiler. Every
thread owns four causal state coordinates for one value output. This is a
component until its q/k/v/g/beta dependencies are closed inside its owner.
"""


def source(positions,*,key_heads=16,value_heads=48,value_width=128,include_final_state=True):
    if not isinstance(positions,int) or not 1<=positions<=262144:raise ValueError('Complete positive causal context required')
    if any(not isinstance(x,int) or x<1 for x in (key_heads,value_heads,value_width)) or value_heads%key_heads or value_width%8:
        raise ValueError('Complete packed Dk128 geometry required')
    qsize=key_heads*128;vsize=value_heads*value_width;stride=2*qsize+vsize+2*value_heads
    lines=['#include <metal_stdlib>','using namespace metal;',
        'kernel void qwen_fixed_delta(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){',
        f'uint row=group.x;if(row>={vsize}u)return;uint head=row/{value_width}u;uint kh=head/{value_heads//key_heads}u;',
        'float state0=0.0f,state1=0.0f,state2=0.0f,state3=0.0f;']
    serial=0
    def f32(expr):
        nonlocal serial
        name=f'p{serial}';serial+=1
        lines.extend([f'float {name}=({expr});',f'uint {name}_word=as_type<uint>({name});',
            f'{name}=as_type<float>((({name}_word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({name}_word&0x7fffffffu)<0x00800000u)?({name}_word&0x80000000u):{name}_word));'])
        return name
    def reduce(pairs):
        value='0.0f'
        for a,b in pairs:value=f32(f'fma({a},{b},{value})')
        for shift in (1,2,4,8,16):value=f32(f'{value}+simd_shuffle_down({value},{shift}u)')
        return value
    for position in range(positions):
        offset=position*stride
        q=[f32(f'input[{offset}u+kh*128u+lane*4u+{i}u]') for i in range(4)]
        k=[f32(f'input[{offset+qsize}u+kh*128u+lane*4u+{i}u]') for i in range(4)]
        v=f32(f'input[{offset+2*qsize}u+row]');g=f32(f'input[{offset+2*qsize+vsize}u+head]');beta=f32(f'input[{offset+2*qsize+vsize+value_heads}u+head]')
        decayed=[f32(f'state{i}*{g}') for i in range(4)]
        memory=reduce(zip(decayed,k));memory=f32(f'simd_shuffle({memory},0u)');difference=f32(f'{v}-{memory}');delta=f32(f'{difference}*{beta}')
        states=[f32(f'fma({k[i]},{delta},{decayed[i]})') for i in range(4)]
        for i,state in enumerate(states):lines.append(f'state{i}={state};')
        value=reduce(zip(states,q));lines.append(f'uint rounded{position}=as_type<uint>({value});')
        lines.append(f'if(lane==0u)output[{position*vsize}u+row]=as_type<float>((rounded{position}+0x7fffu+((rounded{position}>>16)&1u))&0xffff0000u);')
    if include_final_state:
        for i in range(4):lines.append(f'output[{positions*vsize}u+row*128u+lane*4u+{i}u]=state{i};')
    lines.append('}');return '\n'.join(lines)+'\n'
