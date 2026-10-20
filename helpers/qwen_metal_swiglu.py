"""Fixed-width BF16 SwiGLU preserving each native dtype boundary."""


def source(width,*,gate_only=False,silu_only=False):
    if not isinstance(width,int) or width<1:raise ValueError('Complete positive SwiGLU width required')
    if gate_only and silu_only:raise ValueError('Distinct activation semantics required')
    lines=['#include <metal_stdlib>','using namespace metal;',
        ('kernel void '+('qwen_bf16_silu' if silu_only else 'qwen_bf16_attention_gate' if gate_only else 'qwen_bf16_swiglu')+'(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint i [[thread_position_in_grid]]){'),
        f'if(i>={width}u)return;float x=input[i];'+('' if silu_only else f'float up=input[{width}u+i];')]
    serial=0
    def f32(expression):
        nonlocal serial
        name=f'p{serial}';serial+=1
        lines.extend([f'float {name}=({expression});',f'uint {name}_word=as_type<uint>({name});',
            f'{name}=as_type<float>((({name}_word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({name}_word&0x7fffffffu)<0x00800000u)?({name}_word&0x80000000u):{name}_word));'])
        return name
    def bf16(value):
        nonlocal serial
        name=f'p{serial}';serial+=1
        lines.extend([f'uint {name}_word=as_type<uint>({value});',f'float {name}=as_type<float>(({name}_word+0x7fffu+(({name}_word>>16)&1u))&0xffff0000u);'])
        return name
    exponential=bf16(f32('metal::precise::exp(metal::abs(x))'))
    denominator=bf16(f32(f'1.0f+{exponential}'))
    reciprocal=bf16(f32(f'1.0f/{denominator}'))
    sigmoid=bf16(f32(f'x<0.0f?{reciprocal}:1.0f-{reciprocal}'))
    if gate_only:result=bf16(f32(f'{sigmoid}*up'))
    else:
        silu=bf16(f32(f'x*{sigmoid}'))
        result=silu if silu_only else bf16(f32(f'{silu}*up'))
    lines.extend([f'output[i]={result};','}']);return '\n'.join(lines)+'\n'
