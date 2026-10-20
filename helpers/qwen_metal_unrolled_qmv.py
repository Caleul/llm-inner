"""Fixed-geometry Q4 QMV source; all projection iterations are build-time.

The public owning Rust function must embed coefficient buffers and close all
input dependencies. This kernel alone is a numerical component, not a model.
"""
import re


def source(width,rows,*,name='qwen_fixed_qmv'):
    if not isinstance(width,int) or width<512 or width%512 or not isinstance(rows,int) or rows<1:
        raise ValueError('Complete QMV geometry aligned to512 required')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',name):raise ValueError('Invalid kernel symbol')
    lines=['#include <metal_stdlib>','using namespace metal;',
        f'kernel void {name}(device const float* input [[buffer(0)]],device const uint* weights [[buffer(1)]],device const ushort* scales [[buffer(2)]],device const ushort* biases [[buffer(3)]],device float* output [[buffer(4)]],uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){{',
        f'uint row=group.x;if(row>={rows}u)return;float acc=0.0f;']
    serial=0
    def f32(expr):
        nonlocal serial
        value=f'p{serial}';serial+=1
        lines.extend([f'float {value}=({expr});',f'uint {value}_word=as_type<uint>({value});',
            f'{value}=as_type<float>((({value}_word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({value}_word&0x7fffffffu)<0x00800000u)?({value}_word&0x80000000u):{value}_word));'])
        return value
    def bf16(value):
        nonlocal serial
        result=f'p{serial}';serial+=1
        lines.extend([f'uint {result}_word=as_type<uint>({value});',
            f'float {result}=as_type<float>(({result}_word+0x7fffu+(({result}_word>>16)&1u))&0xffff0000u);'])
        return result
    for block in range(width//512):
        start=f'({block*512}u+lane*16u)'
        scale=f32(f'as_type<float>(uint(scales[row*{width//64}u+{start}/64u])<<16)')
        bias=f32(f'as_type<float>(uint(biases[row*{width//64}u+{start}/64u])<<16)')
        packed=[]
        for word in range(2):
            ident=f'w{block}_{word}';lines.append(f'uint {ident}=weights[row*{width//8}u+{start}/8u+{word}u];');packed.append(ident)
        xs=[f32(f'input[{start}+{i}u]') for i in range(16)]
        total='0.0f';dot='0.0f'
        for group_index in range(4):
            subtotal=xs[group_index*4];products=[]
            for i in range(4):
                offset=group_index*4+i;x=xs[offset]
                if i:subtotal=bf16(f32(f'{subtotal}+{x}'))
                coefficient=f'float(({packed[offset//8]}>>{4*(offset%8)})&15u)'
                if i:
                    threshold=0x00800000+i*4*0x00800000
                    operand=f'as_type<float>(((as_type<uint>({x})&0x7fffffffu)<{threshold}u)?(as_type<uint>({x})&0x80000000u):as_type<uint>({x}))'
                else:operand=x
                products.append(f32(f'{operand}*{coefficient}'))
            total=f32(f'{total}+{subtotal}')
            partial=products[0]
            for product in products[1:]:partial=f32(f'{partial}+{product}')
            dot=f32(f'{dot}+{partial}')
        contribution=f32(f'fma({scale},{dot},{f32(f"{total}*{bias}")})')
        new=f32(f'acc+{contribution}');lines.append(f'acc={new};')
    for shift in (1,2,4,8,16):
        new=f32(f'acc+simd_shuffle_down(acc,{shift}u)');lines.append(f'acc={new};')
    final=bf16('acc');lines.extend([f'if(lane==0u)output[row]={final};','}'])
    return '\n'.join(lines)+'\n'
