"""Fixed Q4 affine wide-vector projection; reduction loops exist at build time.

This component reproduces the eight-lane group reduction used by MLX wide
QMV. It does not admit QMM contexts or constitute a complete model.
"""
import re


def body(width, rows, vectors, *, vectors_per_group=None, input_storage='bf16'):
    if not isinstance(width, int) or width < 512 or width % 512:
        raise ValueError('Projection width must be aligned to512')
    if not isinstance(rows, int) or rows < 1 or not isinstance(vectors, int) or vectors < 2:
        raise ValueError('Positive rows and at least two input vectors required')
    tiles = (vectors + 4) // 5
    nv = (vectors + tiles - 1) // tiles if vectors_per_group is None else vectors_per_group
    if not isinstance(nv, int) or not 1 <= nv <= 5:
        raise ValueError('Wide QMV tiles contain one to five vectors')
    if input_storage not in ('bf16','f32'):
        raise ValueError('BF16 words or exactly representable BF16-in-F32 storage required')
    lines = ['uint lane=thread_index_in_simdgroup;uint kl=lane%8u;',
             'uint sg=simdgroup_index_in_threadgroup;',
             'uint outrow=threadgroup_position_in_grid.y*8u+sg*4u+lane/8u;',
             f'uint row=min(outrow,{rows-1}u);uint vec0=threadgroup_position_in_grid.x*{nv}u;']
    for v in range(nv):
        lines.append(f'float result{v}=0.0f;uint ix{v}=min(vec0+{v}u,{vectors-1}u)*{width}u;')
    for block in range(width // 512):
        g = f'({block*8}u+kl)'
        lines += [f'float s{block}=as_type<float>(uint(scales[row*{width//64}u+{g}])<<16);',
                  f'float b{block}=as_type<float>(uint(biases[row*{width//64}u+{g}])<<16);',
                  f'float hi{block}=s{block}/16.0f;']
        for sc in range(8):
            tag = f'{block}_{sc}'
            k0 = f'({g}*64u+{sc*8}u)'
            lines.append(f'uint w{tag}=weights[row*{width//8}u+{k0}/8u];')
            for i in range(8):
                shift = 8*(i//2)
                mask = '15u' if i % 2 == 0 else '240u'
                scale = f's{block}' if i % 2 == 0 else f'hi{block}'
                lines.append(f'float dq{tag}_{i}={scale}*float((w{tag}>>{shift}u)&{mask})+b{block};')
            for v in range(nv):
                lines.append(f'float acc{tag}_{v}=0.0f;')
                for i in range(8):
                    value=f'input[ix{v}+{k0}+{i}u]'
                    if input_storage=='bf16':value=f'as_type<float>(uint({value})<<16)'
                    lines.append(f'acc{tag}_{v}+={value}*dq{tag}_{i};')
                lines.append(f'result{v}+=acc{tag}_{v};')
    for v in range(nv):
        for shift in (4, 2, 1):
            lines.append(f'result{v}+=simd_shuffle_down(result{v},{shift}u);')
        lines += [f'uint word{v}=as_type<uint>(result{v});',
                  f'if(kl==0u&&outrow<{rows}u&&vec0+{v}u<{vectors}u)output[(vec0+{v}u)*{rows}u+outrow]=as_type<float>((word{v}+0x7fffu+((word{v}>>16)&1u))&0xffff0000u);']
    return '\n'.join(lines)+'\n'


def source(width, rows, vectors, *, name='qwen_fixed_qmv_wide', input_storage='bf16'):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name):
        raise ValueError('Invalid kernel symbol')
    storage='ushort' if input_storage=='bf16' else 'float'
    signature = f'kernel void {name}(device const {storage}* input [[buffer(0)]],device const uint* weights [[buffer(1)]],device const ushort* scales [[buffer(2)]],device const ushort* biases [[buffer(3)]],device float* output [[buffer(4)]],uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){{\n'
    return '#include <metal_stdlib>\nusing namespace metal;\n'+signature+body(width, rows, vectors,input_storage=input_storage)+'}\n'
