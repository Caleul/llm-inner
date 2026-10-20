"""Fixed T1 Q4 projection with four independent rows per SIMD group.

Pure input producers are factored at emission time. Each output keeps its own
coefficient stream, accumulator and certified reduction order.
"""


def body(width,rows):
    if any(not isinstance(v,int) for v in (width,rows)) or width<512 or width%512 or rows<8 or rows%8:
        raise ValueError('Complete width512 and row8 aligned geometry required')
    lines=['uint lane=thread_index_in_simdgroup;',
           'uint base_row=threadgroup_position_in_grid.x*8u+simdgroup_index_in_threadgroup*4u;',
           'float acc0=0.0f,acc1=0.0f,acc2=0.0f,acc3=0.0f;']
    serial=0;cache={}
    def value(kind,expr):
        nonlocal serial
        key=(kind,expr)
        if key in cache:return cache[key]
        name=f'p{serial}';serial+=1;cache[key]=name
        if kind=='f32':
            lines.extend([f'float {name}=({expr});',f'uint {name}_word=as_type<uint>({name});',
                f'{name}=as_type<float>((({name}_word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({name}_word&0x7fffffffu)<0x00800000u)?({name}_word&0x80000000u):{name}_word));'])
        elif kind=='bf16':
            lines.extend([f'uint {name}_word=as_type<uint>({expr});',f'float {name}=as_type<float>(({name}_word+0x7fffu+(({name}_word>>16)&1u))&0xffff0000u);'])
        else:lines.append(f'float {name}=({expr});')
        return name
    def f32(expr):return value('f32',expr)
    def bf16(expr):return value('bf16',expr)
    for block in range(width//512):
        start=f'({block*512}u+lane*16u)'
        xs=[f32(f'input[{start}+{i}u]') for i in range(16)]
        total='0.0f';operands=[]
        for gi in range(4):
            subtotal=xs[gi*4]
            for i in range(4):
                x=xs[gi*4+i]
                if i:subtotal=bf16(f32(f'{subtotal}+{x}'))
                if i:
                    threshold=0x00800000+i*4*0x00800000
                    operand=value('raw',f'as_type<float>(((as_type<uint>({x})&0x7fffffffu)<{threshold}u)?(as_type<uint>({x})&0x80000000u):as_type<uint>({x}))')
                else:operand=x
                operands.append(operand)
            total=f32(f'{total}+{subtotal}')
        for row in range(4):
            rowexpr=f'(base_row+{row}u)'
            scale=f32(f'as_type<float>(uint(scales[{rowexpr}*{width//64}u+{start}/64u])<<16)')
            bias=f32(f'as_type<float>(uint(biases[{rowexpr}*{width//64}u+{start}/64u])<<16)')
            packed=[]
            for word in range(2):
                name=f'w{block}_{row}_{word}';packed.append(name)
                lines.append(f'uint {name}=weights[{rowexpr}*{width//8}u+{start}/8u+{word}u];')
            dot='0.0f'
            for gi in range(4):
                products=[]
                for i in range(4):
                    offset=gi*4+i
                    coefficient=f'float(({packed[offset//8]}>>{4*(offset%8)})&15u)'
                    products.append(f32(f'{operands[offset]}*{coefficient}'))
                partial=products[0]
                for product in products[1:]:partial=f32(f'{partial}+{product}')
                dot=f32(f'{dot}+{partial}')
            contribution=f32(f'fma({scale},{dot},{f32(f"{total}*{bias}")})')
            updated=f32(f'acc{row}+{contribution}');lines.append(f'acc{row}={updated};')
    for row in range(4):
        for shift in (1,2,4,8,16):
            updated=f32(f'acc{row}+simd_shuffle_down(acc{row},{shift}u)');lines.append(f'acc{row}={updated};')
        result=bf16(f'acc{row}');lines.append(f'if(lane==0u)output[base_row+{row}u]={result};')
    return '\n'.join(lines)+'\n'


def source(width,rows):
    signature='kernel void qwen_fixed_qmv(device const float* input [[buffer(0)]],device const uint* weights [[buffer(1)]],device const ushort* scales [[buffer(2)]],device const ushort* biases [[buffer(3)]],device float* output [[buffer(4)]],uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){\n'
    return '#include <metal_stdlib>\nusing namespace metal;\n'+signature+body(width,rows)+'}\n'
