"""Embedded elementwise math replacing expanded CPU blocks; parity required."""

def source(width,operation):
    if type(width) is not int or width<1 or operation not in ('embedding','residual','gated_product'):
        raise ValueError('Complete fixed elementwise operation required')
    kernel='qwen_fixed_'+operation
    signature=f'kernel void {kernel}(device const uint* input [[buffer(0)]],device uint* output [[buffer(1)]],uint i [[thread_position_in_grid]])'+'{'
    lines=['#include <metal_stdlib>','using namespace metal;',signature,f'if(i>={width}u)return;']
    if operation=='embedding':
        lines+=['uint w=input[i];uint magnitude=w&0x7fffffffu;',
                'w=magnitude>0x7f800000u?0x7fc00000u:(magnitude<0x00800000u?(w&0x80000000u):w);',
                'output[i]=(w+0x7fffu+((w>>16)&1u))&0xffff0000u;']
    else:
        lines+=['float left=as_type<float>(input[i]);',f'float right=as_type<float>(input[{width}u+i]);']
        def boundary(name,expr):
            lines.extend([f'float {name}={expr};',f'uint {name}_word=as_type<uint>({name});',f'{name}_word=(({name}_word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({name}_word&0x7fffffffu)<0x00800000u)?({name}_word&0x80000000u):{name}_word);',f'{name}=as_type<float>({name}_word);'])
        boundary('value','left+right' if operation=='residual' else 'left*right')
        if operation=='gated_product':boundary('product',f'value*as_type<float>(input[{2*width}u+i])')
        word='value_word' if operation=='residual' else 'product_word'
        lines.append(f'output[i]=({word}+0x7fffu+(({word}>>16)&1u))&0xffff0000u;')
    return '\n'.join(lines+['}'])+'\n'
