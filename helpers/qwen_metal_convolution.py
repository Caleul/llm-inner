"""Fixed single-position causal depthwise convolution and BF16 SiLU.

All four chronological taps remain defined, including padded zero products.
This component does not certify multi-position convolution or model parity.
"""
from qwen_metal_swiglu import source as silu_source


def source(weights,*,positions=1):
    if type(positions) is not int or not 1<=positions<=262144:
        raise ValueError('Complete positive causal context required')
    if not weights or any(len(row)!=4 for row in weights):
        raise ValueError('Complete chronological four-tap coefficients required')
    if any(type(v) is not int or not 0<=v<=65535 for row in weights for v in row):
        raise ValueError('Exact BF16 coefficients required')
    width=len(weights)
    text=silu_source(width*positions,silu_only=True).replace('qwen_bf16_silu','qwen_fixed_conv_silu')
    constants='constant ushort conv_words[]={'+','.join(str(v) for row in weights for v in row)+'};\n'
    text=text.replace('using namespace metal;\n','using namespace metal;\n'+constants)
    taps=['float acc=0.0f;']
    if positions>1:taps.append(f'uint position=i/{width}u;uint channel=i%{width}u;')
    for tap in range(4):
        x='input[i]' if tap==3 else '0.0f' if positions==1 else f'(position>={3-tap}u?input[i-{(3-tap)*width}u]:0.0f)'
        index='i' if positions==1 else 'channel'
        taps.append(f'acc=fma({x},as_type<float>(uint(conv_words[{index}*4u+{tap}u])<<16),acc);')
    taps.extend(['uint conv_word=as_type<uint>(acc);',
                 'float x=as_type<float>(((conv_word&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((conv_word+0x7fffu+((conv_word>>16)&1u))&0xffff0000u));'])
    return text.replace('float x=input[i];','\n'.join(taps))
