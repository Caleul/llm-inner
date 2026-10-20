"""Compiled elementwise BF16 softplus/sigmoid candidate, exhaustive parity required."""


def source(width,operation):
    if operation not in ('softplus','sigmoid') or not isinstance(width,int) or width<1:raise ValueError('Fixed primitive geometry required')
    common=r'''#include <metal_stdlib>
using namespace metal;
inline float bf(float x){uint w=as_type<uint>(x);return as_type<float>((w+32767u+((w>>16)&1u))&0xffff0000u);}
inline float log1p(float x){float p=1.0f+x;if(p==INFINITY)return INFINITY;if(p==1.0f)return x;return x*(metal::log(p)/(p-1.0f));}
'''
    if operation=='softplus':
        calculation=r'''uint w=as_type<uint>(x),m=w&0x7fffffffu;
float y;
if(m>0x7f800000u)y=as_type<float>(0x7fc00000u);
else if(m==0x7f800000u)y=(w&0x80000000u)?0.0f:INFINITY;
else{float e=bf(precise::exp(-abs(x)));float logarithm=bf(log1p(e));y=bf((x>0.0f?x:0.0f)+logarithm);}
'''
    else:
        calculation=r'''uint w=as_type<uint>(x),m=w&0x7fffffffu;
float y;
if(m>0x7f800000u)y=as_type<float>(0x7fc00000u);
else if(m==0x7f800000u)y=(w&0x80000000u)?0.0f:1.0f;
else{float e=bf(precise::exp(abs(x)));float denominator=bf(1.0f+e);float reciprocal=1.0f/denominator;float small=bf(reciprocal<0x1p-126f?0.0f:reciprocal);y=bf(x<0.0f?small:1.0f-small);}
'''
    return common+f'kernel void qwen_fixed_bf16_scalar(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint t [[thread_position_in_grid]]){{if(t>={width}u)return;float x=input[t];'+calculation+'output[t]=y;}\n'


def gates_source(positions,coefficient_words,bias_words):
    """Pack all chronological head decays/betas without CPU scalar expansion."""
    if len(coefficient_words)!=48 or len(bias_words)!=48 or not 1<=positions<=262144:raise ValueError('Complete gate geometry required')
    soft=source(1,'softplus');sigmoid=source(1,'sigmoid')
    common=soft[:soft.index('kernel void')]
    def calculation(text):
        kernel=text[text.index('kernel void'):]
        return kernel[kernel.index('uint w=as_type<uint>(x)'):kernel.index('output[t]=y;')]
    coefficients=','.join(str(w)+'u' for w in coefficient_words)
    biases=','.join(str(w<<16)+'u' for w in bias_words)
    return common+f'constant uint coefficients[48]={{{coefficients}}};constant uint biases[48]={{{biases}}};\n'+f'kernel void qwen_fixed_bf16_scalar(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint t [[thread_position_in_grid]]){{if(t>={positions*48}u)return;uint h=t%48u;float decay;{{float x=bf(input[t]+as_type<float>(biases[h]));'+calculation(soft)+'float product=-as_type<float>(coefficients[h])*y;decay=precise::exp(product);}float beta;{float x=input['+str(positions*48)+'u+t];'+calculation(sigmoid)+'beta=y;}output[(t/48u)*96u+h]=decay;output[(t/48u)*96u+48u+h]=beta;}\n'
