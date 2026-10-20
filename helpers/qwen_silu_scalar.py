"""Elementary BF16 SiLU preserving the native Metal BF16/FTZ boundaries."""


def silu_body():
    terms=[]
    for degree in range(1,19):
        terms.append(f'    term = term * r / {degree}.0; sum = sum + term;')
    return '''#[inline(never)]
fn qwen_bf_boundary(x:f32)->f32 {
    let word=x.to_bits();
    f32::from_bits(word.wrapping_add(32767+((word>>16)&1)) & 4294901760)
}
#[inline(never)]
fn qwen_elementary_exp_abs(x:f32)->f32 {
    let a=x.abs() as f64;
    if a>89.0 {return f32::INFINITY;}
    let n=(a*1.4426950408889634+0.5).floor() as i32;
    let r=a-(n as f64)*0.6931471805599453;
    let mut term=1.0f64; let mut sum=1.0f64;
'''+ '\n'.join(terms)+'''
    (sum*f64::from_bits(((n+1023) as u64)<<52)) as f32
}
#[inline(never)]
fn qwen_sigmoid_bf16(x:f32)->f32 {
    let magnitude=x.to_bits() & 0x7fffffff;
    if magnitude>0x7f800000 {return f32::from_bits(0x7fc00000);}
    if magnitude==0x7f800000 {return if x.to_bits() & 0x80000000!=0 {0.0} else {1.0};}
    let e=qwen_bf_boundary(qwen_elementary_exp_abs(x));
    let denominator=qwen_bf_boundary(1.0+e);
    let reciprocal=1.0/denominator;
    let y=qwen_bf_boundary(if reciprocal<f32::MIN_POSITIVE {0.0} else {reciprocal});
    qwen_bf_boundary(if x<0.0 {y} else {1.0-y})
}
#[inline(never)]
fn qwen_silu_bf16(x:f32)->f32 {
    let word=x.to_bits();
    if word & 0x7fffffff>0x7f800000 || word==0xff800000 {return f32::from_bits(0x7fc00000);}
    let product=x*qwen_sigmoid_bf16(x);
    qwen_bf_boundary(if product.abs()<f32::MIN_POSITIVE {f32::from_bits(product.to_bits() & 2147483648)} else {product})
}
'''
