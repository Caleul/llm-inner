"""Loop-free elementary BF16 softplus candidate; native certification required."""


def softplus_body(*,small_log_shortcut=False):
    exponential='\n'.join(f'term=term*r/{degree}.0;sum=sum+term;' for degree in range(1,19))
    logarithm='\n'.join(f'power=power*z2;sum=sum+power/{degree}.0;' for degree in range(3,43,2))
    logarithm_boundary=('let logarithm=if e<=0.00390625 {e} else {qwen_bf_boundary(qwen_log_one_plus_small(e))};' if small_log_shortcut else 'let logarithm=qwen_bf_boundary(qwen_log_one_plus_small(e));')
    return '''fn qwen_exp_negative_abs(x:f32)->f32 {
let a=x.abs() as f64;
if a>100.0 {return 0.0;}
let n=(a*1.4426950408889634+0.5).floor() as i32;
let r=(n as f64)*0.6931471805599453-a;
let mut term=1.0f64;let mut sum=1.0f64;
'''+exponential+'''
let value=(sum*f64::from_bits(((1023-n) as u64)<<52)) as f32;
if value<f32::MIN_POSITIVE {0.0} else {value}
}
fn qwen_log_one_plus_small(x:f32)->f32 {
let z=(x as f64)/(2.0+x as f64);let z2=z*z;
let mut power=z;let mut sum=z;
'''+logarithm+'''
(2.0*sum) as f32
}
fn qwen_softplus_bf16(x:f32)->f32 {
let magnitude=x.to_bits() & 0x7fffffff;
if magnitude>0x7f800000 {return f32::from_bits(0x7fc00000);}
if magnitude==0x7f800000 {return if x.to_bits() & 0x80000000!=0 {0.0} else {f32::INFINITY};}
let e=qwen_bf_boundary(qwen_exp_negative_abs(x));
'''+logarithm_boundary+'''
qwen_bf_boundary((if x>0.0 {x} else {0.0})+logarithm)
}
'''
