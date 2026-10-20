"""Explicit BF16 input conversion before original-embedding math.

The native checkpoint embedding dtype is BF16. The wire interface uses F32;
its conversion cannot be deferred until after RMS/projection computation.
"""

def expression(value):
    # RMS math canonicalizes NaNs. Preserve the BF16 conversion's payload here
    # and avoid integer-rounding overflow turning a NaN into an infinity.
    return '{let w=('+value+' as f32).to_bits();let b=if w&0x7fffffff>0x7f800000{(w&0xffff0000)|0x00400000}else{w.wrapping_add(32767+((w>>16)&1))&0xffff0000};f32::from_bits(b) as f64}'


def entry(width):
    if not isinstance(width,int) or width<1:raise ValueError('Full positive embedding width required')
    return 'let converted=['+','.join(expression(f'input[{i}]') for i in range(width))+'];let input=&converted[..];\n'
