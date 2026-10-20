"""Emit frozen top-k masking; complete numerical sampling is still required.

MLX 0.32.3 Metal ArgPartition delegates to its ascending merge sort.
Equal values retain input order, and NaNs follow finite values.
"""


def emit(vocabulary,top_k):
    if type(vocabulary) is not int or type(top_k) is not int or not 0<top_k<vocabulary:
        raise ValueError('Fixed actual vocabulary and top-k required')
    return f'''
fn frozen_top_k(logprobs:&[f32])->Result<Vec<f32>,String>{{
    if logprobs.len()!={vocabulary}{{return Err("Invalid compiled sampling vocabulary".to_owned())}}
    let mut indices:Vec<usize>=(0..{vocabulary}).collect();
    indices.sort_by(|&i,&j|{{
        let key=|value:f32|{{let bits=value.to_bits();
            if bits&0x7fffffffu32<0x00800000u32{{f32::from_bits(bits&0x80000000u32)}}else{{value}}}};
        let a=-key(logprobs[i]);let b=-key(logprobs[j]);
        match (a.is_nan(),b.is_nan()){{
            (true,true)=>std::cmp::Ordering::Equal,
            (true,false)=>std::cmp::Ordering::Greater,
            (false,true)=>std::cmp::Ordering::Less,
            (false,false)=>a.partial_cmp(&b).unwrap(),
        }}
    }});
    let mut result=logprobs.to_vec();
    for &index in &indices[{top_k}..]{{result[index]=f32::NEG_INFINITY}}
    Ok(result)
}}
'''
