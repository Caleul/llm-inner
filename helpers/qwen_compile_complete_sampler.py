"""Assemble the frozen numerical sampler into the complete executable source.

Each invocation owns its temporary arrays; RNG state belongs to one generation.
Libraries are compiled build assets, embedded statically, never runtime files.
"""
import json
from pathlib import Path

def emit(directory,vocabulary):
    if vocabulary!=248320:raise ValueError('Pinned native sampling vocabulary required')
    directory=Path(directory)
    source=''
    for name,filename in [('FROZEN_SAMPLING_NORMALIZATION','normalization.archive'),('FROZEN_SAMPLING_TOP_P','top-p.archive'),('FROZEN_SAMPLING_CATEGORICAL','categorical.archive')]:
        source+='static '+name+':&[u8]=include_bytes!('+json.dumps(str((directory/filename).resolve()))+');\n'
    source+='fn sample_next_token(input:&[f32],key:&mut FrozenSamplingKey)->Result<u32,String>{\n'
    source+='if input.len()!=248320{return Err("Invalid compiled sampling vocabulary".to_owned())}\n'
    source+='let n=evaluate_owned_group_with_constants(&input,FROZEN_SAMPLING_NORMALIZATION,"frozen_sampling_logsumexp",1,&[],1024);let mut incoming=input.to_vec();incoming.push(n[0]);let normalized=evaluate_owned_group_with_constants(&incoming,FROZEN_SAMPLING_NORMALIZATION,"frozen_sampling_logprobs",248320,&[],1024);let mut indices:Vec<usize>=(0..248320).collect();indices.sort_by(|&i,&j|{let key=|x:f32|{let b=x.to_bits();if b&0x7fffffff<0x00800000{f32::from_bits(b&0x80000000)}else{x}};let a=key(normalized[i]);let b=key(normalized[j]);match(a.is_nan(),b.is_nan()){(true,true)=>std::cmp::Ordering::Equal,(true,false)=>std::cmp::Ordering::Greater,(false,true)=>std::cmp::Ordering::Less,_=>a.partial_cmp(&b).unwrap()}});let sorted:Vec<f32>=indices.iter().map(|&i|normalized[i]).collect();let probs=evaluate_owned_group_with_constants(&sorted,FROZEN_SAMPLING_TOP_P,"frozen_top_p_exp",248320,&[],1024);let mass=evaluate_owned_group_with_constants(&probs,FROZEN_SAMPLING_TOP_P,"frozen_top_p_mass",248320,&[],1024);let mut joined=normalized.clone();joined.extend(&sorted);joined.extend(&probs);joined.extend(&mass);let masked=evaluate_owned_group_with_constants(&joined,FROZEN_SAMPLING_TOP_P,"frozen_top_p_mask",248320,&[],1024);let top_k=frozen_top_k(&masked)?;let uniform=key.vector_uniform_f32();let inner=evaluate_owned_group_with_constants(&uniform,FROZEN_SAMPLING_CATEGORICAL,"frozen_gumbel_negative_log",248320,&[],1024);let gumbel=evaluate_owned_group_with_constants(&inner,FROZEN_SAMPLING_CATEGORICAL,"frozen_gumbel_negative_log",248320,&[],1024);let mut add=gumbel;add.extend(&top_k);let score=evaluate_owned_group_with_constants(&add,FROZEN_SAMPLING_CATEGORICAL,"frozen_gumbel_add",248320,&[],1024);let token=evaluate_owned_group_with_constants(&score,FROZEN_SAMPLING_CATEGORICAL,"frozen_gumbel_argmax",1,&[],1024);Ok(token[0].to_bits())}\n'
    return source
