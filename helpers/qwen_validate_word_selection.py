"""Replay original branch selections and equivalent masks on IEEE F32 words."""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen_inline_math import MathInliner
from qwen_metal_scalar_expression import METAL_QMV_MATH,branchless_rounding_source
from qwen_self_contained_run import timed,digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--random-patterns',type=int,default=2000000)
    args=parser.parse_args();p=args.output;p.mkdir(parents=True,exist_ok=True)
    parts=['#![allow(warnings)]']
    for i,s in enumerate([METAL_QMV_MATH,branchless_rounding_source()]):
        emitter=MathInliner(s)
        parts.append(f'fn flush{i}(x:f32)->u32{{'+emitter.expression('metal_f32(x)')+'.to_bits()}')
        parts.append(f'fn round{i}(x:f32)->u32{{('+emitter.expression('metal_bf16(x as f64)')+' as f32).to_bits()}')
    parts.append('use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();let mut out=Vec::new();'
        'for word in b.chunks_exact(4){let x=f32::from_bits(u32::from_le_bytes(word.try_into().unwrap()));'
        'for y in [flush0(x),flush1(x),round0(x),round1(x)]{out.extend_from_slice(&y.to_le_bytes());}}std::io::stdout().write_all(&out).unwrap();}')
    source=p/'selection.rs';source.write_text('\n'.join(parts));binary=p/'selection'
    _,compile_metrics=timed(['rustc','--edition=2021','-O',str(source),'-o',str(binary)],stderr_path=p/'compile.log')
    rng=np.random.default_rng(38)
    words=np.concatenate([np.arange(65536,dtype=np.uint32)<<16,
        rng.integers(0,2**32,size=args.random_patterns,dtype=np.uint32),
        np.array([0,1,0x007fffff,0x00800000,0x7f7fffff,0x7f800000,0x7f800001,0xff800000,0x80000000],dtype=np.uint32)])
    raw,execute_metrics=timed([str(binary.resolve())],data=words.astype('<u4').tobytes())
    out=np.frombuffer(raw,dtype='<u4').reshape(-1,4)
    bad=int(np.count_nonzero(out[:,0]!=out[:,1])+np.count_nonzero(out[:,2]!=out[:,3]))
    report={'scope':'Word-selection equivalence corpus and disjoint-predicate identity; not whole-model parity',
        'inputPatterns':len(words),'comparisons':2*len(words),'mismatches':bad,
        'rule':'Disjoint canonical-NaN and flush predicates select original words using wrapping masks',
        'newFloatingPointOperations':False,'arithmeticReassociation':False,
        'sourceSha256':digest(source),'binarySha256':digest(binary),'compile':compile_metrics,'execute':execute_metrics}
    (p/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    return int(bad!=0)


if __name__=='__main__':raise SystemExit(main())
