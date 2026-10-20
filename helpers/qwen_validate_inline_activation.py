"""Exhaustive BF16 activation lowering replay, including native nonfinite bits."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from qwen_inline_math import MathInliner
from qwen_silu_scalar import silu_body
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    ref=np.load(a.reference)
    if not np.array_equal(ref['words'],np.arange(65536,dtype=np.uint16)):
        raise ValueError('Complete BF16 bit domain required')
    inliner=MathInliner(silu_body())
    source=a.output/'activation.rs'
    with source.open('w') as out:
        out.write('#![allow(warnings)]\n')
        for name in ['sigmoid','silu']:
            value=inliner.expression(f'qwen_{name}_bf16(x)').replace(';',';\n')
            out.write(f'#[no_mangle]\npub fn compiled_{name}(x:f32)->f32{{{value}}}\n')
        out.write('use std::io::{Read,Write};fn main(){let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();'
            'for b in bytes.chunks_exact(2){let x=f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32)<<16);'
            'for y in [compiled_sigmoid(x),compiled_silu(x)]{std::io::stdout().write_all(&((y.to_bits()>>16) as u16).to_le_bytes()).unwrap();}}}')
    binary=a.output/'activation'
    _,compile_metrics=timed(['rustc','--edition=2021','--cap-lints','allow','-O',str(source),'-o',str(binary)],stderr_path=a.output/'compile.log')
    data,execute_metrics=timed([str(binary.resolve())],data=ref['words'].astype('<u2').tobytes(),stderr_path=a.output/'execute.log')
    actual=np.frombuffer(data,dtype='<u2').reshape(65536,2)
    expected=np.stack([ref['sigmoid'],ref['silu']],axis=1)
    finite=(ref['words']&0x7f80)!=0x7f80
    report={'scope':'Activation primitive only; no whole-model admission','backend':'native MLX Metal BF16 reference',
        'referenceSha256':digest(a.reference),'sourceSha256':digest(source),'binarySha256':digest(binary),
        'sourceBytes':source.stat().st_size,'binaryBytes':binary.stat().st_size,
        'patterns':65536,'comparisons':131072,'finiteMismatches':int(np.count_nonzero(actual[finite]!=expected[finite])),
        'nonfiniteMismatches':int(np.count_nonzero(actual[~finite]!=expected[~finite])),
        'mathHelpersIncorporated':True,'runtimeActivationTable':False,'compile':compile_metrics,'execute':execute_metrics}
    bad=np.argwhere(actual!=expected)
    report['firstDivergences']=[{'inputBits':int(row),'kind':['sigmoid','silu'][col],
        'actualBits':int(actual[row,col]),'expectedBits':int(expected[row,col])} for row,col in bad[:20]]
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return int(bool(len(bad)))


if __name__=='__main__':raise SystemExit(main())
