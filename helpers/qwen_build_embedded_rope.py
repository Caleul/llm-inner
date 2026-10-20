"""Build and replay rotary math with its code/constants in a native binary."""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen_embedded_math import emit
from qwen_metal_rope import source
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('archive_compiler','reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--positions',type=int,required=True);p.add_argument('--heads',type=int,required=True);p.add_argument('--offset',type=int,default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);count=a.positions*a.heads*256
    with np.load(a.reference) as r:x=r['inputF32'];expected=r['expectedF32Words']
    if x.dtype!=np.float32 or expected.dtype!=np.uint32 or x.ndim!=2 or x.shape[1]!=count or expected.shape!=x.shape or np.any(x.view(np.uint32)&0xffff):
        raise ValueError('Complete exact BF16-in-F32 component input and output words required')
    shader=a.output/'rope.metal';archive=a.output/'rope.archive';shader.write_text(source(a.positions,a.heads,offset=a.offset))
    _,archive_compile=timed([str(a.archive_compiler.resolve()),str(shader.resolve()),str(archive.resolve()),'qwen_fixed_rope','fixed-rope-component'],stderr_path=a.output/'archive.log')
    declarations,body,metadata=emit(archive,'qwen_fixed_rope',count,count,count//256,threads=256)
    root=f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{unsafe{{'+body+'}}\n'
    harness=f'use std::io::{{Read,Write}};fn main(){{let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%({count}*4),0);for row in b.chunks_exact({count}*4){{let input:Vec<f32>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict_vectors(&input){{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}}}}'
    rust=a.output/'rope.rs';rust.write_text(declarations+root+harness)
    _,compile_metrics=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'rope')],stderr_path=a.output/'compile.log')
    output,run=timed([str((a.output/'rope').resolve())],data=x.astype('<f4').tobytes(),stderr_path=a.output/'run.log')
    actual=np.frombuffer(output,dtype='<u4').reshape(expected.shape);bad=actual!=expected
    report={'scope':'Embedded AOT rotary component only; no original-embedding complete model/context admission','wholeModelAdmitted':False,'positions':a.positions,'heads':a.heads,'offset':a.offset,'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'archiveCompile':archive_compile,'compile':compile_metrics,'run':run,'compiledMath':metadata,'binarySha256':digest(a.output/'rope'),'referenceSha256':digest(a.reference),'runtimeShaderCompilation':False,'externalModelRequired':False}
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()
