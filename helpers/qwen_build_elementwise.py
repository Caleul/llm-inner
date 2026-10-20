"""Replay embedded mathematical elementwise kernels against pinned native words."""
import argparse,json
from pathlib import Path
import numpy as np
from qwen_metal_elementwise import source
from qwen_embedded_math import emit
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','archive_compiler','output'):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);m=json.loads(a.reference.with_suffix('.json').read_text());op=m['operation'];width=m['width']
    if digest(a.reference)!=m['referenceSha256']:raise ValueError('Native elementwise reference changed')
    with np.load(a.reference) as z:x=z['inputF32'];expected=z['expectedF32Words']
    factors={'embedding':1,'residual':2,'gated_product':3}
    if op not in factors or x.dtype!=np.float32 or x.shape!=(m['cases'],width*factors[op]) or expected.dtype!=np.uint32 or expected.shape!=(m['cases'],width):raise ValueError('Complete elementwise geometry required')
    metal=a.output/'math.metal';archive=a.output/'math.archive';metal.write_text(source(width,op));kernel='qwen_fixed_'+op
    timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(archive.resolve()),kernel,op],stderr_path=a.output/'archive.log')
    decl,body,math=emit(archive,kernel,x.shape[1],width,(width+255)//256,256)
    harness=r'use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();for tile in b.chunks_exact(COUNT*4){let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict(&input){std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}'.replace('COUNT',str(x.shape[1]))
    rust=a.output/'elementwise.rs';rust.write_text(decl+'pub fn predict(input:&[f32])->Vec<f32>{unsafe{'+body+'}}'+harness);binary=a.output/'elementwise'
    _,compile_metrics=timed(['rustc','--edition=2021','-O',str(rust),'-o',str(binary)],stderr_path=a.output/'compile.log')
    raw,run=timed([str(binary.resolve())],data=x.tobytes(),stderr_path=a.output/'run.log');actual=np.frombuffer(raw,dtype=np.uint32).reshape(expected.shape);bad=np.argwhere(actual!=expected)
    report={'operation':op,'scope':m['scope'],'wholeModelAdmitted':False,'width':width,'cases':m['cases'],'comparisons':int(actual.size),'divergences':int(len(bad)),'firstDivergences':[{'index':v.tolist(),'actual':int(actual[tuple(v)]),'expected':int(expected[tuple(v)])} for v in bad[:12]],'referenceSha256':digest(a.reference),'sourceSha256':digest(rust),'binarySha256':digest(binary),'compile':compile_metrics,'run':run,'math':math}
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected);(a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));return int(len(bad)!=0)

if __name__=='__main__':raise SystemExit(main())
