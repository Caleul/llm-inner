"""Replay complete trained gates against pinned independent native outputs."""
import argparse,json
from pathlib import Path
import numpy as np
from qwen_metal_bf16_gates import gates_source
from qwen_embedded_math import emit
from qwen_self_contained_run import timed,digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','archive_compiler','output'):p.add_argument(name,type=Path)
    a=p.parse_args();m=json.loads(a.reference.with_suffix('.json').read_text());n=m['positions']
    if digest(a.reference)!=m['referenceSha256'] or m['heads']!=48:raise ValueError('Complete unchanged reference required')
    with np.load(a.reference) as z:x=z['inputF32'].copy();expected=z['expectedF32Words'].copy()
    if x.dtype!=np.float32 or x.shape!=(n*96,) or expected.dtype!=np.uint32 or expected.shape!=(n,96):raise ValueError('Complete gate geometry required')
    a.output.mkdir(parents=True,exist_ok=True);metal=a.output/'math.metal';archive=a.output/'math.archive'
    metal.write_text(gates_source(n,m['derivedCoefficientWords'],m['dtBiasWords']))
    timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(archive.resolve()),'qwen_fixed_bf16_scalar','trained-gates'],stderr_path=a.output/'archive.log')
    decl,body,math=emit(archive,'qwen_fixed_bf16_scalar',n*96,n*96,(n*48+255)//256,256)
    harness='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();let input:Vec<f32>=b.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict(&input){std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}'
    rust=a.output/'gates.rs';rust.write_text(decl+'fn predict(input:&[f32])->Vec<f32>{unsafe{'+body+'}}'+harness);binary=a.output/'gates'
    _,compilation=timed(['rustc','--edition=2021','-O',str(rust),'-o',str(binary)],stderr_path=a.output/'compile.log')
    raw,run=timed([str(binary.resolve())],data=x.tobytes(),stderr_path=a.output/'run.log');actual=np.frombuffer(raw,dtype=np.uint32).reshape(expected.shape);bad=np.argwhere(actual!=expected)
    report={'scope':m['scope'],'wholeModelAdmitted':False,'comparisons':int(actual.size),'divergences':int(len(bad)),'firstDivergences':[{'position':v.tolist(),'actual':int(actual[tuple(v)]),'expected':int(expected[tuple(v)])} for v in bad[:20]],'referenceSha256':digest(a.reference),'metalSha256':digest(metal),'rustSha256':digest(rust),'binarySha256':digest(binary),'compilation':compilation,'run':run,'math':math}
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected);(a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));return int(len(bad)!=0)

if __name__=='__main__':raise SystemExit(main())
