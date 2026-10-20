"""Certify AOT mathematical gates against every native BF16 input pattern."""
import argparse,json
from pathlib import Path
import numpy as np
from qwen_metal_bf16_gates import source
from qwen_embedded_math import emit
from qwen_self_contained_run import timed,digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','archive_compiler','output'):p.add_argument(name,type=Path)
    a=p.parse_args();m=json.loads(a.reference.with_suffix('.json').read_text())
    if digest(a.reference)!=m['referenceSha256']:raise ValueError('Reference changed')
    with np.load(a.reference) as z:
        x=z['inputF32'].copy();expected={op:z[op].astype(np.uint32)<<16 for op in ('softplus','sigmoid')}
    if x.dtype!=np.float32 or x.shape!=(65536,) or not np.array_equal(x.view(np.uint32),np.arange(65536,dtype=np.uint32)<<16):raise ValueError('Complete BF16 lattice required')
    reports=[]
    for op in expected:
        out=a.output/op;out.mkdir(parents=True,exist_ok=True)
        metal=out/'math.metal';archive=out/'math.archive';metal.write_text(source(65536,op))
        _,archive_metrics=timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(archive.resolve()),'qwen_fixed_bf16_scalar',op],stderr_path=out/'archive.log')
        decl,body,math=emit(archive,'qwen_fixed_bf16_scalar',65536,65536,256,256)
        harness='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len(),65536*4);let input:Vec<f32>=b.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict(&input){std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}'
        rust=out/'gate.rs';rust.write_text(decl+'fn predict(input:&[f32])->Vec<f32>{unsafe{'+body+'}}'+harness);binary=out/'gate'
        _,compilation=timed(['rustc','--edition=2021','-O',str(rust),'-o',str(binary)],stderr_path=out/'compile.log')
        raw,run=timed([str(binary.resolve())],data=x.tobytes(),stderr_path=out/'run.log')
        actual=np.frombuffer(raw,dtype=np.uint32);bad=np.flatnonzero(actual!=expected[op])
        report={'operation':op,'scope':m['scope'],'wholeModelAdmitted':False,'comparisons':65536,'divergences':int(bad.size),'firstDivergences':[{'inputBits':int(i),'actual':int(actual[i]),'expected':int(expected[op][i])} for i in bad[:20]],'referenceSha256':digest(a.reference),'metalSha256':digest(metal),'rustSha256':digest(rust),'binarySha256':digest(binary),'archiveCompilation':archive_metrics,'compilation':compilation,'run':run,'math':math}
        np.savez(out/'actual.npz',actualF32Words=actual,expectedF32Words=expected[op]);(out/'result.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report);print(json.dumps(report),flush=True)
    return int(any(r['divergences'] for r in reports))

if __name__=='__main__':raise SystemExit(main())
