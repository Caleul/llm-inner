"""Build and replay an embedded AOT wide projection numerical component."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_embedded_projection import emit
from qwen_metal_unrolled_qmv_wide import source
from qwen_self_contained_run import timed, digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','archive_compiler','reference','output'):p.add_argument(name,type=Path)
    p.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.in_proj_a')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.reference) as r:x=r['inputF32'];expected=r['expectedF32Words'];n=int(r['vectors'])
    if x.dtype!=np.float32 or expected.dtype!=np.uint32 or x.ndim!=2 or len(x)%n:
        raise ValueError('Complete fixed vector tiles and full32-bit golden words required')
    if np.any(x.view(np.uint32)&0xffff):raise ValueError('Component input domain requires exact BF16 representations')
    width=x.shape[1];rows=expected.shape[1]
    if expected.shape!=(len(x),rows):raise ValueError('All reference output rows required')
    metal=a.output/'wide.metal';archive=a.output/'wide.archive'
    metal.write_text(source(width,rows,n,input_storage='f32'))
    with (a.output/'archive-compilation.json').open('w') as f:
        subprocess.run([str(a.archive_compiler.resolve()),str(metal.resolve()),str(archive.resolve()),'qwen_fixed_qmv_wide','fixed-wide-projection-component'],check=True,stdout=f)
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        declarations,gpu,metadata=emit(reader,a.tensor+'.weight',archive,a.output,width,rows,cache_constants=True)
    gpu=gpu.replace('qwen_fixed_qmv','qwen_fixed_qmv_wide')
    old=f'Size{{width:{rows}*32,height:1,depth:1}},Size{{width:32,height:1,depth:1}}'
    tiles=(n+4)//5;nv=(n+tiles-1)//tiles
    new=f'Size{{width:{(n+nv-1)//nv}*64,height:{(rows+7)//8},depth:1}},Size{{width:64,height:1,depth:1}}'
    if old not in gpu:raise ValueError('Fixed dispatch ownership pattern changed')
    gpu=gpu.replace(old,new).replace(f'{rows}*4,0)',f'{n*rows}*4,0)').replace(f'as *const f32,{rows})',f'as *const f32,{n*rows})')
    root=f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{n*width});unsafe{{'+gpu+'}}\n'
    harness=f'use std::io::{{Read,Write}};fn main(){{let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert_eq!(bytes.len()%({n*width}*4),0);for tile in bytes.chunks_exact({n*width}*4){{let input:Vec<f32>=tile.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap())).collect();let values=predict_vectors(&input);for value in values{{std::io::stdout().write_all(&value.to_le_bytes()).unwrap();}}}}}}'
    rust=a.output/'wide.rs';rust.write_text(declarations+root+harness)
    _,compilation=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'wide')],stderr_path=a.output/'compile.log')
    output,run=timed([str((a.output/'wide').resolve())],data=x.astype('<f4').tobytes(),stderr_path=a.output/'run.log')
    actual=np.frombuffer(output,dtype='<u4').reshape(expected.shape);bad=actual!=expected
    report={'scope':'Embedded AOT fixed wide projection only, not original-embedding whole-model closure','wholeModelAdmitted':False,'inputDomain':'BF16 values stored as F32','vectors':n,'width':width,'rows':rows,'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'compile':compilation,'run':run,'shaderSha256':digest(metal),'binarySha256':digest(a.output/'wide'),'binaryBytes':(a.output/'wide').stat().st_size,'referenceSha256':digest(a.reference),'projection':metadata,'runtimeShaderCompilation':False,'checkpointReadAtRuntime':False}
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()
