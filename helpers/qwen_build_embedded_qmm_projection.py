"""Build and replay fixed AOT QMM plus its native partition reduction."""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_embedded_projection import emit
from qwen_embedded_math import emit as emit_math
from qwen_metal_unrolled_qmm import source,reduction_source,partitions
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','archive_compiler','reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--vectors',type=int,required=True)
    p.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.in_proj_a')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.reference) as data:x=data['inputF32'];expected=data['expectedF32Words']
    n=a.vectors
    if x.dtype!=np.float32 or expected.dtype!=np.uint32 or x.ndim!=2 or expected.ndim!=2 or len(x)%n or len(x)!=len(expected):
        raise ValueError('Complete input/output tiles required')
    if np.any(x.view(np.uint32)&0xffff):raise ValueError('Exact BF16-in-F32 inputs required')
    width=x.shape[1];rows=expected.shape[1];split=partitions(width,rows,n)
    partial=a.output/'partial.metal';archive=a.output/'partial.archive';partial.write_text(source(width,rows,n,input_storage='f32'))
    _,partial_compile=timed([str(a.archive_compiler.resolve()),str(partial.resolve()),str(archive.resolve()),'qwen_fixed_qmm','fixed-qmm-partial'],stderr_path=a.output/'partial-compile.log')
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        declarations,gpu,metadata=emit(reader,a.tensor+'.weight',archive,a.output,width,rows,cache_constants=True)
    gpu=gpu.replace('qwen_fixed_qmv','qwen_fixed_qmm')
    old=f'Size{{width:{rows}*32,height:1,depth:1}},Size{{width:32,height:1,depth:1}}'
    new=f'Size{{width:{((rows+31)//32)*128},height:{(n+31)//32},depth:{split}}},Size{{width:128,height:1,depth:1}}'
    if gpu.count(old)!=1:raise ValueError('One fixed QMM dispatch required')
    gpu=gpu.replace(old,new).replace(f'{rows}*4,0)',f'{split*n*rows}*4,0)').replace(f'as *const f32,{rows})',f'as *const f32,{split*n*rows})')
    final='partial'
    reduction_metadata=None
    if split>1:
        shader=a.output/'reduce.metal';reduction_archive=a.output/'reduce.archive';shader.write_text(reduction_source(split,n*rows))
        timed([str(a.archive_compiler.resolve()),str(shader.resolve()),str(reduction_archive.resolve()),'qwen_fixed_qmm_reduce','fixed-qmm-reduction'],stderr_path=a.output/'reduce-compile.log')
        _,reduction,reduction_metadata=emit_math(reduction_archive,'qwen_fixed_qmm_reduce',split*n*rows,n*rows,n*rows,threads=32)
        final='unsafe{let input=&partial[..];'+reduction+'}'
    root=f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{n*width});let partial=unsafe{{'+gpu+'};'+final+'}\n'
    harness=f'use std::io::{{Read,Write}};fn main(){{let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%({n*width}*4),0);for tile in b.chunks_exact({n*width}*4){{let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict_vectors(&input){{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}}}}'
    rust=a.output/'qmm.rs';rust.write_text(declarations+root+harness)
    _,compilation=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'qmm')],stderr_path=a.output/'compile.log')
    output,run=timed([str((a.output/'qmm').resolve())],data=x.astype('<f4').tobytes(),stderr_path=a.output/'run.log')
    actual=np.frombuffer(output,dtype='<u4').reshape(expected.shape);bad=actual!=expected
    report={'scope':'Embedded fixed AOT QMM and partition reduction component only; not complete model','wholeModelAdmitted':False,'vectors':n,'width':width,'rows':rows,'partitions':split,'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'compile':compilation,'run':run,'partialCompilation':partial_compile,'projection':metadata,'reduction':reduction_metadata,'binarySha256':digest(a.output/'qmm'),'binaryBytes':(a.output/'qmm').stat().st_size,'referenceSha256':digest(a.reference),'runtimeShaderCompilation':False,'checkpointReadAtRuntime':False}
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()
