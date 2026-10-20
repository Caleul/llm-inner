"""Build/replay fixed causal convolution with embedded weights and AOT math."""
import argparse
import json
from pathlib import Path
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_embedded_math import emit
from qwen_metal_convolution import source
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','archive_compiler','reference','output'):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    ref=json.loads(a.reference.with_suffix('.json').read_text());n=ref['sequenceLength'];width=ref['channels'];count=n*width
    with np.load(a.reference) as r:x=r['inputs'];expected=r['expected'].astype(np.uint32)<<16
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=count or expected.shape!=x.shape:
        raise ValueError('Complete causal projection inputs and output words required')
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        data,start,info=reader.tensors[ref['tensor']]
        if info['dtype']!='BF16' or info['shape']!=[width,4,1]:raise ValueError('Actual four-tap BF16 weights required')
        raw=bytes(data[start:start+width*8])
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=ref['coefficientSha256']:raise ValueError('Reference coefficient provenance differs')
    weights=np.frombuffer(raw,dtype='<u2').reshape(width,4).tolist()
    shader=a.output/'convolution.metal';archive=a.output/'convolution.archive';shader.write_text(source(weights,positions=n))
    _,archive_compile=timed([str(a.archive_compiler.resolve()),str(shader.resolve()),str(archive.resolve()),'qwen_fixed_conv_silu','fixed-multiposition-convolution'],stderr_path=a.output/'archive.log')
    declarations,body,metadata=emit(archive,'qwen_fixed_conv_silu',count,count,(count+255)//256,threads=256)
    root='pub fn predict_vectors(input:&[f32])->Vec<f32>{unsafe{'+body+'}}\n'
    harness=f'use std::io::{{Read,Write}};fn main(){{let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%({count}*4),0);for row in b.chunks_exact({count}*4){{let input:Vec<f32>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict_vectors(&input){{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}}}}'
    rust=a.output/'convolution.rs';rust.write_text(declarations+root+harness)
    _,compilation=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'convolution')],stderr_path=a.output/'compile.log')
    output,run=timed([str((a.output/'convolution').resolve())],data=x.astype('<f4').tobytes(),stderr_path=a.output/'run.log')
    actual=np.frombuffer(output,dtype='<u4').reshape(expected.shape);bad=actual!=expected
    causal=None
    if ref.get('causalPrefixInvariant'):
        causal=bool(np.array_equal(actual[-2,:-width],actual[-1,:-width]))
        if not causal:raise ValueError('Compiled causal prefix changed with future input')
    report={'scope':'Embedded AOT causal convolution/SiLU component only; no complete model context admission','wholeModelAdmitted':False,'positions':n,'channels':width,'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'causalPrefixInvariant':causal,'archiveCompile':archive_compile,'compile':compilation,'run':run,'compiledMath':metadata,'binarySha256':digest(a.output/'convolution'),'referenceSha256':digest(a.reference),'runtimeShaderCompilation':False,'checkpointReadAtRuntime':False}
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()
