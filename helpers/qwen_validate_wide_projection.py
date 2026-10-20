"""Validate a fixed wide-QMV component against native MLX, not whole-model parity.

JIT is used only by this reference-side diagnostic. Final inference must embed
an ahead-of-time archive and resolve its original-embedding dependencies.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import mlx.core as mx
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_metal_unrolled_qmv_wide import body, source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','output'):p.add_argument(name,type=Path)
    p.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.in_proj_a')
    p.add_argument('--vectors',type=int,nargs='+',default=[2,3,4,5,6,8,12])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.corpus) as data:x=data['inputF32']
    if x.dtype!=np.float32 or x.ndim!=2:raise ValueError('F32 input corpus required')
    reports=[];coefficient_hashes={};started=time.monotonic()
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        arrays=[]
        for suffix,dtype in [('weight','<u4'),('scales','<u2'),('biases','<u2')]:
            data,start,info=reader.tensors[a.tensor+'.'+suffix]
            raw=data[start:start+info['data_offsets'][1]-info['data_offsets'][0]]
            arrays.append(mx.array(np.frombuffer(raw,dtype=dtype).reshape(info['shape'])))
            coefficient_hashes[suffix]=hashlib.sha256(raw).hexdigest()
        weights,scales,biases=arrays;rows=weights.shape[0];width=weights.shape[1]*8
        if x.shape[1]!=width:raise ValueError('Corpus width does not match projection')
        for n in a.vectors:
            tiles=(n+4)//5;nv=(n+tiles-1)//tiles
            shader=source(width,rows,n);(a.output/f'wide-{n}.metal').write_text(shader)
            kernel=mx.fast.metal_kernel(name=f'qwen_diagnostic_wide_{n}',input_names=['input','weights','scales','biases'],output_names=['output'],source=body(width,rows,n),compile_options={'math_mode':'safe'})
            mismatches=0;comparisons=0;examples=[];seconds=[];captured_inputs=[];captured_expected=[]
            for start in range(0,len(x),n):
                # Complete every vector tile without dropping corpus tail cases.
                indices=np.arange(start,start+n)%len(x)
                inputs=mx.array(x[indices]).astype(mx.bfloat16)
                begin=time.monotonic()
                out=kernel(inputs=[inputs.view(mx.uint16),weights,scales,biases],grid=(((n+nv-1)//nv)*64,((rows+7)//8),1),threadgroup=(64,1,1),output_shapes=[(n,rows)],output_dtypes=[mx.float32])[0]
                ref=mx.quantized_matmul(inputs,weights,scales.view(mx.bfloat16),biases.view(mx.bfloat16),transpose=True,group_size=64,bits=4)
                mx.eval(out,ref);seconds.append(time.monotonic()-begin)
                actual=np.array(out).view(np.uint32);expected=np.array(ref.view(mx.uint16)).astype(np.uint32)<<16
                captured_inputs.append(np.array(inputs.astype(mx.float32)));captured_expected.append(expected)
                bad=actual!=expected;comparisons+=bad.size;mismatches+=int(bad.sum())
                if bad.any() and len(examples)<10:
                    for pos in np.argwhere(bad)[:10-len(examples)]:
                        examples.append({'inputCase':int(indices[pos[0]]),'coordinate':int(pos[1]),'actual32':int(actual[tuple(pos)]),'expected32':int(expected[tuple(pos)])})
            row={'vectors':n,'vectorsPerGroup':nv,'comparisons':int(comparisons),'divergences':mismatches,'firstDivergences':examples,'shaderSha256':hashlib.sha256(shader.encode()).hexdigest(),'diagnosticPairSeconds':seconds}
            reports.append(row);print(json.dumps({k:v for k,v in row.items() if k not in ('diagnosticPairSeconds','firstDivergences')}),flush=True)
            np.savez(a.output/f'reference-{n}.npz',inputF32=np.concatenate(captured_inputs),expectedF32Words=np.concatenate(captured_expected),vectors=np.array(n,dtype=np.int32))
    report={'scope':'Fixed Q4 projection component, not whole model or full context admission','wholeModelAdmitted':False,'runtimeJitDiagnosticOnly':True,'mlxVersion':importlib.metadata.version('mlx'),'tensor':a.tensor,'width':width,'rows':rows,'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),'corpusSha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),'coefficientsSha256':coefficient_hashes,'cases':len(x),'results':reports,'wallSeconds':time.monotonic()-started}
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(r['divergences'] for r in reports):raise SystemExit(1)


if __name__=='__main__':main()
