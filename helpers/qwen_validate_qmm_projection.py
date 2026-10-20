"""Compare fixed QMM math and split reduction with the actual MLX projection."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_metal_unrolled_qmm import body,partitions,reduction_body


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','output'):p.add_argument(name,type=Path)
    p.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.in_proj_a')
    p.add_argument('--vectors',type=int,nargs='+',default=[13,32,33])
    p.add_argument('--input-storage',choices=['bf16','f32'],default='bf16')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.corpus) as data:x=data['inputF32']
    if x.dtype!=np.float32 or x.ndim!=2:raise ValueError('F32 input corpus required')
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        arrays=[];hashes={}
        for suffix,dtype in [('weight','<u4'),('scales','<u2'),('biases','<u2')]:
            data,start,info=reader.tensors[a.tensor+'.'+suffix]
            raw=data[start:start+info['data_offsets'][1]-info['data_offsets'][0]]
            arrays.append(mx.array(np.frombuffer(raw,dtype=dtype).reshape(info['shape'])))
            hashes[suffix]=hashlib.sha256(raw).hexdigest()
        w,s,b=arrays;rows=w.shape[0];width=w.shape[1]*8
        if x.shape[1]!=width:raise ValueError('All projection input coordinates required')
        results=[]
        for n in a.vectors:
            splits=partitions(width,rows,n);text=body(width,rows,n,input_storage=a.input_storage)
            (a.output/f'partial-{n}.metal').write_text(text)
            kernel=mx.fast.metal_kernel(name=f'qwen_fixed_qmm_partial_{n}',input_names=['input','weights','scales','biases'],output_names=['output'],source=text,compile_options={'math_mode':'safe'})
            if splits>1:
                reduction=reduction_body(splits,n*rows)
                (a.output/f'reduction-{n}.metal').write_text(reduction)
                reduce_kernel=mx.fast.metal_kernel(name=f'qwen_fixed_qmm_reduce_{n}',input_names=['input'],output_names=['output'],source=reduction,compile_options={'math_mode':'safe'})
            count=0;divergences=0;examples=[];inputs=[];expected=[];actual=[]
            for start in range(0,len(x),n):
                indices=np.arange(start,start+n)%len(x);xx=mx.array(x[indices]).astype(mx.bfloat16)
                storage=xx.view(mx.uint16) if a.input_storage=='bf16' else xx.astype(mx.float32)
                partial=kernel(inputs=[storage,w,s,b],grid=(((rows+31)//32)*128,(n+31)//32,splits),threadgroup=(128,1,1),output_shapes=[(splits,n,rows)],output_dtypes=[mx.float32])[0]
                if splits==1:yy=partial[0]
                else:yy=reduce_kernel(inputs=[partial],grid=(n*rows*32,1,1),threadgroup=(32,1,1),output_shapes=[(n,rows)],output_dtypes=[mx.float32])[0]
                ref=mx.quantized_matmul(xx,w,s.view(mx.bfloat16),b.view(mx.bfloat16),transpose=True,group_size=64,bits=4);mx.eval(yy,ref)
                aa=np.array(yy).view(np.uint32);bb=np.array(ref.view(mx.uint16)).astype(np.uint32)<<16
                bad=aa!=bb;count+=bad.size;divergences+=int(bad.sum())
                if bad.any() and len(examples)<10:
                    for pos in np.argwhere(bad)[:10-len(examples)]:examples.append({'inputCase':int(indices[pos[0]]),'row':int(pos[1]),'actual32':int(aa[tuple(pos)]),'expected32':int(bb[tuple(pos)])})
                inputs.append(np.array(xx.astype(mx.float32)));expected.append(bb);actual.append(aa)
            row={'vectors':n,'partitions':splits,'comparisons':int(count),'divergences':divergences,'firstDivergences':examples,'partialSourceSha256':hashlib.sha256(text.encode()).hexdigest()}
            results.append(row);print(json.dumps(row),flush=True)
            np.savez(a.output/f'capture-{n}.npz',inputF32=np.concatenate(inputs),expectedF32Words=np.concatenate(expected),actualF32Words=np.concatenate(actual))
    report={'scope':'Fixed QMM plus fixed partition reduction component; no whole-model or full-context admission','wholeModelAdmitted':False,'runtimeJitDiagnosticOnly':True,'inputStorage':a.input_storage,'tensor':a.tensor,'width':width,'rows':rows,'mlxVersion':importlib.metadata.version('mlx'),'corpusSha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),'coefficientsSha256':hashes,'results':results}
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(r['divergences'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
