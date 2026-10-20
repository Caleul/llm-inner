"""Replay fixed rotary math against actual MLX RoPE, including BF16 edges."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from qwen_metal_rope import body


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--positions',type=int,nargs='+',default=[1,2,4,13])
    p.add_argument('--offsets',type=int,nargs='+',default=[0,1,262131])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for n in a.positions:
        for heads in (4,24):
            count=n*heads*256
            cases=(65536+count-1)//count
            words=(np.arange(cases*count,dtype=np.uint32)%65536).astype(np.uint16).reshape(cases,n,heads,256)
            x=(words.astype(np.uint32)<<16).view(np.float32)
            for offset in a.offsets:
                text=body(n,heads,offset=offset)
                name=f'qwen_rope_{n}_{heads}_{offset}'
                kernel=mx.fast.metal_kernel(name=name,input_names=['input'],output_names=['output'],source=text,compile_options={'math_mode':'safe'})
                comparisons=0;divergences=0;examples=[]
                actual=[];expected=[]
                for case in x:
                    flat=mx.array(case.reshape(-1))
                    y=kernel(inputs=[flat],grid=(count,1,1),threadgroup=(256,1,1),output_shapes=[(count,)],output_dtypes=[mx.float32])[0]
                    raw_words=(case.reshape(-1).view(np.uint32)>>16).astype(np.uint16)
                    xx=mx.array(raw_words).view(mx.bfloat16).reshape(1,n,heads,256).transpose(0,2,1,3)
                    ref=mx.fast.rope(xx,64,traditional=False,base=1e7,scale=1.,offset=offset)
                    ref=ref.transpose(0,2,1,3).reshape(-1);mx.eval(y,ref)
                    aa=np.array(y).view(np.uint32);bb=np.array(ref.view(mx.uint16)).astype(np.uint32)<<16
                    bad=aa!=bb;comparisons+=bad.size;divergences+=int(bad.sum())
                    if bad.any() and len(examples)<8:
                        for i in np.flatnonzero(bad)[:8-len(examples)]:examples.append({'index':int(i),'actual32':int(aa[i]),'expected32':int(bb[i])})
                    actual.append(aa);expected.append(bb)
                row={'positions':n,'heads':heads,'offset':offset,'all65536Bf16InputWordsCovered':True,'comparisons':int(comparisons),'divergences':divergences,'firstDivergences':examples,'sourceSha256':hashlib.sha256(text.encode()).hexdigest()}
                results.append(row);print(json.dumps(row),flush=True)
                np.savez(a.output/(name+'.npz'),inputF32=x.reshape(cases,count),actualF32Words=np.array(actual),expectedF32Words=np.array(expected))
    report={'scope':'Fixed rotary mathematical component and supplied pair patterns only; no full-model/context admission','wholeModelAdmitted':False,'runtimeJitDiagnosticOnly':True,'mlxVersion':importlib.metadata.version('mlx'),'results':results}
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(r['divergences'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
