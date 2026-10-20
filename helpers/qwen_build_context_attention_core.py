"""Compose embedded causal attention math; reference inputs are normalized Q/K/V."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from qwen_embedded_math import emit
from qwen_self_contained_run import timed,digest
from qwen_metal_attention_scores import source as scores_source,mma_source
from qwen_metal_causal_softmax import source as softmax_source
from qwen_metal_attention_values import source as values_source


def main():
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('archive_compiler',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    ref=a.reference.resolve();z=np.load(ref);meta=json.loads(ref.with_suffix('.json').read_text());n=meta['positions'];root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if type(n) is not int or not 1<=n<=32:raise ValueError('Fixed integration candidate1..32 required; numerical admission separate')
    if meta['referenceSha256']!=digest(ref) or (n>=6 and meta['fallbackDivergences']!=0):raise ValueError('Pinned native attention reference required')
    if z['inputF32'].dtype!=np.float32 or z['inputF32'].shape!=(meta['cases'],n*8192) or z['expected'].dtype!=np.uint16 or z['expected'].shape!=(meta['cases'],n*6144):raise ValueError('Complete native attention inputs and outputs required')
    if n<=5:
        from qwen_metal_fixed_sdpa_vector import source as vector_source
        specs=[('vector',vector_source,'qwen_fixed_sdpa_vector',n*8192,n*6144,24*n,1024)]
    else:
        score_generator=mma_source if n>=16 else scores_source
        score_groups=24 if n>=16 else 24*((n+4)//5)*((n+3)//4)
        specs=[('scores',score_generator,'qwen_fixed_attention_scores',n*8192,24*n*n,score_groups,128),('softmax',softmax_source,'qwen_fixed_causal_softmax',24*n*n,24*n*n,24*n,32),('values',values_source,'qwen_fixed_attention_values',24*n*n+n*8192,n*6144,24*8,128)]
    decl=None;bodies=[];reports=[]
    for label,source,kernel,ic,oc,gc,threads in specs:
        metal=root/(label+'.metal');arc=root/(label+'.archive');metal.write_text(source(n));subprocess.run([str(a.archive_compiler.resolve()),str(metal),str(arc),kernel,label],check=True,capture_output=True)
        d,b,m=emit(arc,kernel,ic,oc,gc,threads)
        if decl is None:decl=d
        elif d!=decl:raise ValueError('Framework declarations differ')
        if label=='values':b=b.replace('width:192*128,height:1,depth:1','width:8*128,height:24,depth:1')
        bodies.append(b);reports.append(m)
    if n<=5:
        code=decl+'pub fn predict(input:&[f32])->Vec<f32>{unsafe{'+bodies[0]+'}}'
    else:
        code=decl+'pub fn predict(input:&[f32])->Vec<f32>{unsafe{\nlet original=input;\nlet scores={'+bodies[0]+'};\nlet probabilities={let input=&scores[..];'+bodies[1]+'};drop(scores);\nlet mut packed=Vec::with_capacity('+str(24*n*n+n*8192)+');packed.extend_from_slice(&probabilities);packed.extend_from_slice(original);drop(probabilities);\nlet output={let input=&packed[..];'+bodies[2]+'};output\n}}'
    code+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();for tile in b.chunks_exact('+str(n*8192)+'*4){let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();for v in predict(&input){std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}'
    src=root/'attention.rs';src.write_text(code);binary=root/'attention'
    _,compile_metrics=timed(['rustc','--edition=2021','-O',str(src),'-o',str(binary)],stderr_path=root/'compile.log')
    raw,run=timed([str(binary)],data=z['inputF32'].astype(np.float32).tobytes(),stderr_path=root/'run.log');expected=z['expected'].astype(np.uint32)<<16;actual=np.frombuffer(raw,dtype=np.uint32).reshape(expected.shape);bad=np.argwhere(actual!=expected)
    np.savez(root/'actual.npz',actualF32Words=actual,expectedF32Words=expected)
    result={'scope':'Composed causal attention core; normalized Q/K/V input, not original embedding closure','wholeModelAdmitted':False,'positions':n,'cases':int(len(actual)),'comparisons':int(actual.size),'divergences':int(len(bad)),'firstDivergences':bad[:12].tolist(),'persistentActivationCache':False,'runtimeShaderCompilation':False,'binarySha256':digest(binary),'binaryBytes':binary.stat().st_size,'sourceSha256':digest(src),'referenceSha256':digest(ref),'compile':compile_metrics,'run':run,'components':reports}
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return int(len(bad)!=0)

if __name__=='__main__':raise SystemExit(main())
