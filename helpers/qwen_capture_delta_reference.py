"""Actual selected native Metal recurrence, including full F32 final state."""
import argparse,hashlib,importlib.metadata,os
import numpy as np,mlx.core as mx,json
from pathlib import Path
from mlx_lm.models.gated_delta import gated_delta_kernel
from mlx_lm.models import gated_delta

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--cases',type=int,default=8);parser.add_argument('--edge-cases',action='store_true');parser.add_argument('--key-heads',type=int,default=1);parser.add_argument('--value-heads',type=int,default=1);parser.add_argument('--value-width',type=int,default=8);parser.add_argument('--positions',type=int,default=4);args=parser.parse_args()
    if any(x<1 for x in (args.cases,args.key_heads,args.value_heads,args.value_width,args.positions)) or args.value_heads%args.key_heads or args.value_width%8 or args.positions>262144:raise ValueError('Positive case count required')
    mx.set_default_device(mx.gpu)
    p=args.output;p.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(38);rows=[];expected=[];expected_with_state=[]
    for case in range(args.cases):
        q=mx.array(rng.normal(0,.1,(1,args.positions,args.key_heads,128)),dtype=mx.bfloat16)
        k=mx.array(rng.normal(0,.1,(1,args.positions,args.key_heads,128)),dtype=mx.bfloat16)
        v=mx.array(rng.normal(0,1,(1,args.positions,args.value_heads,args.value_width)),dtype=mx.bfloat16)
        g=mx.array(rng.uniform(.1,1,(1,args.positions,args.value_heads)),dtype=mx.float32)
        beta=mx.array(rng.uniform(0,1,(1,args.positions,args.value_heads)),dtype=mx.bfloat16)
        if args.edge_cases and case<8:
            edges=(0.,-0.,float('inf'),float('-inf'),float('nan'),float(np.finfo(np.float32).max),float(np.finfo(np.float32).tiny),-1.)
            q=q.at[0,min(1,args.positions-1),0,0].add(mx.array(edges[case],dtype=mx.bfloat16))
            g=g.at[0,min(2,args.positions-1),0].add(mx.array(edges[case],dtype=mx.float32))
        state=mx.zeros((1,args.value_heads,args.value_width,128),dtype=mx.float32)
        y,s=gated_delta_kernel(q,k,v,g,beta,state);mx.eval(y,s)
        rows.append(np.concatenate([np.concatenate([np.array(a.astype(mx.float32)).reshape(args.positions,-1)[t] for a in (q,k,v,g,beta)]) for t in range(args.positions)]))
        expected.append(np.array(y.view(mx.uint16)).reshape(-1))
        expected_with_state.append(np.concatenate([np.array(y.astype(mx.float32)).reshape(-1),np.array(s).reshape(-1)]).view(np.uint32))
    np.savez(p/'reference.npz',inputs=np.array(rows,dtype=np.float32),expected=np.array(expected,dtype=np.uint16))
    np.savez(p/'reference-with-state.npz',inputs=np.array(rows,dtype=np.float32),expected=np.array(expected_with_state,dtype=np.uint32))
    report={'scope':'Packed Dk128 full selected geometry recurrence component, not whole model','cases':args.cases,'edgeCases':args.edge_cases,'positions':args.positions,'keyHeads':args.key_heads,'valueHeads':args.value_heads,'valueWidth':args.value_width,'backend':'MLX packed Metal delta Dk128','mlxVersion':importlib.metadata.version('mlx'),'comparisons':args.cases*args.positions*args.value_heads*args.value_width,'withStateComparisons':args.cases*args.value_heads*args.value_width*(args.positions+128),'referenceSha256':hashlib.sha256((p/'reference-with-state.npz').read_bytes()).hexdigest(),'sourceSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report['gatedDeltaPackedEnvironment']=os.environ.get('MLX_GDN_PACKED','1')
    report['gatedDeltaPackedEffective']=getattr(gated_delta,'_ENABLE_GDN_PACKED',None)
    report['nativeModuleSha256']=hashlib.sha256(Path(gated_delta.__file__).read_bytes()).hexdigest()
    report['backend']='MLX selected native Metal gated delta; packed='+str(report['gatedDeltaPackedEffective'])
    report['scope']='Dk128 full selected geometry recurrence component, not whole model'
    (p/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
