"""Compare fused/separate native recurrence candidates including F32 state."""
import argparse,hashlib
from pathlib import Path
import json,numpy as np
from qwen_compile_store import CompileStore
from qwen_delta_recurrence import recurrence
from qwen_arm_store_output import write_arm_store_output
from qwen_self_contained_run import timed

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    p=args.output;r=np.load(p/'reference-with-state.npz');inputs=tuple('X'+str(i+1) for i in range(1064));positions=[]
    for t in range(4):
     x=inputs[t*266:(t+1)*266];positions.append((x[:128],x[128:256],x[256:264],x[264:265],x[265:]))
    if r['inputs'].dtype!=np.float32 or r['inputs'].ndim!=2 or r['inputs'].shape[1]!=1064 or r['expected'].dtype!=np.uint32 or r['expected'].shape!=(len(r['inputs']),1056):raise ValueError('Complete four-position inputs and F32 outputs/state required')
    reports=[]
    for contracted in (True,False):
     out=p/('fma' if contracted else 'separate');out.mkdir(parents=True,exist_ok=True);rust=out/'state.rs'
     with CompileStore(out/'compiler.sqlite',inputs,{'scope':'component','dtype':'F32','positions':4}) as s:
      ys=recurrence(s,positions,key_heads=1,value_heads=1,value_width=8,contracted=contracted,include_final_state=True)
      outputs=tuple(y for row in ys for y in row)
     emission=write_arm_store_output(rust,out/'compiler.sqlite',outputs)
     source=rust.read_text();source+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();for row in b.chunks_exact(1064*4){let input:Vec<f64>=row.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap()) as f64).collect();let ys=predict_all_logits(&input);let mut out=Vec::new();for y in ys{out.extend_from_slice(&y.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}';rust.write_text(source)
     _,compile=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(out/'state')],stderr_path=out/'state-compile.log',timeout=180)
     data,execute=timed([str((out/'state').resolve())],data=r['inputs'].tobytes(),stderr_path=out/'state-execute.log',timeout=180)
     actual=np.frombuffer(data,dtype='<f8').reshape(r['expected'].shape);expected=r['expected'].view('<f4').astype('<f8');bad=actual.view('<u8')!=expected.view('<u8')
     report={'scope':'Four-position recurrence, BF16 y and full F32 final state; component inputs, not original embeddings or whole model','wholeModelAdmitted':False,'binarySha256':hashlib.sha256((out/'state').read_bytes()).hexdigest(),'referenceSha256':hashlib.sha256((p/'reference-with-state.npz').read_bytes()).hexdigest(),'contracted':contracted,'comparisons':actual.size,'outputMismatches':int(bad[:,:32].sum()),'stateMismatches':int(bad[:,32:].sum()),'emission':emission,'compile':compile,'execute':execute,'firstMismatches':np.argwhere(bad)[:10].tolist()}
     reports.append(report)
     (out/'state-result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('emission','compile','execute')}))

    selection={'scope':'Supplied recurrence component corpus only','wholeModelAdmitted':False,'admissibleCandidates':[x['contracted'] for x in reports if x['outputMismatches']==0 and x['stateMismatches']==0]}
    (p/'arithmetic-selection.json').write_text(json.dumps(selection,indent=2)+'\n')

if __name__=='__main__':main()
