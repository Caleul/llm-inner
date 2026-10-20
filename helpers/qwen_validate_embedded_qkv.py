"""Word-compare the complete compiled first QKV projection with pinned native data."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('reference',type=Path);p.add_argument('output',type=Path);p.add_argument('--repeats',type=int,default=1);a=p.parse_args()
 if a.repeats<1:raise ValueError('Positive repeat count required')
 a.output.mkdir(parents=True,exist_ok=True)
 with np.load(a.reference) as ref:x=ref['inputF32'].astype('<f4');expected=ref['expected'].astype(np.uint16)
 if x.ndim!=2 or x.shape[1]!=5120 or expected.shape!=(len(x),10240):raise ValueError('Full5120→10240 native corpus required')
 x=np.tile(x,(a.repeats,1));expected=np.tile(expected,(a.repeats,1))
 raw,metrics=timed([str(a.binary.resolve())],data=x.tobytes(),stderr_path=a.output/'run.log',timeout=900)
 actual=np.frombuffer(raw,dtype='<f4').reshape(expected.shape);words=(actual.view(np.uint32)>>16).astype(np.uint16);bad=words!=expected
 report={'scope':'First complete QKV projection only, one-position QMV, original embeddings','wholeModelAdmitted':False,'comparisons':bad.size,'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'sameProcessForwards':len(x),'metrics':metrics,'binaryBytes':a.binary.stat().st_size,'binarySha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),'referenceSha256':hashlib.sha256(a.reference.read_bytes()).hexdigest()}
 (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
 if bad.any():raise SystemExit(1)
if __name__=='__main__':main()
