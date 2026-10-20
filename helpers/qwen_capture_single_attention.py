"""Native single-position SDPA over all BF16 value words and head RMS edges."""
import argparse,hashlib,json
from pathlib import Path
import mlx.core as mx
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('head_reference',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);mx.set_default_device(mx.gpu)
    with np.load(a.head_reference) as r:heads=r['expected'].astype(np.uint16)
    rng=np.random.default_rng(38);qk=mx.array(rng.normal(size=(64,7168)),dtype=mx.bfloat16);qk=np.array(qk.view(mx.uint16));qk=np.concatenate((qk,heads))
    values=np.concatenate((np.arange(65536,dtype=np.uint16).reshape(64,1024),np.array(mx.array(rng.normal(size=(len(heads),1024)),dtype=mx.bfloat16).view(mx.uint16))))
    inputs=np.concatenate((qk,values),axis=1);expected=[]
    for row in inputs:
        x=mx.array(row).view(mx.bfloat16);q=x[:6144].reshape(1,24,1,256);k=x[6144:7168].reshape(1,4,1,256);v=x[7168:].reshape(1,4,1,256)
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=.0625);mx.eval(y);expected.append(np.array(y.view(mx.uint16)).reshape(6144))
    wire=(inputs.astype(np.uint32)<<16).view(np.float32);np.savez(a.output/'reference.npz',inputF32=wire,expected=np.array(expected,dtype=np.uint16))
    report={'scope':'Native single-position SDPA component, all BF16 value words and actual RMS head edge corpus','wholeModelAdmitted':False,'cases':len(inputs),'coordinates':6144,'referenceSha256':hashlib.sha256((a.output/'reference.npz').read_bytes()).hexdigest()}
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
