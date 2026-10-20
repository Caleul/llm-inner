"""Native MLX reference for BF16 conversion, residuals and F32 gated products."""
import argparse,json,hashlib,importlib.metadata
from pathlib import Path
import numpy as np
import mlx.core as mx


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    patterns=np.arange(65536,dtype=np.uint16);width=len(patterns)
    mates=[0x0000,0x8000,0x3f80,0xbf80,0x0001,0x8001,0x0080,0x8080,0x3f00,0xbf00,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0xffc0,0x7f81]
    def expanded(words):return (words.astype(np.uint32)<<16).view(np.float32)
    def output(value):mx.eval(value);return np.array(value.view(mx.uint16)).astype(np.uint32).reshape(-1)<<16
    for operation in ('embedding','residual','gated_product'):
        inputs=[];expected=[]
        if operation=='embedding':
            for low in (0,0x7fff,0x8000,0x8001,0xffff):
                words=(patterns.astype(np.uint32)<<16)|low
                native=mx.array(words).view(mx.float32).astype(mx.bfloat16)
                inputs.append(words.view(np.float32));expected.append(output(native))
        else:
            left=mx.array(patterns).view(mx.bfloat16)
            for mate in mates:
                right_bits=np.full(width,mate,dtype=np.uint16);right=mx.array(right_bits).view(mx.bfloat16)
                if operation=='residual':
                    native=left+right;packed=np.concatenate([expanded(patterns),expanded(right_bits)])
                else:
                    z=left.astype(mx.float32);sigmoid=mx.sigmoid(z);mx.eval(sigmoid)
                    native=((z*sigmoid)*right.astype(mx.float32)).astype(mx.bfloat16)
                    packed=np.concatenate([expanded(patterns),np.array(sigmoid),expanded(right_bits)])
                inputs.append(packed);expected.append(output(native))
        folder=a.output/operation;folder.mkdir(exist_ok=True);target=folder/'reference.npz';np.savez(target,inputF32=np.array(inputs,dtype=np.float32),expectedF32Words=np.array(expected,dtype=np.uint32))
        report={'scope':'Native elementwise component only; all65536 BF16 high words with stated low words or fixed companion operands','operation':operation,'width':width,'cases':len(inputs),'comparisons':len(inputs)*width,'lowWords':[0,0x7fff,0x8000,0x8001,0xffff] if operation=='embedding' else None,'companionBF16Words':mates if operation!='embedding' else None,'mlxVersion':importlib.metadata.version('mlx'),'referenceSha256':hashlib.sha256(target.read_bytes()).hexdigest(),'wholeModelAdmitted':False}
        (folder/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
