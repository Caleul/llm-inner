"""Native BF16 SwiGLU over every BF16 gate word and varied up words."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.models.activations import swiglu


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--attention-gate',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    mx.set_default_device(mx.gpu);gates=np.tile(np.arange(65536,dtype=np.uint16),5)
    ups=np.concatenate([np.full(65536,word,dtype=np.uint16) for word in (0x3f80,0,0x8000)]+[np.random.default_rng(seed).integers(0,65536,65536,dtype=np.uint16) for seed in (38,39)])
    gate=mx.array(gates).view(mx.bfloat16);up=mx.array(ups).view(mx.bfloat16);expected=(mx.sigmoid(gate)*up if a.attention_gate else swiglu(gate,up)).view(mx.uint16);mx.eval(expected)
    x=np.concatenate([(gates.astype(np.uint32)<<16).view(np.float32),(ups.astype(np.uint32)<<16).view(np.float32)])
    np.savez(a.output/'reference.npz',inputs=x,expected=np.array(expected))
    report={'scope':'Native BF16 sigmoid/product primitive only, not whole model' if a.attention_gate else 'Native compiled BF16 SwiGLU primitive only, not whole model','wholeModelAdmitted':False,'gateWords':65536,'upVariants':5,'comparisons':len(gates),'backend':'MLX Metal sigmoid/product BF16' if a.attention_gate else 'MLX Metal compiled swiglu BF16','referenceSha256':hashlib.sha256((a.output/'reference.npz').read_bytes()).hexdigest()}
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
