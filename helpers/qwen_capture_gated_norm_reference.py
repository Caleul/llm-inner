"""Real first-layer RMS/gate coefficients, BF16 heads and precise F32 SiLU."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.models.qwen3_next import Qwen3NextRMSNormGated
from qwen_q4_checkpoint import QwenQ4Checkpoint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    tensor='language_model.model.layers.0.linear_attn.norm.weight'
    with QwenQ4Checkpoint(args.checkpoint) as reader:
        data,start,info=reader.tensors[tensor]
        if info['dtype']!='BF16' or info['shape']!=[128]:raise ValueError('Actual checkpoint norm geometry required')
        raw=bytes(data[start:start+256]);weight=mx.array(np.frombuffer(raw,dtype='<u2').copy()).view(mx.bfloat16)
    rng=np.random.default_rng(38)
    h=mx.array(rng.normal(0,1,(43,48,128)),dtype=mx.bfloat16)
    z=mx.array(rng.normal(0,4,(43,48,128)),dtype=mx.bfloat16)
    h_words=np.array(h.view(mx.uint16));z_words=np.array(z.view(mx.uint16))
    extremes=(0,0x8000,1,0x8001,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0xffc0,0x7f81,0xff81)
    for word in extremes:
        for constant in (False,True):
            a=h_words[:1].copy();b=z_words[:1].copy()
            if constant:a.fill(word);b.fill(word)
            else:a[0,3,7]=word;b[0,5,11]=word
            h_words=np.concatenate((h_words,a));z_words=np.concatenate((z_words,b))
    h=mx.array(h_words).view(mx.bfloat16);z=mx.array(z_words).view(mx.bfloat16)
    norm=mx.fast.rms_norm(h,weight,1e-6)
    layer=Qwen3NextRMSNormGated(128);layer.weight=weight
    gated=layer(h,z);mx.eval(norm,gated)
    h_input=(h_words.reshape(-1,6144).astype(np.uint32)<<16).view(np.float32)
    z_input=(z_words.reshape(-1,6144).astype(np.uint32)<<16).view(np.float32)
    np.savez(args.output/'norm-reference.npz',inputs=h_input,expected=np.array(norm.view(mx.uint16)).reshape(-1,6144))
    np.savez(args.output/'reference.npz',inputs=np.concatenate((h_input,z_input),axis=1),expected=np.array(gated.view(mx.uint16)).reshape(-1,6144))
    report={'scope':'All48 first-layer gated RMS heads, component input corpus; not whole model',
        'wholeModelAdmitted':False,'heads':48,'width':128,'cases':len(h_words),'epsilon':1e-6,
        'weightsSha256':hashlib.sha256(raw).hexdigest(),'backend':'MLX Apple Metal fast.rms_norm and precise_swiglu BF16/F32',
        'rounding':'RMS output BF16; gate SiLU F32; product BF16','referenceSha256':hashlib.sha256((args.output/'reference.npz').read_bytes()).hexdigest()}
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
