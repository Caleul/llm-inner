"""Capture native MLX Q/K normalization from full convolution BF16 words."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.models.gated_delta import normalize_qk


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('convolution_corpus',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--edge-cases',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.convolution_corpus) as data:words=data['expected']
    if words.dtype!=np.uint16 or words.ndim!=2 or words.shape[1]!=10240:raise ValueError('One-position complete convolution corpus required')
    words=words[:,:4096].copy()
    if args.edge_cases:
        extremes=[0x0000,0x8000,0x0001,0x8001,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0xffc0,0x7f81,0xff81]
        probes=np.repeat(words[:1],len(extremes),axis=0)
        for index,word in enumerate(extremes):
            probes[index,5]=word;probes[index,2048+7]=word
        constant=np.stack([np.full(4096,word,dtype=np.uint16) for word in extremes])
        words=np.concatenate([words,probes,constant],axis=0)
    q=mx.array(words[:,:2048].copy()).view(mx.bfloat16).reshape(-1,1,16,128)
    k=mx.array(words[:,2048:4096].copy()).view(mx.bfloat16).reshape(-1,1,16,128)
    q,k=normalize_qk(q,k,inv_scale=128**-0.5,eps=1e-6)
    expected=mx.concatenate([q.reshape(-1,2048),k.reshape(-1,2048)],axis=1).view(mx.uint16);mx.eval(expected)
    np.savez(args.output/'reference.npz',inputs=(words[:,:4096].astype(np.uint32)<<16).view(np.float32),expected=np.array(expected))
    report={'backend':'MLX Apple Metal normalize_qk fast.rms_norm BF16','cases':len(words),'coordinates':4096,
        'edgeCases':args.edge_cases,'headWidth':128,'heads':16,'wholeModelAdmitted':False,
        'sourceSha256':hashlib.sha256(args.convolution_corpus.read_bytes()).hexdigest()}
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
