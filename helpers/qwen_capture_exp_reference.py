"""Capture native Metal F32 exp over BF16, deterministic F32 words and edges."""
import argparse
import hashlib
import json
import importlib.metadata
from pathlib import Path
import numpy as np
import mlx.core as mx


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--primitive',choices=('exp','sigmoid'),default='exp')
    parser.add_argument('--random-words',type=int,default=2000000)
    args=parser.parse_args()
    if args.random_words<0:raise ValueError('Invalid random sample count')
    args.output.mkdir(parents=True,exist_ok=True)
    bf16=np.arange(65536,dtype=np.uint32)<<16
    random=np.random.default_rng(38).integers(0,2**32,size=args.random_words,dtype=np.uint32)
    words=np.concatenate([bf16,random,np.array([0,0x80000000,1,0x80000001,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0xffc00000,0x7f800001],dtype=np.uint32)])
    mx.set_default_device(mx.gpu)
    x=mx.array(words).view(mx.float32);expected=(mx.exp(x) if args.primitive=='exp' else mx.sigmoid(x)).view(mx.uint32);mx.eval(expected)
    np.savez(args.output/'reference.npz',inputs=words.view(np.float32),expected=np.array(expected))
    report={'scope':f'F32 {args.primitive} primitive corpus, not whole model or exhaustive F32','wholeModelAdmitted':False,
        'patterns':len(words),'allBf16Words':65536,'randomF32Words':args.random_words,'seed':38,
        'backend':f'MLX{importlib.metadata.version("mlx")} Apple Metal mx.{args.primitive} F32','referenceSha256':hashlib.sha256((args.output/'reference.npz').read_bytes()).hexdigest()}
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
