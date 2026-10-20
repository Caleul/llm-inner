"""Capture all BF16 words against native MLX Softplus, including nonfinite."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if not mx.metal.is_available():raise ValueError('Apple Metal reference required')
    words=np.arange(65536,dtype=np.uint16);inputs=(words.astype(np.uint32)<<16).view(np.float32)
    expected=nn.softplus(mx.array(words).view(mx.bfloat16)).view(mx.uint16);mx.eval(expected)
    np.savez(args.output/'reference.npz',inputs=inputs[:,None],expected=np.array(expected)[:,None])
    report={'scope':'Softplus BF16 primitive; not complete model','wholeModelAdmitted':False,'patterns':65536,
        'inputDomain':'Every BF16 word, including signed zeros, subnormal, infinity and NaN',
        'backend':'Native MLX Apple Metal nn.softplus BF16','mlxVersion':importlib.metadata.version('mlx'),
        'referenceSha256':hashlib.sha256((args.output/'reference.npz').read_bytes()).hexdigest()}
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
