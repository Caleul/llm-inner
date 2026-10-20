"""Independent MLX causal-convolution component reference across positions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from qwen_q4_checkpoint import QwenQ4Checkpoint


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('qkv_corpus',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--sequence-length',type=int,default=1)
    parser.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.conv1d.weight')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.qkv_corpus) as corpus:x=corpus['expected']
    if x.dtype!=np.uint16 or x.ndim!=2:raise ValueError('Expected BF16 projection word corpus')
    with QwenQ4Checkpoint(args.checkpoint) as reader:
        data,start,info=reader.tensors[args.tensor]
        if info['dtype']!='BF16' or len(info['shape'])!=3 or info['shape'][2]!=1:raise ValueError('Unsupported depthwise geometry')
        channels,kernel,_=info['shape']
        if x.shape[1]!=channels:raise ValueError('Complete channel corpus required')
        weight_bytes=bytes(data[start:start+channels*kernel*2])
    if not 1<=args.sequence_length<=262144:raise ValueError('Invalid sequence length')
    words=np.stack([np.roll(x,-position,axis=0) for position in range(args.sequence_length)],axis=1)
    causal_check=None
    if args.sequence_length>1:
        probe=words[:1].copy();probe[:,-1,:]=x[1]
        words=np.concatenate([words,words[:1],probe],axis=0)
        causal_check=(len(words)-2,len(words)-1)
    weights=np.frombuffer(weight_bytes,dtype='<u2').copy().reshape(channels,kernel,1)
    conv=nn.Conv1d(channels,channels,kernel,bias=False,groups=channels)
    conv.weight=mx.array(weights).view(mx.bfloat16)
    inputs=mx.array(words).view(mx.bfloat16)
    padded=mx.concatenate([mx.zeros((len(words),kernel-1,channels),dtype=mx.bfloat16),inputs],axis=1)
    expected=nn.silu(conv(padded)).view(mx.uint16);mx.eval(expected)
    expected_words=np.array(expected)
    if causal_check and not np.array_equal(expected_words[causal_check[0],:-1],expected_words[causal_check[1],:-1]):
        raise ValueError('Native reference failed causal prefix invariance')
    np.savez(args.output/'reference.npz',inputs=(words.astype(np.uint32)<<16).view(np.float32).reshape(len(words),-1),expected=expected_words.reshape(len(words),-1))
    report={'backend':'MLX Apple Metal nn.Conv1d and nn.silu BF16','tensor':args.tensor,'cases':len(words),
        'channels':channels,'sequenceLength':args.sequence_length,'causalPrefixInvariant':causal_check is not None,'sequenceConstruction':'Chronological cyclic shifts of full native QKV cases','kernelSize':kernel,'wholeModelAdmitted':False,
        'coefficientSha256':hashlib.sha256(weight_bytes).hexdigest(),
        'qkvCorpusSha256':hashlib.sha256(args.qkv_corpus.read_bytes()).hexdigest()}
    (args.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
