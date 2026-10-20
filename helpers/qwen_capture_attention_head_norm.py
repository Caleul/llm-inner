"""Capture actual full-attention query/key RMS operators over BF16 edge inputs."""
import argparse,hashlib,importlib.metadata,json
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','output'):p.add_argument(key,type=Path)
    p.add_argument('--layer',type=int,default=3);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    mx.set_default_device(mx.gpu);model,_=load_model(a.checkpoint,lazy=True);attention=model.model.layers[a.layer].self_attn
    if (attention.num_attention_heads,attention.num_key_value_heads,attention.head_dim)!=(24,4,256):raise ValueError('Actual complete query/key head geometry required')
    rng=np.random.default_rng(38);values=mx.array(rng.normal(size=(43,28,256)),dtype=mx.bfloat16);words=np.array(values.view(mx.uint16))
    extremes=(0,0x8000,1,0x8001,0x7f7f,0xff7f,0x7f80,0xff80,0x7fc0,0xffc0,0x7f81,0xff81)
    rows=[words]
    for word in extremes:
        for constant in (False,True):
            row=words[:1].copy()
            if constant:row.fill(word)
            else:row[0,3,7]=word;row[0,26,11]=word
            rows.append(row)
    words=np.concatenate(rows);values=mx.array(words).view(mx.bfloat16);q=attention.q_norm(values[:,:24,:]);k=attention.k_norm(values[:,24:,:]);mx.eval(q,k)
    expected=np.concatenate((np.array(q.view(mx.uint16)).reshape(len(words),6144),np.array(k.view(mx.uint16)).reshape(len(words),1024)),axis=1)
    x=(words.reshape(len(words),7168).astype(np.uint32)<<16).view(np.float32);np.savez(a.output/'reference.npz',inputF32=x,expected=expected)
    report={'scope':'Actual full-attention head RMS component, not whole model','wholeModelAdmitted':False,'layer':a.layer,'cases':len(words),'coordinates':7168,'mlxVersion':importlib.metadata.version('mlx'),'mlxLmVersion':importlib.metadata.version('mlx-lm'),'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),'referenceSha256':hashlib.sha256((a.output/'reference.npz').read_bytes()).hexdigest()}
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
