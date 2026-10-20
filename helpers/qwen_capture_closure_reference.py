"""Fresh native first-layer RMS/QKV evidence for a closure emission regression."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('corpus',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    import mlx.core as mx
    import numpy as np
    from mlx_lm.utils import load_model
    a.output.mkdir(parents=True,exist_ok=True)
    report={'scope':'Fresh first-layer RMS->QKV native reference; not final logits',
        'checkpoint':str(a.checkpoint.resolve()),'configSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),
        'corpusSha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
        'packages':{name:importlib.metadata.version(name) for name in ['mlx','mlx-lm','numpy']},
        'backend':'MLX Metal','device':mx.device_info()}
    model,_=load_model(a.checkpoint,lazy=True)
    layer=model.model.layers[0]
    for obj in [layer.input_layernorm,layer.linear_attn.in_proj_qkv]:
        file=Path(inspect.getfile(type(obj)))
        report.setdefault('implementationHashes',{})[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
    ref=np.load(a.corpus)
    inputs=ref['inputF32' if 'inputF32' in ref else 'inputs']
    outputs=[];latencies=[]
    for row in inputs:
        x=mx.array(row).astype(mx.bfloat16).reshape(1,1,-1)
        start=time.monotonic()
        y=layer.linear_attn.in_proj_qkv(layer.input_layernorm(x))
        mx.eval(y)
        latencies.append(time.monotonic()-start)
        if y.dtype!=mx.bfloat16:raise ValueError('Native dtype changed')
        outputs.append(np.array(y.view(mx.uint16)).reshape(-1))
    expected=np.array(outputs,dtype=np.uint16)
    output=a.output/'reference.npz'
    np.savez(output,inputF32=inputs,expected=expected)
    report.update(cases=len(inputs),outputsPerCase=expected.shape[1],
        nativeSeconds=latencies,referenceSha256=hashlib.sha256(output.read_bytes()).hexdigest())
    if 'expected' in ref:
        report['frozenReferenceDivergences']=int(np.count_nonzero(expected!=ref['expected']))
    (a.output/'reference.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
