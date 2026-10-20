"""Capture fixed geometry constants on the selected native Metal backend.

No model weights or inference are loaded. This is a bounded compile-time
coefficient pass, not a final-model validation or benchmark.
"""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import time


def main():
    import mlx.core as mx
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    device=mx.device_info()
    if device['architecture']!='applegpu_g15s':
        raise ValueError('Constants must use the selected native architecture')
    library=ctypes.CDLL(None)
    library.log2f.argtypes=[ctypes.c_float];library.log2f.restype=ctypes.c_float
    base=struct.unpack('<I',struct.pack('<f',library.log2f(1e7)))[0]
    # Preserve the source operations from rope_single/rope in MLX Metal.
    source=f'''uint index=thread_position_in_grid.x;
if(index>=COUNT*32u)return;
uint dimension=index%32u;uint position=positions[index/32u];
float fraction=float(dimension)/32.0f;
float frequency=metal::exp2(-fraction*as_type<float>(0x{base:08x}u));
float theta=float(position)*frequency;
output[index*2u]=metal::fast::cos(theta);
output[index*2u+1u]=metal::fast::sin(theta);'''
    kernel=mx.fast.metal_kernel(name='qwen_complete_rotary_constants',
        input_names=['positions'],output_names=['output'],source=source,
        compile_options={'math_mode':'safe'})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise ValueError('Preserve existing constant artifacts; use a new output path')
    started=time.monotonic();digest=hashlib.sha256();positions=262143
    with args.output.open('xb') as stream:
        for first in range(0,positions,16384):
            count=min(16384,positions-first)
            indices=mx.arange(first,first+count,dtype=mx.uint32)
            values=kernel(inputs=[indices],template=[('COUNT',count)],grid=(count*32,1,1),threadgroup=(256,1,1),
                output_shapes=[(count,32,2)],output_dtypes=[mx.float32])[0]
            mx.eval(values)
            raw=np.array(values).astype('<f4',copy=False).tobytes()
            stream.write(raw);digest.update(raw)
    metadata={'architecture':device['architecture'],'deviceName':device['device_name'],
        'mlxVersion':importlib.metadata.version('mlx'),'positions':positions,
        'rotaryPairs':32,'theta':1e7,'sha256':digest.hexdigest(),
        'sourceSha256':hashlib.sha256(source.encode()).hexdigest(),
        'source':source,'hostLog2fBits':base,'mathMode':'safe',
        'bytes':args.output.stat().st_size,'seconds':time.monotonic()-started,
        'scope':'Compile-time rotary coefficients only; not full-model parity',
        'wholeModelCompiled':False,'wholeModelParity':False}
    args.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata))


if __name__=='__main__':main()
