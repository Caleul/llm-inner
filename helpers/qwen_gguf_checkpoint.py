"""Pinned GGUF weights at compile time, with bounded row dequantization.

Q4_K_M is a mixture of tensor quantizers, not MLX affine Q4. No converted
checkpoint or whole-model float copy is created. CPU activation quantization
and reduction schedules still belong to the architecture compiler.
"""
import hashlib,json,math,mmap,struct,sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from qwen_download_pinned_gguf import SHA256,SIZE,REVISION
from qwen_gguf_metadata import read

BLOCKS={0:(1,4),8:(32,34),12:(256,144),14:(256,210)}
QUANTS_SHA256='2c927a1b3d9f0920dcf4007fb686e1b0999333e9f65ce43dcc689900c0beae8b'

class GgufCheckpoint:
    def __init__(self,path,gguf_python):
        self.path=Path(path);self.gguf_python=Path(gguf_python)

    def __enter__(self):
        manifest=json.loads((self.path.parent/'download-manifest.json').read_text())
        if (manifest.get('verified') is not True or manifest.get('actualSha256')!=SHA256
                or manifest.get('revision')!=REVISION or self.path.stat().st_size!=SIZE):
            raise ValueError('Verified pinned GGUF required before compilation')
        digest=hashlib.sha256()
        with self.path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=SHA256:raise ValueError('GGUF bytes changed after download verification')
        directory=read(self.path);self.metadata=directory['metadata'];self.tensors=directory['tensors']
        if self.metadata.get('general.architecture')!='qwen35':raise ValueError('Qwen35 GGUF required')
        if any(tensor['type'] not in BLOCKS for tensor in self.tensors.values()):
            raise ValueError('Unimplemented checkpoint quantizer')
        for tensor in self.tensors.values():
            block,size=BLOCKS[tensor['type']];count=int(np.prod(tensor['shapeGgml']))
            if count%block or tensor['offset']+count//block*size>SIZE:
                raise ValueError('Invalid tensor extent')
        sys.path.insert(0,str(self.gguf_python))
        from gguf.quants import dequantize
        from gguf.constants import GGMLQuantizationType
        module=Path(sys.modules['gguf.quants'].__file__).resolve()
        if not module.is_relative_to(self.gguf_python.resolve()):raise ValueError('Pinned GGUF dequantizer not loaded')
        self.dequantize=dequantize;self.qtype=GGMLQuantizationType
        self.source_sha256=hashlib.sha256(module.read_bytes()).hexdigest()
        if self.source_sha256!=QUANTS_SHA256:raise ValueError('Pinned dequantization source changed')
        self._last_row=None
        self.stream=self.path.open('rb');self.data=mmap.mmap(self.stream.fileno(),0,access=mmap.ACCESS_READ)
        return self

    def __exit__(self,*args):self.data.close();self.stream.close()

    def row(self,name,index):
        tensor=self.tensors[name];shape=tensor['shapeGgml']
        width=shape[0];rows=int(np.prod(shape[1:])) if len(shape)>1 else 1
        if type(index) is not int or not 0<=index<rows:raise ValueError('Invalid tensor row')
        if self._last_row is not None and self._last_row[:2]==(name,index):return self._last_row[2]
        block,size=BLOCKS[tensor['type']]
        if width%block:raise ValueError('Tensor row is not quantizer aligned')
        length=width//block*size;offset=tensor['offset']+index*length
        raw=self.data[offset:offset+length]
        result=(np.frombuffer(raw,dtype='<f4').copy() if tensor['type']==0 else
                self.dequantize(np.frombuffer(raw,dtype=np.uint8).reshape(1,-1),self.qtype(tensor['type'])).reshape(-1))
        result.flags.writeable=False;self._last_row=(name,index,result);return result

    def raw_row(self,name,index):
        """Exact compile-time quantized bytes, without changing CPU dot semantics."""
        tensor=self.tensors[name];shape=tensor['shapeGgml']
        rows=math.prod(shape[1:]) if len(shape)>1 else 1
        if type(index) is not int or not 0<=index<rows:raise ValueError('Invalid tensor row')
        width=shape[0];block,size=BLOCKS[tensor['type']]
        if width%block:raise ValueError('Tensor row is not quantizer aligned')
        length=width//block*size;offset=tensor['offset']+index*length
        return self.data[offset:offset+length]

    def constant(self,name,index,column=None):
        tensor=self.tensors[name]
        if column is None:
            if len(tensor['shapeGgml'])!=1 or not 0<=index<tensor['shapeGgml'][0]:raise ValueError('Invalid vector coordinate')
            if tensor['type']!=0:raise ValueError('Quantized vector unsupported')
            value=struct.unpack_from('<f',self.data,tensor['offset']+4*index)[0]
        else:
            if not 0<=column<tensor['shapeGgml'][0]:raise ValueError('Invalid matrix coordinate')
            value=float(self.row(name,index)[column])
        return Fraction.from_float(value)
