"""Checkpoint architecture-specific scalar Q/K normalization, head width128.

The ordered reduction is a candidate for the native fast RMS kernel. Admission
requires executable comparison for its actual geometry and BF16 corpus.
"""
import hashlib
import json
import struct
from pathlib import Path
from qwen_stream_projection import GlobalProducers,bf16_binding,literal


def normalize(store,q,k,*,heads=16,width=128,epsilon=1e-6):
    q=tuple(q);k=tuple(k)
    if not isinstance(heads,int) or heads<1 or epsilon!=1e-6:raise ValueError('Uncertified Q/K normalization configuration')
    if width!=128 or len(q)!=heads*width or len(k)!=heads*width:raise ValueError('Complete certified Q/K head geometry required')
    if any(not bf16_binding(store,value) for value in q+k):raise ValueError('Unresolved or non-BF16 Q/K dependency')
    signature=hashlib.sha256(json.dumps({'q':q,'k':k,'heads':heads,'width':width,'epsilon':epsilon,
        'generator':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    stage='qk-normalization:'+signature
    old=store.db.execute('SELECT outputs FROM stages WHERE name=?',(stage,)).fetchone()
    if old:
        outputs=tuple(json.loads(old[0]))
        if any(not store.resolved(value) for value in outputs):raise ValueError('Incomplete Q/K normalization stage')
        return outputs[:len(q)],outputs[len(q):]
    serial=store.serial;builder=GlobalProducers(store,())
    try:
        store.db.execute('BEGIN IMMEDIATE');outputs=[]
        eps=repr(struct.unpack('<f',struct.pack('<f',epsilon/width))[0])
        for values,scale in ((q,1/width),(k,width**-0.5)):
            # Native BF16 elementwise multiplication converts the weak scalar
            # coefficient to the array's BF16 dtype before multiplying.
            bits=struct.unpack('<I',struct.pack('<f',scale))[0]
            bits=((bits+0x7fff+((bits>>16)&1))>>16)&0xffff
            coefficient=literal(bits)
            for head in range(heads):
                vector=values[head*width:(head+1)*width];lanes=[]
                for lane in range(32):
                    total='0.0'
                    for offset in range(4):
                        value=vector[4*lane+offset]
                        total=builder.add(total,builder.multiply(value,value))
                    lanes.append(total)
                for shift in (1,2,4,8,16):
                    old_lanes=lanes[:]
                    for lane in range(32-shift):lanes[lane]=builder.add(old_lanes[lane],old_lanes[lane+shift])
                mean=builder.operation('R32(X999999900 / X999999901)',lanes[0],repr(float(width)))
                variance=builder.add(mean,eps)
                inverse=builder.operation('RMSRSqrt32(X999999900)',variance)
                for value in vector:
                    unit=builder.operation('RBF16(X999999900)',builder.multiply(value,inverse))
                    outputs.append(builder.operation('RBF16(X999999900)',builder.multiply(unit,coefficient)))
        store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(outputs)))
        store.db.commit();outputs=tuple(outputs);return outputs[:len(q)],outputs[len(q):]
    except BaseException:
        store.db.rollback();store.serial=serial;raise
