"""Unrolled head-local RMS normalization before precise F32 gating."""
import hashlib
import json
from pathlib import Path
from qwen_stream_projection import GlobalProducers,bf16_binding,literal


def normalize(store,reader,tensor,values,*,heads=48,width=128,epsilon=1e-6):
    values=tuple(values)
    if not isinstance(heads,int) or heads<1 or width!=128 or epsilon!=1e-6 or len(values)!=heads*width:
        raise ValueError('Complete certified gated RMS geometry required')
    if any(not bf16_binding(store,x) for x in values):raise ValueError('Resolved BF16 attention values required')
    data,start,info=reader.tensors[tensor]
    if info['dtype']!='BF16' or info['shape']!=[width]:raise ValueError('Actual shared BF16 gated norm weights required')
    coefficient_bytes=bytes(data[start:start+2*width])
    signature=hashlib.sha256(json.dumps({'inputs':values,'heads':heads,'width':width,'epsilon':epsilon,
        'weights':coefficient_bytes.hex(),'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    stage='gated-rms:'+signature
    old=store.db.execute('SELECT outputs FROM stages WHERE name=?',(stage,)).fetchone()
    if old:
        outputs=tuple(json.loads(old[0]))
        if len(outputs)!=len(values) or any(not store.resolved(x) for x in outputs):raise ValueError('Incomplete gated norm resume')
        return outputs
    builder=GlobalProducers(store,());serial=store.serial
    try:
        store.db.execute('BEGIN IMMEDIATE');outputs=[]
        for head in range(heads):
            vector=values[head*width:(head+1)*width];lanes=[]
            for lane in range(32):
                acc='0.0'
                for offset in range(4):
                    value=vector[4*lane+offset]
                    acc=builder.add(acc,builder.multiply(value,value))
                lanes.append(acc)
            for shift in (1,2,4,8,16):
                previous=lanes[:]
                for lane in range(32-shift):lanes[lane]=builder.add(previous[lane],previous[lane+shift])
            mean=builder.operation('R32(X999999900 / X999999901)',lanes[0],'128.0')
            inverse=builder.operation('RMSRSqrt32(X999999900)',builder.add(mean,builder.operation('R32(X999999900)',repr(epsilon))))
            for i,value in enumerate(vector):
                normalized=builder.operation('RBF16(X999999900)',builder.multiply(value,inverse))
                weighted=builder.multiply(normalized,literal(reader.stored(tensor,i)))
                outputs.append(builder.operation('RBF16(X999999900)',weighted))
        store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(outputs)))
        store.db.commit();return tuple(outputs)
    except BaseException:
        store.db.rollback();store.serial=serial;raise
